"""Application autofill: open the posting in a real browser, fill what
can be filled responsibly, and leave the human in charge of submit.

Hard rules, in priority order:
- NEVER submit. The user reviews and clicks submit themselves.
- NEVER tick consent/agreement checkboxes, touch CAPTCHAs, create
  accounts, or enter passwords. Account-walled ATSes (Workday, ADP,
  iCIMS, Taleo…) get the browser opened and a "manual" report.
- NEVER invent facts. Only profile-backed answers are filled. Long-form
  behavioral questions ("describe a time…") are always left to the user
  and reported. Motivation questions ("why us?") are drafted by the
  local LLM only when the profile opts in — and still left for review.

Field matching is deterministic first (label regexes → applicant data),
then the local LLM interprets what's left (schema-constrained: fill
with which value / skip / needs_user). Everything that happened lands
in an ApplyReport shown on the dashboard's Submitted tab.
"""
from __future__ import annotations

import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

from rapidfuzz import fuzz

from .llm import OllamaClient, OllamaError
from .models import Listing, Profile

RESUME_DIR = Path("resumes")
RESUME_STANDARD = "chanceHendersonCV.pdf"
RESUME_CODE = "chanceHendersonCV_code_editor.pdf"

# ---------- resume suggestion ----------

_STARTUP_SIGNALS = re.compile(
    r"\b(startup|series [a-d]\b|seed.stage|seed.funded|y ?combinator|"
    r"fast.paced|move fast|small team|founding|equity|stock options|"
    r"venture.backed|scale.?up|our mission|we're building|we are building)\b",
    re.I)
_CORPORATE_SIGNALS = re.compile(
    r"\b(bank|banking|insurance|financial services|healthcare|hospital|"
    r"clinical|government|federal|public sector|defense|aerospace|"
    r"university|consulting|fortune \d+|enterprise customers|"
    r"compliance|regulated)\b", re.I)


def suggest_resume(listing: Listing) -> str:
    """"code_editor" for startup-flavored postings, "standard" otherwise
    (the safe default for anywhere formal)."""
    blob = f"{listing.company}\n{listing.description[:4000]}\n" \
           f"{' '.join(listing.tags)}"
    startup = len(_STARTUP_SIGNALS.findall(blob))
    corporate = len(_CORPORATE_SIGNALS.findall(blob))
    if listing.source in ("ashby", "remoteok", "lever"):
        startup += 1   # these skew heavily toward startups
    if "workday" in listing.url or "adp.com" in listing.url:
        corporate += 2
    return "code_editor" if startup > corporate else "standard"


def resume_path(kind: str, base: Path = RESUME_DIR) -> Path:
    return base / (RESUME_CODE if kind == "code_editor" else RESUME_STANDARD)


# ---------- ATS detection ----------

_MANUAL_ATS = re.compile(
    r"(myworkdayjobs\.com|workday|adp\.com|icims\.com|taleo\.net|"
    r"successfactors|oraclecloud\.com|brassring)", re.I)


def application_mode(url: str) -> str:
    """'auto' when the form is accountless and fillable, 'manual' when
    the ATS demands an account (we open the page and stop)."""
    return "manual" if _MANUAL_ATS.search(url) else "auto"


def preferred_apply_url(listing: Listing) -> str:
    """Apply at the direct ATS posting when we know one — aggregator
    redirects (Adzuna) add interstitials and often a login wall that the
    canonical ATS form doesn't have."""
    from .discovery import discover_ats  # noqa: PLC0415
    if discover_ats(listing.url) is not None:
        return listing.url
    for alt in listing.alt_urls:
        if discover_ats(alt) is not None:
            return alt
    return listing.url


# ---------- field model ----------

@dataclass
class FormField:
    label: str
    kind: str    # text | textarea | select | combobox | radio | checkbox | file
    options: list[str] = field(default_factory=list)
    handle: object = None        # playwright element/group handle(s)
    frame: object = None
    role: str = ""               # file inputs only: resume | cover | ""


@dataclass
class FieldReport:
    label: str
    action: str                  # filled | needs_you | skipped
    detail: str = ""


@dataclass
class ApplyReport:
    listing_id: int
    url: str
    mode: str = "auto"
    resume_used: str = ""
    fields: list[FieldReport] = field(default_factory=list)
    # question -> answer the user typed by hand before closing the
    # browser; saved to the profile for future applications
    captured: dict[str, str] = field(default_factory=dict)
    captcha: bool = False        # a bot-wall was detected (never solved)
    diagnostics: str = ""        # basename of saved screenshot/DOM, if any
    error: str = ""

    @property
    def attention(self) -> list[str]:
        return [f"{f.label}: {f.detail}" if f.detail else f.label
                for f in self.fields if f.action == "needs_you"]

    def summary(self) -> str:
        filled = sum(1 for f in self.fields if f.action == "filled")
        lines = [f"Autofill ({self.mode}): {filled} fields filled, "
                 f"{len(self.attention)} need you. Resume: "
                 f"{self.resume_used or '-'}"]
        if self.error:
            lines.append(f"  error: {self.error}")
        for f in self.fields:
            mark = {"filled": "+", "needs_you": "!", "skipped": "."}[f.action]
            lines.append(f"  {mark} {f.label[:70]}"
                         + (f" -> {f.detail[:60]}" if f.detail else ""))
        lines.append("REVIEW EVERYTHING, complete the '!' items, then "
                     "click submit yourself.")
        return "\n".join(lines)

    def notes(self) -> str:
        """Compact form stored on the application row for the dashboard."""
        filled = sum(1 for f in self.fields if f.action == "filled")
        s = f"autofill: {filled} filled ({self.mode}, resume {self.resume_used})"
        if self.captcha:
            s += " | CAPTCHA — complete by hand"
        if self.attention:
            s += " | NEEDS YOU: " + "; ".join(self.attention[:12])
        if self.error:
            s += f" | error: {self.error}"
        if self.diagnostics:
            s += f" | diag: diagnostics/{self.diagnostics}.png"
        return s


# ---------- arrangement pills on listing pages ----------

_PILL_TEXT_RE = re.compile(
    r"^(fully\s+)?(100%\s+)?(remote|hybrid|on.?site|in.?office|in.?person|"
    r"work from home|wfh)(\s+(only|position|role|work|eligible|friendly))?$",
    re.I)

_PILL_JS = """() => {
  const out = [];
  for (const el of document.querySelectorAll(
       'span, li, a, div, button, p, dd, em, strong')) {
    if (el.childElementCount > 0) continue;
    const t = (el.textContent || '').replace(/\\s+/g, ' ').trim();
    if (t && t.length <= 32) out.push(t);
  }
  return out;
}"""


def scan_pages_for_arrangement(urls_by_id: dict[int, str],
                               on_each=None) -> dict[int, str]:
    """Visit each listing page headlessly (following aggregator redirects
    to the real posting, e.g. Adzuna -> Dice) and read arrangement from
    short pill/chip texts — 'Remote', 'Hybrid', 'On-Site' badges. Only
    pill-shaped exact texts count; prose is NOT scanned here, stored
    descriptions already were. Failures return no verdict."""
    from playwright.sync_api import sync_playwright  # noqa: PLC0415
    from .sources.base import detect_arrangement  # noqa: PLC0415
    results: dict[int, str] = {}
    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        page = browser.new_page()
        for lid, url in urls_by_id.items():
            found = "unknown"
            try:
                page.goto(url, wait_until="domcontentloaded", timeout=30000)
                page.wait_for_timeout(2000)
                texts = page.evaluate(_PILL_JS)
                pills = [t for t in texts if _PILL_TEXT_RE.match(t)]
                if pills:
                    found = detect_arrangement(" ".join(pills))
            except Exception:  # noqa: BLE001 — blocked/timeout: no verdict
                pass
            results[lid] = found
            if on_each is not None:
                on_each(lid, url, found)
        browser.close()
    return results


def open_profile_browser(url: str = "") -> None:
    """Open the persistent apply-browser profile with no application in
    progress — for logging into job boards ahead of time. Sessions (and
    any passwords the user lets Chrome itself save) persist in
    browser_profile/ and are reused by every future apply."""
    from playwright.sync_api import sync_playwright  # noqa: PLC0415
    launch_kw = dict(headless=False, args=["--start-maximized"])
    profile_dir = str(Path("browser_profile").absolute())
    with sync_playwright() as p:
        try:
            context = p.chromium.launch_persistent_context(
                profile_dir, channel="chrome", no_viewport=True, **launch_kw)
        except Exception:  # noqa: BLE001 — Chrome not installed
            context = p.chromium.launch_persistent_context(
                profile_dir, no_viewport=True, **launch_kw)
        page = context.pages[0] if context.pages else context.new_page()
        if url:
            try:
                page.goto(url, wait_until="domcontentloaded", timeout=45000)
            except Exception:  # noqa: BLE001
                pass
        print("Log in to whatever boards you like — sessions persist for "
              "future applies. Close the window when done.")
        try:
            while context.pages:
                context.pages[0].wait_for_timeout(1000)
        except Exception:  # noqa: BLE001 — window closed
            pass
        context.close()


# ---------- deterministic label matching ----------

# label regex → applicant key. ORDER MATTERS: question-style matchers run
# first, because their sentences often contain address/name words ("are
# you authorized to work in the United States" must not hit "state").
_MATCHERS: list[tuple[re.Pattern, str]] = [
    (re.compile(r"authorized to work|legally (authorized|eligible)|"
                r"work authorization", re.I), "work_authorized"),
    (re.compile(r"sponsorship|\bvisa\b", re.I), "requires_sponsorship"),
    (re.compile(r"veteran", re.I), "veteran_status"),
    (re.compile(r"disability|disabled", re.I), "disability_status"),
    (re.compile(r"hispanic|latin", re.I), "hispanic"),
    (re.compile(r"\brace\b|ethnicit", re.I), "race"),
    (re.compile(r"\bgender\b", re.I), "gender"),
    (re.compile(r"how did you (hear|find)|referral source", re.I), "how_heard"),
    (re.compile(r"salary|compensation|pay expectation|desired pay", re.I),
     "salary_expectation"),
    (re.compile(r"notice period|when (can|could) you start|start date|"
                r"\bavailability\b", re.I), "notice_period"),
    # before phone/country: "Phone Country Code" contains both words
    (re.compile(r"country code|dial(ing)? code", re.I), "phone_country_code"),
    (re.compile(r"\bfirst\s*name\b", re.I), "first_name"),
    (re.compile(r"\blast\s*name\b|surname|family name", re.I), "last_name"),
    (re.compile(r"\bpreferred\s*name\b", re.I), "preferred_name"),
    (re.compile(r"\bfull\s*name\b|^name\s*\*?$", re.I), "full_name"),
    (re.compile(r"\be-?mail\b", re.I), "email"),
    (re.compile(r"\bphone\b|\bmobile\b", re.I), "phone"),
    (re.compile(r"\blinked\s*in\b", re.I), "linkedin"),
    (re.compile(r"\bgit\s*hub\b", re.I), "github"),
    (re.compile(r"portfolio|personal (web)?site|\bwebsite\b", re.I),
     "portfolio"),
    (re.compile(r"\bpronouns?\b", re.I), "pronouns"),
    (re.compile(r"\bprefix\b|salutation", re.I), "prefix"),
    (re.compile(r"current (company|employer)|^(company|employer)\s*\*?$",
                re.I), "current_company"),
    (re.compile(r"current (title|role|position)", re.I), "current_title"),
    (re.compile(r"\bcity\b", re.I), "city"),
    (re.compile(r"\b(state|province)\b", re.I), "state"),
    (re.compile(r"\bzip\b|postal", re.I), "zip"),
    (re.compile(r"\bcountry\b", re.I), "country"),
    (re.compile(r"\b(street )?address\b", re.I), "street"),
]

_LONGFORM_RE = re.compile(
    r"describe|tell (us|me) about|give an example|a time (when|you)|"
    r"walk (us|me) through|experience (with|where)|biggest challenge|"
    r"proudest|most proud|accomplishment", re.I)
_MOTIVATION_RE = re.compile(
    r"why (do you want|are you interested|us\b|this role|this company|"
    r".*\bjoin)|what (excites|interests|draws|attracts) you|"
    r"cover letter", re.I)
_CONSENT_RE = re.compile(
    r"i (agree|consent|acknowledge|certify|confirm)|privacy (policy|notice)|"
    r"terms (of|and)|gdpr", re.I)
# conditional follow-ups ("If so, please specify …"): blank when the
# controlling answer is negative, flagged when it's affirmative
_FOLLOWUP_RE = re.compile(
    r"\bif (so|yes|applicable)\b|please specify|specify the (type|kind)|"
    r"please (describe|explain|elaborate)|provide details", re.I)

_YES_RE = re.compile(r"^\s*(y(es)?|true|1)\s*$", re.I)
_NO_RE = re.compile(r"^\s*(n(o)?|false|0)\s*$", re.I)
# keys whose stored answer is a bare y/n
_BOOLEAN_KEYS = {"work_authorized", "requires_sponsorship", "hispanic"}


def applicant_value(key: str, profile: Profile) -> str:
    """Resolve a matched key to the user's answer, deriving what we can."""
    a = profile.applicant
    if key in a and str(a[key]).strip():
        return str(a[key]).strip()
    name = (profile.name or "").strip()
    if key == "full_name":
        return name
    if key == "first_name" and name:
        return name.split()[0]
    if key == "last_name" and len(name.split()) > 1:
        return name.split()[-1]
    if key == "preferred_name" and name:
        return name.split()[0]
    if key == "current_company" and profile.experiences:
        return profile.experiences[0].company
    if key == "current_title" and profile.experiences:
        return profile.experiences[0].title
    if key == "salary_expectation" and profile.min_salary:
        return f"{profile.min_salary:,} {profile.salary_currency}"
    if key == "phone_country_code":
        # derivable from the country answer; profiles predating this
        # question shouldn't leave the code unselected
        country = a.get("country", "United States").strip()
        if country.lower() in ("united states", "usa", "us", "u.s.", ""):
            return "United States (+1)"
        return country
    return ""


def _salary_answer(profile: Profile, listing: Optional[Listing]) -> str:
    """The user's floor — raised to the job's own stated minimum when
    that's higher (asking below the posted range reads as underselling)."""
    stored = profile.applicant.get("salary_expectation", "").strip()
    digits = re.sub(r"[^\d]", "", stored)
    base = int(digits) if digits else (profile.min_salary or 0)
    if listing is not None and listing.salary_min \
            and listing.salary_min > base:
        base = listing.salary_min
    if not base:
        return stored
    return f"{base:,} {profile.salary_currency}"


def classify_field(f: FormField, profile: Profile,
                   listing: Optional[Listing] = None
                   ) -> tuple[str, str, str]:
    """→ (action, value, detail). action: fill | needs_you | skip | llm."""
    label = f.label.strip()
    if f.kind == "password":
        return ("needs_you", "",
                "password — never automated; sign in yourself (this "
                "browser profile remembers the session)")
    if not label:
        return "skip", "", "unlabeled"
    if f.kind == "checkbox" or _CONSENT_RE.search(label):
        return "needs_you", "", "consent/checkbox — always yours to tick"
    if f.kind == "file":
        return "fill", "__resume__", ""
    if _FOLLOWUP_RE.search(label):
        # "If so, please specify …" — controlled by an earlier answer
        for pattern, key in _MATCHERS:
            if pattern.search(label):
                if _NO_RE.match(applicant_value(key, profile)):
                    return "skip", "", "conditional follow-up — not applicable"
                break
        return "needs_you", "", "conditional follow-up question"
    if _LONGFORM_RE.search(label):
        return "needs_you", "", "long-form question about your experience"
    if _MOTIVATION_RE.search(label):
        auto = _YES_RE.match(profile.applicant.get("auto_motivation", ""))
        return ("motivation", "", "") if auto else \
            ("needs_you", "", "motivation question (auto_motivation is off)")
    for pattern, key in _MATCHERS:
        if pattern.search(label):
            if key == "salary_expectation":
                value = _salary_answer(profile, listing)
            else:
                value = applicant_value(key, profile)
            if value:
                # a bare y/n typed into a text box looks broken — expand it
                if f.kind in ("text", "textarea") and key in _BOOLEAN_KEYS:
                    if _YES_RE.match(value):
                        value = "Yes"
                    elif _NO_RE.match(value):
                        value = "No"
                return "fill", value, key
            return "needs_you", "", f"no profile answer for '{key}' — " \
                                    "re-run: jobscout profile interview"
    # answers the user typed by hand on earlier applications
    if profile.custom_answers:
        best_score, best_key = 0.0, ""
        for k in profile.custom_answers:
            s = fuzz.token_set_ratio(label.lower(), k.lower())
            if s > best_score:
                best_score, best_key = s, k
        if best_score >= 92:
            return ("fill", profile.custom_answers[best_key],
                    "your saved answer from an earlier application")
    return "llm", "", ""


def best_option(options: list[str], value: str) -> Optional[str]:
    """Pick the select/radio option that means `value`."""
    if not options:
        return None
    v = value.lower().strip()
    # yes/no answers against decline-to-state option lists
    if v in ("y", "yes", "true"):
        candidates = [o for o in options if re.search(r"\byes\b", o, re.I)]
        if candidates:
            return min(candidates, key=len)
    if v in ("n", "no", "false"):
        candidates = [o for o in options
                      if re.search(r"\bno[t\b,]|\bno\b", o, re.I)
                      and not re.search(r"not (wish|want)|decline", o, re.I)]
        if candidates:
            return min(candidates, key=len)
    scored = [(fuzz.partial_ratio(v, o.lower()), o) for o in options]
    score, opt = max(scored)
    return opt if score >= 70 else None


# ---------- LLM assists ----------

LLM_FIELD_SCHEMA = {
    "type": "object",
    "properties": {
        "action": {"type": "string", "enum": ["fill", "skip", "needs_user"]},
        "value": {"type": "string"},
    },
    "required": ["action", "value"],
}

MOTIVATION_SCHEMA = {
    "type": "object",
    "properties": {"text": {"type": "string"}},
    "required": ["text"],
}

# LLM-typical punctuation is a dead giveaway in a "handwritten" letter.
# Anything fancy that the user's own template doesn't contain gets
# converted to plain ASCII — deterministically, after generation, so the
# model never gets the final word on typography.
_TYPOGRAPHY = [
    ("—", " - "),   # em dash
    ("–", "-"),     # en dash
    ("‘", "'"), ("’", "'"),
    ("“", '"'), ("”", '"'),
    ("…", "..."),
]


def enforce_typography(text: str, template: str = "") -> str:
    for fancy, plain in _TYPOGRAPHY:
        if fancy in text and fancy not in template:
            if fancy == "—":
                text = re.sub(r"\s*—\s*", plain, text)
            else:
                text = text.replace(fancy, plain)
    return text


def llm_field_answer(client: OllamaClient, f: FormField,
                     profile: Profile) -> tuple[str, str]:
    """Ask the local model what an unrecognized field wants. → (action,
    value). Errors and low-confidence cases fall back to needs_user."""
    facts = {k: v for k, v in profile.applicant.items() if v}
    facts["name"] = profile.name
    if profile.min_salary:
        facts["minimum_salary"] = f"{profile.min_salary} {profile.salary_currency}"
    opts = f"\nOptions: {f.options}" if f.options else ""
    prompt = f"""A job-application form has this field:
Label: "{f.label}"
Type: {f.kind}{opts}

Applicant facts (the ONLY permissible sources of an answer):
{facts}

If one of the facts clearly answers the field, action=fill and value is
the answer (for select/radio, value must be copied EXACTLY from
Options). If the field asks something the facts don't cover, or asks
for an essay/opinion/experience, action=needs_user. If the field is
optional boilerplate that's fine to leave blank, action=skip. Never
invent information."""
    try:
        out = client.chat_json(prompt, LLM_FIELD_SCHEMA)
    except OllamaError:
        return "needs_user", ""
    action, value = out.get("action", "needs_user"), out.get("value", "")
    if action == "fill" and f.options and value not in f.options:
        picked = best_option(f.options, value)
        if picked is None:
            return "needs_user", ""
        value = picked
    return action, value


def draft_cover_letter(client: OllamaClient, profile: Profile,
                       listing: Listing, template: str = "") -> str:
    """A full letter (plain text) for forms with a cover-letter slot.
    When the user keeps a handwritten template
    (cover_letters/template.txt), adaptation is MINIMAL — their voice
    survives, only company/role references and a sentence or two about
    the job's stated requirements change. Always saved for review."""
    if template:
        prompt = f"""Below is a job candidate's own handwritten cover
letter template — their authentic voice. Adapt it for one specific
application with the SMALLEST possible edits:
- update company/role references to: {listing.title} at {listing.company}
- adjust or add AT MOST 1-2 sentences so the letter speaks to the
  requirements actually stated in the posting below
- preserve the candidate's wording, tone, structure, punctuation habits,
  and quirks everywhere else; the result must not read as auto-generated
- plain ASCII punctuation only: regular hyphens, straight quotes, no em
  dashes
- never invent skills, projects, or facts not in the template

TEMPLATE:
{template}

Posting (mind its stated requirements): {listing.title} at
{listing.company}
{listing.description[:2500]}"""
    else:
        exp = "; ".join(f"{e.title} at {e.company} ({e.summary})"
                        for e in profile.experiences[:4])
        prompt = f"""Write a concise cover letter (230-320 words, plain
text, no addresses/date header, start with \
"Dear {listing.company} team," and end with the candidate's name: \
{profile.name}). Anchor the
body to the SPECIFIC requirements and responsibilities stated in the
posting — mirror the strongest matches from the candidate's background
to them, rather than writing a generic introduction. Professional but
not stiff, grounded ONLY in the background below — never invent
projects, employers, or numbers. Plain ASCII punctuation only: regular
hyphens, straight quotes, no em dashes.

Candidate narrative: {profile.narrative}
Experience: {exp}
Role: {listing.title} at {listing.company}
Posting excerpt: {listing.description[:2500]}"""
    out = client.chat_json(prompt, MOTIVATION_SCHEMA, temperature=0.5)
    return enforce_typography(out.get("text", "").strip(), template)


def draft_motivation(client: OllamaClient, profile: Profile,
                     listing: Listing) -> str:
    prompt = f"""Draft a short answer (120-170 words, first person, plain
text, no salutation) to "Why do you want to work at {listing.company}?"
for this candidate. Be specific to the role, honest, and grounded ONLY
in the candidate background below — do not invent projects or facts.

Plain ASCII punctuation only: regular hyphens, straight quotes, no em
dashes.

Candidate: {profile.narrative}
Role: {listing.title} at {listing.company}
Posting excerpt: {listing.description[:1500]}"""
    out = client.chat_json(prompt, MOTIVATION_SCHEMA, temperature=0.5)
    return enforce_typography(out.get("text", "").strip())


# ---------- the filler ----------

class FormFiller:
    """Drives a real (headed) browser via Playwright. Import of
    playwright happens at construction so the rest of JobScout never
    needs it installed."""

    def __init__(self, profile: Profile, listing: Listing,
                 resume_file: Path, llm: Optional[OllamaClient] = None,
                 headless: bool = False,
                 cover_file: Optional[Path] = None,
                 cover_text: str = ""):
        from playwright.sync_api import sync_playwright  # noqa: PLC0415
        self._pw = sync_playwright
        self.profile = profile
        self.listing = listing
        self.resume_file = resume_file
        self.llm = llm
        self.headless = headless
        self.cover_file = cover_file
        self.cover_text = cover_text

    # -- field discovery --

    @staticmethod
    def _label_for(frame, el) -> str:
        return frame.evaluate(
            """(el) => {
                const clean = t => (t || '').replace(/\\s+/g, ' ').trim();
                if (el.getAttribute('aria-label'))
                    return clean(el.getAttribute('aria-label'));
                if (el.id) {
                    const l = document.querySelector(
                        `label[for="${CSS.escape(el.id)}"]`);
                    if (l) return clean(l.textContent);
                }
                const wrap = el.closest('label');
                if (wrap) return clean(wrap.textContent);
                const aria = el.getAttribute('aria-labelledby');
                if (aria) {
                    const t = aria.split(/\\s+/).map(id => {
                        const n = document.getElementById(id);
                        return n ? n.textContent : '';
                    }).join(' ');
                    if (clean(t)) return clean(t);
                }
                if (el.placeholder) return clean(el.placeholder);
                const grp = el.closest('fieldset');
                if (grp) {
                    const lg = grp.querySelector('legend');
                    if (lg) return clean(lg.textContent);
                }
                return clean(el.name || '');
            }""", el)

    def _collect_fields(self, page) -> list[FormField]:
        fields: list[FormField] = []
        for frame in page.frames:
            try:
                els = frame.query_selector_all(
                    "input:not([type=hidden]):not([type=submit])"
                    ":not([type=button]), textarea, select, "
                    "[role=combobox]:not(input):not(select), "
                    "[aria-haspopup=listbox]:not(input):not(select)")
            except Exception:  # noqa: BLE001 — cross-origin frame etc.
                continue
            radios: dict[str, FormField] = {}
            for el in els:
                try:
                    if not el.is_visible():
                        continue
                    tag = el.evaluate("e => e.tagName.toLowerCase()")
                    itype = (el.get_attribute("type") or "").lower()
                    label = self._label_for(frame, el)
                    # JS dropdowns (Greenhouse/react-select): the combobox
                    # role can sit on the element itself OR a wrapper div
                    # (phone country code does the latter); searchable
                    # variants mark the input aria-autocomplete
                    if tag not in ("input", "select", "textarea") \
                            and el.evaluate(
                                "e => !!e.querySelector("
                                "'input, select, textarea')"):
                        continue  # wrapper div; its inner input is collected
                    if tag != "select" and el.evaluate(
                            """e => e.getAttribute('role') === 'combobox'
                                || e.getAttribute('aria-haspopup') === 'listbox'
                                || !!e.getAttribute('aria-autocomplete')
                                || !!e.closest('[role=combobox]')
                                || (e.getAttribute('aria-controls') || '')
                                    .toLowerCase().includes('listbox')"""):
                        fields.append(FormField(label, "combobox", [],
                                                el, frame))
                        continue
                    if tag == "select":
                        options = [o.strip() for o in el.evaluate(
                            "e => [...e.options].map(o => o.textContent)")
                            if o.strip() and not o.strip().lower().startswith(
                                ("select", "please select", "--"))]
                        fields.append(FormField(label, "select", options,
                                                el, frame))
                    elif itype == "radio":
                        name = el.get_attribute("name") or label
                        grp = radios.get(name)
                        if grp is None:
                            # the group's question lives on the fieldset
                            # legend (or a shared aria-labelledby), never on
                            # an individual option's wrapping label
                            group_label = frame.evaluate(
                                """(el) => {
                                    const clean = t =>
                                        (t || '').replace(/\\s+/g, ' ').trim();
                                    const fs = el.closest('fieldset');
                                    if (fs) {
                                        const lg = fs.querySelector('legend');
                                        if (lg) return clean(lg.textContent);
                                    }
                                    const grp = el.closest('[role=group],'
                                        + '[role=radiogroup]');
                                    if (grp) {
                                        const a = grp.getAttribute('aria-label');
                                        if (a) return clean(a);
                                        const by = grp.getAttribute(
                                            'aria-labelledby');
                                        if (by) {
                                            const n = document.getElementById(by);
                                            if (n) return clean(n.textContent);
                                        }
                                    }
                                    return '';
                                }""", el) or name
                            grp = FormField(group_label, "radio", [], [],
                                            frame)
                            radios[name] = grp
                            fields.append(grp)
                        grp.options.append(self._label_for(frame, el))
                        grp.handle.append(el)
                    elif itype == "password":
                        fields.append(FormField(label, "password", [],
                                                el, frame))
                    elif itype == "checkbox":
                        fields.append(FormField(label, "checkbox", [],
                                                el, frame))
                    elif itype == "file":
                        fields.append(FormField(label, "file", [], el, frame))
                    elif tag == "textarea":
                        fields.append(FormField(label, "textarea", [],
                                                el, frame))
                    else:
                        fields.append(FormField(label, "text", [], el, frame))
                except Exception:  # noqa: BLE001 — element went stale
                    continue
            # a radio group's label: prefer the fieldset legend captured on
            # the first radio; fall back to the shared name
        return fields

    # -- filling --

    @staticmethod
    def _assign_file_roles(fields: list[FormField]) -> None:
        """Each file input gets exactly one role. Labels decide first;
        unlabeled inputs fall back to document order (resume slot comes
        before cover letter on every major ATS). The resume must never
        land in a cover-letter slot."""
        files = [f for f in fields if f.kind == "file"]
        for f in files:
            if re.search(r"cover\s*letter", f.label, re.I):
                f.role = "cover"
            elif re.search(r"resume|curriculum|\bcv\b", f.label, re.I):
                f.role = "resume"
        unassigned = [f for f in files if not f.role]
        if not any(f.role == "resume" for f in files) and unassigned:
            unassigned.pop(0).role = "resume"
        if not any(f.role == "cover" for f in files) and unassigned:
            unassigned.pop(0).role = "cover"

    def _field_value(self, f: FormField) -> str:
        """Current user-visible value of a field (for answer harvesting)."""
        try:
            if f.kind in ("text", "textarea", "combobox"):
                tag = f.handle.evaluate("e => e.tagName.toLowerCase()")
                if tag in ("input", "textarea"):
                    return (f.handle.input_value() or "").strip()
                return (f.handle.inner_text() or "").strip()
            if f.kind == "select":
                return (f.handle.evaluate(
                    "e => e.selectedIndex > 0 "
                    "? e.options[e.selectedIndex].textContent : ''")
                    or "").strip()
            if f.kind == "radio":
                for i, h in enumerate(f.handle):
                    if h.is_checked():
                        return f.options[i]
        except Exception:  # noqa: BLE001 — stale/re-rendered element
            pass
        return ""

    def _snapshot_answers(self, page, flagged: set[str]) -> dict[str, str]:
        """Read what the user has typed into the fields we couldn't
        answer. Job-specific prose (long-form, motivation) and consent
        boxes are never harvested — only reusable facts."""
        captured: dict[str, str] = {}
        for f in self._collect_fields(page):
            label = f.label.strip()
            # passwords are NEVER read back, whatever was flagged
            if label not in flagged or f.kind in ("file", "checkbox",
                                                  "password"):
                continue
            if _LONGFORM_RE.search(label) or _MOTIVATION_RE.search(label) \
                    or _CONSENT_RE.search(label):
                continue
            value = self._field_value(f)
            if value and len(value) <= 300:
                captured[label] = value
        return captured

    def _fill_one(self, f: FormField, report: ApplyReport) -> None:
        action, value, detail = classify_field(f, self.profile, self.listing)
        # a JS city autocomplete needs "City, ST" to disambiguate (there
        # are many Pittsfords); a plain text field wants just the city
        if action == "fill" and detail == "city" and f.kind == "combobox":
            state = self.profile.applicant.get("state", "").strip()
            if state and state.lower() not in value.lower():
                value = f"{value}, {state}"

        if action == "llm":
            if self.llm is None:
                report.fields.append(FieldReport(
                    f.label, "needs_you", "unrecognized (LLM unavailable)"))
                return
            llm_action, value = llm_field_answer(self.llm, f, self.profile)
            if llm_action == "fill":
                action, detail = "fill", "via local LLM"
            elif llm_action == "skip":
                report.fields.append(FieldReport(f.label, "skipped",
                                                 "optional per LLM"))
                return
            else:
                report.fields.append(FieldReport(f.label, "needs_you",
                                                 "couldn't be answered "
                                                 "from your profile"))
                return

        if action == "motivation":
            text = self.cover_text  # reuse the drafted letter when we have one
            if not text:
                try:
                    text = draft_motivation(
                        self.llm, self.profile, self.listing) \
                        if self.llm else ""
                except OllamaError:
                    text = ""
            if text:
                f.handle.fill(text)
                report.fields.append(FieldReport(
                    f.label, "filled", "drafted by local LLM — REVIEW IT"))
            else:
                report.fields.append(FieldReport(
                    f.label, "needs_you", "motivation question (draft "
                                          "unavailable)"))
            return

        if action == "needs_you":
            report.fields.append(FieldReport(f.label, "needs_you", detail))
            return
        if action == "skip":
            report.fields.append(FieldReport(f.label, "skipped", detail))
            return

        # action == fill
        try:
            if f.kind == "file":
                if f.role == "cover":
                    if self.cover_file is None:
                        report.fields.append(FieldReport(
                            f.label, "needs_you", "no cover letter drafted"))
                        return
                    f.handle.set_input_files(str(self.cover_file))
                    report.fields.append(FieldReport(
                        f.label, "filled",
                        f"{self.cover_file.name} — REVIEW IT"))
                    return
                if f.role != "resume":
                    report.fields.append(FieldReport(
                        f.label or "file upload", "needs_you",
                        "extra file slot — attach manually if needed"))
                    return
                f.handle.set_input_files(str(self.resume_file))
                report.fields.append(FieldReport(
                    f.label or "resume", "filled",
                    self.resume_file.name))
            elif f.kind == "select":
                opt = best_option(f.options, value)
                if opt is None:
                    report.fields.append(FieldReport(
                        f.label, "needs_you", f"no option matched '{value}'"))
                    return
                f.handle.select_option(label=opt)
                report.fields.append(FieldReport(f.label, "filled", opt))
            elif f.kind == "combobox":
                # JS dropdown: open it, read the rendered options, click
                # the match; Escape and flag when nothing matches
                f.handle.click()
                f.frame.wait_for_timeout(600)
                opt_els = f.frame.query_selector_all('[role="option"]')
                # searchable lists (country codes) are long/virtualized:
                # typing filters them down to the real options
                if len(opt_els) == 0 or len(opt_els) > 30:
                    try:
                        f.handle.fill("")
                        f.handle.type(re.sub(r"\s*\(.*", "", value)[:25],
                                      delay=25)
                        f.frame.wait_for_timeout(600)
                        opt_els = f.frame.query_selector_all(
                            '[role="option"]')
                    except Exception:  # noqa: BLE001 — not typeable
                        pass
                if not opt_els:  # one more beat for slow renders
                    f.frame.wait_for_timeout(700)
                    opt_els = f.frame.query_selector_all('[role="option"]')
                texts = [(o.inner_text() or "").strip() for o in opt_els]
                opt = best_option([t for t in texts if t], value)
                if opt is None:
                    f.frame.page.keyboard.press("Escape")
                    report.fields.append(FieldReport(
                        f.label, "needs_you",
                        f"no dropdown option matched '{value}'"))
                    return
                el = opt_els[texts.index(opt)]
                try:
                    el.scroll_into_view_if_needed(timeout=1000)
                except Exception:  # noqa: BLE001
                    pass
                clicked = False
                for how in ("click", "enter"):
                    try:
                        if how == "click":
                            el.click(timeout=1500)
                        else:
                            # react-select commits the highlighted option
                            f.handle.press("Enter")
                        f.frame.wait_for_timeout(250)
                        # list collapsed (no visible options) = it took
                        if not any(o.is_visible() for o in
                                   f.frame.query_selector_all('[role="option"]')):
                            clicked = True
                            break
                    except Exception:  # noqa: BLE001 — stale, try next way
                        continue
                report.fields.append(FieldReport(
                    f.label, "filled" if clicked else "needs_you",
                    opt if clicked else f"couldn't confirm '{opt}' selected"))
            elif f.kind == "radio":
                opt = best_option(f.options, value)
                if opt is None:
                    report.fields.append(FieldReport(
                        f.label, "needs_you", f"no option matched '{value}'"))
                    return
                idx = f.options.index(opt)
                f.handle[idx].check()
                report.fields.append(FieldReport(f.label, "filled", opt))
            else:
                f.handle.fill(value)
                report.fields.append(FieldReport(f.label, "filled", value))
        except Exception as e:  # noqa: BLE001 — keep going, report it
            report.fields.append(FieldReport(
                f.label, "needs_you", f"couldn't fill: {type(e).__name__}"))

    # texts that gate the real application page behind clicks. These are
    # NAVIGATION, not submission — the loop below only ever runs before
    # any form fields exist on the page.
    _INTERSTITIALS = [r"apply for this job", r"no thanks|take me to the job",
                      r"continue to application"]

    def _click_interstitials(self, context, page):
        """Aggregator listing pages (Adzuna especially) hide the actual
        application behind 'Apply for this job' -> 'No thanks, take me to
        the job'. Click through, following a new tab when one opens."""
        for pattern in self._INTERSTITIALS:
            clicked = False
            for role in ("link", "button"):
                loc = page.get_by_role(
                    role, name=re.compile(pattern, re.I)).first
                try:
                    if not loc.is_visible():
                        continue
                    # navigation only: a matching element inside a <form>
                    # could be a submit control — never click those
                    if loc.evaluate(
                            "e => e.type === 'submit' || !!e.closest('form')"):
                        continue
                    pages_before = list(context.pages)
                    loc.click()
                    page.wait_for_timeout(1800)
                    new = [pg for pg in context.pages
                           if pg not in pages_before]
                    if new:  # opened the employer page in a new tab
                        page = new[-1]
                        page.wait_for_load_state("domcontentloaded")
                        page.wait_for_timeout(1500)
                    clicked = True
                    break
                except Exception:  # noqa: BLE001 — not there, move on
                    continue
            if not clicked and pattern == self._INTERSTITIALS[0]:
                break  # no entry button at all — already on the form page
        return page

    _APPLICATION_H1 = re.compile(r"^\s*application for", re.I)
    APPLICATION_WAIT_S = 600

    def _find_application_page(self, context):
        """The tab (any tab, any frame) showing an application page —
        detected by an <h1> beginning with 'Application for'."""
        for pg in context.pages:
            try:
                for frame in pg.frames:
                    for h1 in frame.query_selector_all("h1"):
                        if self._APPLICATION_H1.match(
                                h1.inner_text() or ""):
                            return pg
            except Exception:  # noqa: BLE001 — page mid-navigation
                continue
        return None

    def _pick_form_page(self, context):
        """The open tab with the most fillable fields — Adzuna can redirect
        to any ATS, so we fill whatever page the user landed on."""
        best, best_n = None, -1
        for pg in context.pages:
            try:
                n = len(self._collect_fields(pg))
            except Exception:  # noqa: BLE001 — mid-navigation
                n = 0
            if n > best_n:
                best, best_n = pg, n
        return best or (context.pages[-1] if context.pages else None)

    def _await_manual_navigation(self, context, report: ApplyReport):
        """Adzuna flow: after the interstitial clicks, the user navigates
        the redirect/login maze to the real application page themselves,
        then presses Enter to signal ready. We then fill whichever open
        tab has the actual form."""
        print("\n" + "=" * 60)
        print("ADZUNA: I clicked through to the job. Now navigate to the "
              "actual application page yourself (log in / follow redirects "
              "as needed).")
        print("When the application form is on screen, press Enter here and "
              "I'll fill whatever page you landed on.")
        print("=" * 60)
        try:
            input("Press Enter when the application page is ready… ")
        except EOFError:
            report.error = "no console to prompt on"
            return None
        if not context.pages:
            report.error = "browser closed before filling"
            return None
        return self._pick_form_page(context)

    # markers of a CAPTCHA / bot-wall. We NEVER solve these — detect,
    # stop filling, and hand the page to the human (policy: no
    # countermeasure evasion of any kind).
    _CAPTCHA_JS = """() => {
        const has = sel => !!document.querySelector(sel);
        if (has('iframe[src*="recaptcha"]') || has('.g-recaptcha')
            || has('iframe[src*="hcaptcha"]') || has('.h-captcha')
            || has('iframe[src*="turnstile"]')
            || has('#px-captcha') || has('[data-captcha]')) return true;
        const t = (document.body ? document.body.innerText : '').toLowerCase();
        return t.includes('verify you are human')
            || t.includes('are you a robot')
            || t.includes('complete the captcha')
            || (t.includes('checking your browser') && t.includes('cloudflare'));
    }"""

    def _has_captcha(self, page) -> bool:
        try:
            return bool(page.evaluate(self._CAPTCHA_JS))
        except Exception:  # noqa: BLE001
            return False

    def _save_diagnostics(self, page, report: ApplyReport, stage: str) -> None:
        """On failure/CAPTCHA, drop a screenshot + DOM snapshot into
        diagnostics/ so the user can see next week why this one failed."""
        try:
            import time as _t  # noqa: PLC0415
            d = Path("diagnostics")
            d.mkdir(exist_ok=True)
            base = f"{report.listing_id}_{stage}_{int(_t.time())}"
            try:
                page.screenshot(path=str(d / f"{base}.png"), full_page=True)
            except Exception:  # noqa: BLE001 — headless/detached page
                pass
            try:
                (d / f"{base}.html").write_text(page.content(),
                                                encoding="utf-8")
            except Exception:  # noqa: BLE001
                pass
            report.diagnostics = base
        except Exception:  # noqa: BLE001 — diagnostics are never critical
            pass

    def run(self, keep_open: bool = True) -> ApplyReport:
        report = ApplyReport(self.listing.listing_id or 0, self.listing.url,
                             mode=application_mode(self.listing.url),
                             resume_used=self.resume_file.name)
        with self._pw() as p:
            # no_viewport: the page tracks the real window size, so the
            # user can resize/maximize while reviewing. Prefer the user's
            # installed Chrome build over bundled Chromium — it's their
            # real browser (standard UA); we do NOT mask automation.
            launch_kw = dict(headless=self.headless,
                             args=["--start-maximized"])
            browser = None
            if self.headless:  # tests: ephemeral, no profile writes
                try:
                    browser = p.chromium.launch(channel="chrome",
                                                **launch_kw)
                except Exception:  # noqa: BLE001 — Chrome not installed
                    browser = p.chromium.launch(**launch_kw)
                context = browser.new_context(no_viewport=True)
            else:
                # a persistent local profile: log into job boards ONCE by
                # hand and the session cookie survives future applies.
                # Credentials themselves are never typed or stored by us.
                profile_dir = str(Path("browser_profile").absolute())
                try:
                    context = p.chromium.launch_persistent_context(
                        profile_dir, channel="chrome", no_viewport=True,
                        **launch_kw)
                except Exception:  # noqa: BLE001 — Chrome not installed
                    context = p.chromium.launch_persistent_context(
                        profile_dir, no_viewport=True, **launch_kw)
            # fail fast: a widget that refuses input should become a
            # needs-you line in seconds, not a 30s-per-field stall
            context.set_default_timeout(5000)
            page = context.new_page()
            try:
                page.goto(self.listing.url, wait_until="domcontentloaded",
                          timeout=45000)
                page.wait_for_timeout(2500)
                page = self._click_interstitials(context, page)

                fillable = True
                if report.mode == "auto" and not self.headless \
                        and "adzuna" in self.listing.url.lower():
                    found = self._await_manual_navigation(context, report)
                    if found is None:
                        fillable = False
                    else:
                        page = found

                if report.mode == "manual":
                    report.fields.append(FieldReport(
                        "whole application", "needs_you",
                        "this ATS requires an account — filling is manual"))
                elif fillable:
                    fields = self._collect_fields(page)
                    if not fields:
                        # some boards need an Apply click to reveal the form
                        for text in ("Apply for this job", "Apply now",
                                     "Apply"):
                            btn = page.get_by_role(
                                "button", name=text).first
                            try:
                                if btn.is_visible():
                                    btn.click()
                                    page.wait_for_timeout(2000)
                                    break
                            except Exception:  # noqa: BLE001
                                continue
                        fields = self._collect_fields(page)
                    if not fields:
                        report.fields.append(FieldReport(
                            "form", "needs_you", "no fillable form found "
                            "on the page"))
                    self._assign_file_roles(fields)
                    for f in fields:
                        self._fill_one(f, report)
            except Exception as e:  # noqa: BLE001
                report.error = f"{type(e).__name__}: {e}"
                try:
                    self._save_diagnostics(page, report, "error")
                except Exception:  # noqa: BLE001
                    pass
            if keep_open and not self.headless:
                print(report.summary())
                print("\nBrowser stays open — review, finish the '!' "
                      "items, click submit, then close the window. "
                      "Answers you type into flagged questions are saved "
                      "for future applications.")
                flagged = {fr.label.strip() for fr in report.fields
                           if fr.action == "needs_you"}
                # poll while the user works: the last snapshot before the
                # window closes is what we keep (the DOM is gone after)
                try:
                    while True:
                        page.wait_for_timeout(4000)
                        snap = self._snapshot_answers(page, flagged)
                        if snap:
                            report.captured = snap
                except Exception:  # noqa: BLE001 — window closed
                    pass
            browser.close()
        return report
