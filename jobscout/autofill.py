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


# ---------- field model ----------

@dataclass
class FormField:
    label: str
    kind: str                    # text | textarea | select | radio | checkbox | file
    options: list[str] = field(default_factory=list)
    handle: object = None        # playwright element/group handle(s)
    frame: object = None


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
        if self.attention:
            s += " | NEEDS YOU: " + "; ".join(self.attention[:12])
        if self.error:
            s += f" | error: {self.error}"
        return s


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

_YES_RE = re.compile(r"^\s*(y(es)?|true|1)\s*$", re.I)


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
    return ""


def classify_field(f: FormField, profile: Profile) -> tuple[str, str, str]:
    """→ (action, value, detail). action: fill | needs_you | skip | llm."""
    label = f.label.strip()
    if not label:
        return "skip", "", "unlabeled"
    if f.kind == "checkbox" or _CONSENT_RE.search(label):
        return "needs_you", "", "consent/checkbox — always yours to tick"
    if f.kind == "file":
        return "fill", "__resume__", ""
    if _LONGFORM_RE.search(label):
        return "needs_you", "", "long-form question about your experience"
    if _MOTIVATION_RE.search(label):
        auto = _YES_RE.match(profile.applicant.get("auto_motivation", ""))
        return ("motivation", "", "") if auto else \
            ("needs_you", "", "motivation question (auto_motivation is off)")
    for pattern, key in _MATCHERS:
        if pattern.search(label):
            value = applicant_value(key, profile)
            if value:
                return "fill", value, key
            return "needs_you", "", f"no profile answer for '{key}' — " \
                                    "re-run: jobscout profile interview"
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


def draft_motivation(client: OllamaClient, profile: Profile,
                     listing: Listing) -> str:
    prompt = f"""Draft a short answer (120-170 words, first person, plain
text, no salutation) to "Why do you want to work at {listing.company}?"
for this candidate. Be specific to the role, honest, and grounded ONLY
in the candidate background below — do not invent projects or facts.

Candidate: {profile.narrative}
Role: {listing.title} at {listing.company}
Posting excerpt: {listing.description[:1500]}"""
    out = client.chat_json(prompt, MOTIVATION_SCHEMA, temperature=0.5)
    return out.get("text", "").strip()


# ---------- the filler ----------

class FormFiller:
    """Drives a real (headed) browser via Playwright. Import of
    playwright happens at construction so the rest of JobScout never
    needs it installed."""

    def __init__(self, profile: Profile, listing: Listing,
                 resume_file: Path, llm: Optional[OllamaClient] = None,
                 headless: bool = False):
        from playwright.sync_api import sync_playwright  # noqa: PLC0415
        self._pw = sync_playwright
        self.profile = profile
        self.listing = listing
        self.resume_file = resume_file
        self.llm = llm
        self.headless = headless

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
                    ":not([type=button]), textarea, select")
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

    def _fill_one(self, f: FormField, report: ApplyReport) -> None:
        action, value, detail = classify_field(f, self.profile)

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
            try:
                text = draft_motivation(self.llm, self.profile, self.listing) \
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

    def run(self, keep_open: bool = True) -> ApplyReport:
        report = ApplyReport(self.listing.listing_id or 0, self.listing.url,
                             mode=application_mode(self.listing.url),
                             resume_used=self.resume_file.name)
        with self._pw() as p:
            browser = p.chromium.launch(headless=self.headless)
            page = browser.new_page()
            try:
                page.goto(self.listing.url, wait_until="domcontentloaded",
                          timeout=45000)
                page.wait_for_timeout(2500)

                if report.mode == "manual":
                    report.fields.append(FieldReport(
                        "whole application", "needs_you",
                        "this ATS requires an account — filling is manual"))
                else:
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
                    for f in fields:
                        self._fill_one(f, report)
            except Exception as e:  # noqa: BLE001
                report.error = f"{type(e).__name__}: {e}"
            if keep_open and not self.headless:
                print(report.summary())
                print("\nBrowser stays open — review, finish the '!' "
                      "items, click submit, then close the window.")
                try:
                    page.wait_for_event("close", timeout=0)
                except Exception:  # noqa: BLE001 — browser closed entirely
                    pass
            browser.close()
        return report
