"""Listing normalization: salary extraction from description text,
arrangement refinement, and company-name canonicalization for dedup.

All heuristics are deliberately conservative — a missed salary just stays
blank, but a false positive would poison scoring and filtering later.
"""
from __future__ import annotations

import re
from datetime import datetime, timezone
from typing import Optional
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

from .models import Listing, Profile
from .sources.base import detect_arrangement

# ---------- company names ----------

_LEGAL_SUFFIXES = re.compile(
    r",?\s+(inc|incorporated|llc|ltd|limited|corp|corporation|co|company|"
    r"gmbh|plc|sa|ag)\.?$", re.I)
_PUNCT = re.compile(r"[^\w\s]")


def normalize_company(name: str) -> str:
    """"Acme, Inc." / "ACME Inc" / "acme" all map to "acme"."""
    n = name.strip().lower()
    prev = None
    while prev != n:  # peel stacked suffixes: "Acme Co, Inc."
        prev = n
        n = _LEGAL_SUFFIXES.sub("", n)
    n = _PUNCT.sub("", n)
    return re.sub(r"\s+", " ", n).strip()


# ---------- salary parsing ----------

_CUR_SYMBOLS = {"$": "USD", "£": "GBP", "€": "EUR"}
_NUM = r"\d{1,3}(?:,\d{3})*(?:\.\d+)?\s*[kK]?"
_RANGE_RE = re.compile(
    rf"([$£€])\s*({_NUM})\s*(?:-|–|—|to|through)\s*(?:[$£€]\s*)?({_NUM})")
_SINGLE_RE = re.compile(rf"(?:up to|starting at|from)\s+([$£€])\s*({_NUM})", re.I)
_HOURLY_CONTEXT = re.compile(r"(per\s+hour|hourly|/\s*hr\b|an\s+hour)", re.I)
_ANNUAL_HOURS = 2080

# sanity bounds: annual figures outside these are almost certainly not salary
# (e.g. "401(k)", "$500 stipend", "$5,000,000 revenue")
_MIN_ANNUAL, _MAX_ANNUAL = 20_000, 2_000_000
_MIN_HOURLY, _MAX_HOURLY = 12, 600


def _to_number(raw: str) -> float:
    raw = raw.strip().replace(",", "")
    mult = 1000 if raw[-1] in "kK" else 1
    if mult == 1000:
        raw = raw[:-1]
    return float(raw) * mult


def parse_salary(text: str) -> tuple[int | None, int | None, str, str]:
    """Extract (salary_min, salary_max, currency, matched_text) from free
    text. Hourly figures are annualized; the matched snippet is preserved
    so the original wording is never lost."""
    if not text:
        return None, None, "USD", ""
    for m in _RANGE_RE.finditer(text):
        symbol, lo_raw, hi_raw = m.group(1), m.group(2), m.group(3)
        lo, hi = _to_number(lo_raw), _to_number(hi_raw)
        if lo > hi:
            continue
        window = text[m.end():m.end() + 30]
        hourly = bool(_HOURLY_CONTEXT.search(window))
        if hourly:
            if not (_MIN_HOURLY <= lo <= _MAX_HOURLY and hi <= _MAX_HOURLY):
                continue
            lo, hi = lo * _ANNUAL_HOURS, hi * _ANNUAL_HOURS
        else:
            # bare numbers under 1000 in salary context mean thousands
            # ("$150 - $180K" happens; only trust it when the high end says k)
            if hi < 1000:
                continue
            if lo < 1000:
                lo *= 1000
            if not (_MIN_ANNUAL <= lo <= _MAX_ANNUAL
                    and _MIN_ANNUAL <= hi <= _MAX_ANNUAL):
                continue
        snippet = text[m.start():m.end() + (30 if hourly else 0)].strip()
        return int(lo), int(hi), _CUR_SYMBOLS[symbol], snippet
    m = _SINGLE_RE.search(text)
    if m:
        val = _to_number(m.group(2))
        if _MIN_ANNUAL <= val <= _MAX_ANNUAL:
            return None, int(val), _CUR_SYMBOLS[m.group(1)], m.group(0)
    return None, None, "USD", ""


# ---------- arrangement refinement ----------

_STRONG_REMOTE = re.compile(
    r"\b(fully remote|100% remote|remote.first|remote only|"
    r"work from anywhere)\b", re.I)
# phrases where "remote" describes coworkers/culture, not this job
_REMOTE_NOISE = re.compile(
    r"remote (team(s|mates)?|colleagues|coworkers|employees|workers|"
    r"culture|collaboration|offices)", re.I)
_LOOSE_HYBRID = re.compile(r"\bhybrid\b", re.I)
_LOOSE_ONSITE = re.compile(r"\b(on.?site|in.?office|in.?person)\b", re.I)
_LOOSE_REMOTE = re.compile(r"\b(remote|work from home|wfh)\b", re.I)


def refine_arrangement(listing: Listing) -> str:
    """Fill in arrangement from tags, description, and location when the
    source metadata didn't say. Detection is generous because anything
    still unknown afterwards gets ASSUMED ONSITE (user's rule) and
    hidden by a remote-only profile — a false 'remote' surfaces for the
    user to reject, a false 'onsite' hides a good job forever."""
    if listing.arrangement != "unknown":
        return listing.arrangement
    for tag in listing.tags:
        detected = detect_arrangement(tag)
        if detected != "unknown":
            return detected
    desc = listing.description[:4000]
    if _STRONG_REMOTE.search(desc):
        return "remote"
    detected = detect_arrangement(listing.location)
    if detected != "unknown":
        return detected
    # looser description scan, explicit modes first
    if _LOOSE_HYBRID.search(desc):
        return "hybrid"
    if _LOOSE_ONSITE.search(desc):
        return "onsite"
    if _LOOSE_REMOTE.search(_REMOTE_NOISE.sub("", desc)):
        return "remote"
    return "unknown"


def assume_onsite(listing: Listing) -> None:
    """No indication anywhere → the user's rule says treat it as onsite.
    Tagged so the dashboard shows the label is an assumption."""
    if listing.arrangement == "unknown":
        listing.arrangement = "onsite"
        if "assumed-onsite" not in listing.tags:
            listing.tags.append("assumed-onsite")


# ---------- URL identity ----------

_TRACKING_KEYS = {"gclid", "fbclid", "msclkid"}


def canonical_url_key(url: str) -> str:
    """Stable identity for a posting URL, used by the seen cache and
    mirror dedup — NOT for display (stored/clickable URLs keep their
    params, which some sites require).

    Adzuna embeds a per-request session token (?se=...&v=...) in every
    redirect URL, so the same ad looks brand new each collect run; its
    stable identity is host + /land/ad/{id}. Everywhere else, tracking
    params and fragments are dropped and the rest kept, sorted."""
    if not url:
        return ""
    parts = urlsplit(url.strip())
    host = parts.netloc.lower()
    if host.endswith("adzuna.com") and parts.path.startswith("/land/ad/"):
        return f"{host}{parts.path}"
    params = sorted(
        (k, v) for k, v in parse_qsl(parts.query, keep_blank_values=True)
        if not k.lower().startswith("utm_") and k.lower() not in _TRACKING_KEYS)
    return urlunsplit((parts.scheme.lower(), host, parts.path,
                       urlencode(params), ""))


# ---------- posting age ----------

def posting_age_days(posted_at: str,
                     now: Optional[datetime] = None) -> Optional[float]:
    """Age in days from an ISO-ish timestamp ('2026-07-01',
    '2026-06-26T12:00:00Z', offset forms). None when unparseable."""
    if not posted_at:
        return None
    raw = posted_at.strip().replace("Z", "+00:00")
    try:
        dt = datetime.fromisoformat(raw)
    except ValueError:
        try:  # some sources append precision fromisoformat (3.10) rejects
            dt = datetime.fromisoformat(raw[:19])
        except ValueError:
            return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    now = now or datetime.now(timezone.utc)
    return (now - dt).total_seconds() / 86400


# ---------- location scope (US vs foreign) ----------

_US_MARKERS = re.compile(
    r"\b(usa?|u\.s\.a?\.?|united states|american?\b.{0,3}only)\b", re.I)
# ", XX" postal style is a strong US-state signal (uppercase only — 'de'
# as a word could be German)
_US_STATE_POSTAL = re.compile(r",\s*(A[LKZR]|C[AOT]|D[EC]|FL|GA|HI|I[DLNA]|"
                              r"K[SY]|LA|M[EDAINSOT]|N[EVHJMYCD]|O[HKR]|PA|"
                              r"RI|S[CD]|T[NX]|UT|V[TA]|W[AVIY])\b")
_US_STATE_NAMES = re.compile(
    r"\b(alabama|alaska|arizona|arkansas|california|colorado|connecticut|"
    r"delaware|florida|georgia|hawaii|idaho|illinois|indiana|iowa|kansas|"
    r"kentucky|louisiana|maine|maryland|massachusetts|michigan|minnesota|"
    r"mississippi|missouri|montana|nebraska|nevada|new hampshire|new jersey|"
    r"new mexico|new york|north carolina|north dakota|ohio|oklahoma|oregon|"
    r"pennsylvania|rhode island|south carolina|south dakota|tennessee|texas|"
    r"utah|vermont|virginia|washington|west virginia|wisconsin|wyoming|"
    r"district of columbia|county)\b", re.I)
_GLOBAL_MARKERS = re.compile(
    r"\b(worldwide|anywhere|global|north america|americas)\b", re.I)
_FOREIGN_MARKERS = re.compile(
    r"\b(canada|mexico|brazil|argentina|colombia|chile|peru|uruguay|"
    r"united kingdom|uk|england|scotland|ireland|france|germany|spain|"
    r"portugal|italy|netherlands|belgium|switzerland|austria|poland|"
    r"czechia|czech republic|hungary|romania|bulgaria|greece|croatia|"
    r"serbia|ukraine|estonia|latvia|lithuania|sweden|norway|denmark|"
    r"finland|iceland|israel|turkey|india|pakistan|bangladesh|sri lanka|"
    r"china|japan|korea|taiwan|hong kong|singapore|malaysia|indonesia|"
    r"thailand|vietnam|philippines|australia|new zealand|south africa|"
    r"nigeria|kenya|egypt|ghana|emea|apac|latam|europe|asia|africa|"
    r"oceania|central america|south america|"
    r"bengaluru|bangalore|hyderabad|pune|chennai|mumbai|delhi|noida|"
    r"gurgaon|gurugram|kolkata|dublin|london|manchester|edinburgh|toronto|"
    r"vancouver|montreal|ottawa|calgary|berlin|munich|hamburg|amsterdam|"
    r"paris|madrid|barcelona|lisbon|warsaw|krakow|prague|budapest|"
    r"bucharest|zurich|stockholm|copenhagen|oslo|helsinki|tel aviv|"
    r"s[aã]o paulo|belo horizonte|campinas|florian[oó]polis|curitiba|"
    r"mexico city|guadalajara|monterrey|montevideo|buenos aires|bogot[aá]|"
    r"santiago|lima|tokyo|osaka|seoul|taipei|shanghai|beijing|shenzhen|"
    r"jakarta|kuala lumpur|bangkok|hanoi|manila|sydney|melbourne|brisbane|"
    r"perth|auckland|wellington|cairo|lagos|nairobi|cape town|johannesburg)"
    r"\b", re.I)


def location_scope(location: str) -> str:
    """'us' | 'global' (workable from the US) | 'foreign' | 'unknown'.
    US evidence wins over foreign mentions ('US, Canada' is workable);
    only positive foreign evidence marks a listing foreign — an
    unrecognized bare city name must not hide a US job."""
    loc = (location or "").strip()
    if not loc:
        return "unknown"
    if _US_MARKERS.search(loc) or _US_STATE_POSTAL.search(loc) \
            or _US_STATE_NAMES.search(loc):
        return "us"
    if _GLOBAL_MARKERS.search(loc):
        return "global"
    if _FOREIGN_MARKERS.search(loc):
        return "foreign"
    return "unknown"


def _wants_us_only(profile: Profile) -> bool:
    return any(l.lower().strip() in
               ("us", "usa", "u.s.", "u.s.a.", "united states")
               for l in profile.locations)


# ---------- hard filters ----------

_CONTRACT_TAG = re.compile(
    r"\b(contract|contractor|temporary|temp|freelance|c2c|1099|"
    r"fixed.?term)\b", re.I)
_CONTRACT_TITLE = re.compile(
    r"\b(contract|contractor|c2c|corp.to.corp|1099|freelance|"
    r"\d+\s*.?\s*(month|mo|week|wk)s?\s+contract)\b", re.I)
_CONTRACT_DESC = re.compile(
    r"\b(contract\s+(position|role|opportunity|assignment|basis|duration|"
    r"length|term)|contract.to.hire|c2c|corp.to.corp|w2\s+contract|"
    r"1099\s+(contractor|basis|position)|this is a \d+\s*month contract)\b",
    re.I)


def is_contract(listing: Listing) -> bool:
    """Contract/temp/freelance detection: source tags are authoritative,
    titles are strong, descriptions need an explicit phrase (a benefits
    blurb mentioning '401k for contractors' shouldn't trip this)."""
    if any(_CONTRACT_TAG.search(t) for t in listing.tags):
        return True
    if _CONTRACT_TITLE.search(listing.title):
        return True
    return bool(_CONTRACT_DESC.search(listing.description[:6000]))


def hard_filter_reason(listing: Listing, profile: Profile) -> str:
    """Reasons a listing should never reach the user's list, per their
    stated requirements. Empty string = passes.

    Arrangement is only enforced when the source *told us* the mode —
    an 'unknown' isn't evidence of a violation, and the LLM judge still
    sees the description."""
    if (listing.arrangement != "unknown"
            and profile.arrangements
            and listing.arrangement not in profile.arrangements):
        return f"{listing.arrangement}, not {'/'.join(profile.arrangements)}"
    if profile.exclude_contract and is_contract(listing):
        return "contract/temp role"
    if _wants_us_only(profile) \
            and location_scope(listing.location) == "foreign":
        return f"outside the US ({listing.location[:40]})"
    if profile.max_age_days:
        age = posting_age_days(listing.posted_at or "")
        if age is not None and age > profile.max_age_days:
            return (f"stale: posted {int(age)}d ago "
                    f"(limit {profile.max_age_days}d)")
    return ""


# ---------- entry point ----------

def normalize_listing(listing: Listing) -> Listing:
    """Mutates and returns the listing. Called on everything a source
    adapter fetched, before dedup/storage."""
    listing.company = listing.company.strip()
    listing.title = listing.title.strip()
    listing.location = listing.location.strip()
    # aggregator-*estimated* figures (Adzuna's predictions) yield to a
    # range the posting text actually states; stated adapter values are
    # never second-guessed
    estimated = "salary-estimated" in listing.tags
    if (listing.salary_min is None and listing.salary_max is None) \
            or estimated:
        text = listing.description if estimated \
            else (listing.salary_raw or listing.description)
        lo, hi, cur, snippet = parse_salary(text)
        if lo or hi:
            listing.salary_min, listing.salary_max = lo, hi
            listing.salary_currency = cur
            if estimated or not listing.salary_raw:
                listing.salary_raw = snippet
            if estimated:
                listing.tags.remove("salary-estimated")
    listing.arrangement = refine_arrangement(listing)
    assume_onsite(listing)
    return listing
