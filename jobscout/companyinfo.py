"""Company trustworthiness facts: approximate size, age, and reputation
notes for each company whose listings the user sees.

Sources, in trust order:
1. Wikidata (free, open, structured): inception (P571) and employee
   count (P1128, with its as-of year). Covers established companies.
2. The local LLM's training knowledge as a fallback for gaps — clearly
   marked unverified. This is also the only honest channel for
   "turnover" signals (layoffs, reputation): no free structured source
   for employee churn exists (Glassdoor/LinkedIn forbid scraping,
   Crunchbase is paid), so notes are best-effort and labeled as such.

Facts are cached per normalized company name; each company is looked up
once, ever (re-run `jobscout companies facts --refresh <name>` never
needed in practice — size/age change slowly).
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Optional

from .db import Database
from .llm import OllamaClient, OllamaError
from .normalize import normalize_company
from .sources.base import PoliteSession

WIKIDATA_API = "https://www.wikidata.org/w/api.php"

# staffing agencies / consultancies rarely run their own ATS board and
# tend to have no public size/age data — used to skip them when probing
# slugs from seen company names. Deliberately narrow (clear staffing
# signals only), so real tech firms with "Technologies"/"Systems" in the
# name aren't excluded.
_AGENCY_RE = re.compile(
    r"\b(staffing|recruit(ing|ment|ers)|consult(ing|ants|ancy)|"
    r"talent\s|resourc(es|ing)|placements?|manpower|workforce|"
    r"it\s+services|professional\s+services)\b", re.I)

# a search hit must look like a business before we trust its claims
_COMPANY_DESC = re.compile(
    r"compan|corporat|business|enterprise|startup|firm|software|"
    r"technolog|manufactur|retail|bank|insur|provider|platform|"
    r"conglomerate|subsidiary|brand|chain|agency|studio|developer|"
    r"operator|airline|carrier|labs?\b", re.I)

LLM_FACTS_SCHEMA = {
    "type": "object",
    "properties": {
        "known": {"type": "boolean"},
        "founded": {"type": "string"},
        "employees": {"type": "integer"},
        "notes": {"type": "string"},
    },
    "required": ["known", "founded", "employees", "notes"],
}


def _wd_year(time_str: str) -> str:
    # wikidata times look like "+2010-00-00T00:00:00Z"
    m = re.match(r"[+-](\d{4})", time_str or "")
    return m.group(1) if m else ""


def fetch_wikidata(http: PoliteSession, name: str) -> Optional[dict]:
    """founded/employees from the best business-shaped Wikidata match."""
    search = http.get_json(WIKIDATA_API, params={
        "action": "wbsearchentities", "search": name, "language": "en",
        "type": "item", "limit": 5, "format": "json"})
    for hit in (search or {}).get("search", []):
        desc = hit.get("description", "") or ""
        if not _COMPANY_DESC.search(desc):
            continue
        entity = http.get_json(WIKIDATA_API, params={
            "action": "wbgetentities", "ids": hit["id"],
            "props": "claims", "format": "json"})
        claims = ((entity or {}).get("entities", {})
                  .get(hit["id"], {}).get("claims", {}))
        founded = ""
        for c in claims.get("P571", []):
            founded = _wd_year(((c.get("mainsnak", {}).get("datavalue", {})
                                 or {}).get("value", {}) or {}).get("time", ""))
            if founded:
                break
        employees, asof = None, ""
        best_year = ""
        for c in claims.get("P1128", []):  # prefer the most recent count
            val = ((c.get("mainsnak", {}).get("datavalue", {}) or {})
                   .get("value", {}) or {})
            amount = val.get("amount")
            if amount is None:
                continue
            year = ""
            for q in (c.get("qualifiers", {}) or {}).get("P585", []):
                year = _wd_year((q.get("datavalue", {}) or {})
                                .get("value", {}).get("time", ""))
                break
            if employees is None or year > best_year:
                try:
                    employees = int(float(amount))
                except (TypeError, ValueError):
                    continue
                asof, best_year = year, year
        if founded or employees is not None:
            return {"display_name": hit.get("label", name),
                    "founded": founded, "employees": employees,
                    "employees_asof": asof, "source": "wikidata",
                    "notes": ""}
    return None


def fetch_llm(client: OllamaClient, name: str,
              context: str = "") -> Optional[dict]:
    """Training-data knowledge, confidence-gated and marked unverified.
    Notes carry the closest thing to turnover data that exists freely:
    known layoffs and workplace reputation."""
    prompt = f"""What do you reliably know about the company "{name}"
{f'({context}) ' if context else ''}from your training data?
- founded: founding year as a 4-digit string, or "" if unsure
- employees: approximate current headcount, or 0 if unsure
- notes: one or two short sentences on anything a job seeker should
  know about stability/turnover: major layoffs, hiring freezes, very
  high churn reputation, acquisitions, shutdown risk. "" if nothing
  notable is reliably known.
- known: false if you don't confidently recognize this specific company
  (common name collisions count as not knowing). NEVER guess."""
    try:
        out = client.chat_json(prompt, LLM_FACTS_SCHEMA)
    except OllamaError:
        return None
    if not out.get("known"):
        return None
    founded = out.get("founded", "")
    founded = founded if re.fullmatch(r"\d{4}", founded or "") else ""
    employees = out.get("employees") or 0
    notes = (out.get("notes") or "").strip()
    if notes:
        notes = f"[unverified, LLM training data] {notes}"
    if not (founded or employees or notes):
        return None
    return {"display_name": name, "founded": founded,
            "employees": employees if employees > 0 else None,
            "employees_asof": "", "source": "llm", "notes": notes}


def enrich_company(db: Database, name: str,
                   http: Optional[PoliteSession] = None,
                   client: Optional[OllamaClient] = None) -> dict:
    """Cached facts for one company; fetches on first sight."""
    norm = normalize_company(name)
    cached = db.get_company_facts(norm)
    if cached is not None:
        return cached
    http = http or PoliteSession()
    facts = fetch_wikidata(http, name)
    llm_facts = fetch_llm(client, name) if client is not None else None
    if facts and llm_facts:
        # wikidata numbers win; the LLM contributes what wikidata lacks
        if not facts["founded"]:
            facts["founded"] = llm_facts["founded"]
        if facts["employees"] is None:
            facts["employees"] = llm_facts["employees"]
        facts["notes"] = llm_facts["notes"]
        facts["source"] = "wikidata+llm" if (
            llm_facts["notes"] or llm_facts["founded"]
            or llm_facts["employees"]) else "wikidata"
    elif llm_facts:
        facts = llm_facts
    elif facts is None:
        facts = {"display_name": name, "founded": "", "employees": None,
                 "employees_asof": "", "source": "none", "notes": ""}
    db.save_company_facts(norm, facts["display_name"], facts["founded"],
                          facts["employees"], facts["employees_asof"],
                          facts["source"], facts["notes"])
    return db.get_company_facts(norm)


@dataclass
class EnrichReport:
    looked_up: int = 0
    with_facts: int = 0
    cached: int = 0
    companies: list[str] = field(default_factory=list)

    def summary(self) -> str:
        return (f"Company facts: {self.looked_up} looked up "
                f"({self.with_facts} yielded data), {self.cached} already "
                "cached.")


def enrich_missing(db: Database, client: Optional[OllamaClient] = None,
                   limit: Optional[int] = None, on_each=None) -> EnrichReport:
    """Fetch facts for every company in the active pipeline that has
    none yet. Safe to run repeatedly — the cache makes it incremental."""
    report = EnrichReport()
    http = PoliteSession()
    active = ("new", "presented", "interested", "submitted", "applied")
    seen: set[str] = set()
    for l in db.all_listings():
        if l.status not in active or not l.company.strip():
            continue
        norm = normalize_company(l.company)
        if norm in seen:
            continue
        seen.add(norm)
        cached = db.get_company_facts(norm)
        if cached is not None:
            # one-time LLM upgrade for rows fetched while Ollama was off
            if client is not None and "llm" not in cached["source"]:
                if limit is not None and report.looked_up >= limit:
                    continue
                facts = upgrade_with_llm(db, client, cached)
                report.looked_up += 1
                if on_each is not None:
                    on_each(l.company, facts)
            else:
                report.cached += 1
            continue
        if limit is not None and report.looked_up >= limit:
            continue
        facts = enrich_company(db, l.company, http, client)
        report.looked_up += 1
        if not facts["source"].startswith("none"):
            report.with_facts += 1
            report.companies.append(l.company)
        if on_each is not None:
            on_each(l.company, facts)
    return report


def upgrade_with_llm(db: Database, client: OllamaClient,
                     facts: dict) -> dict:
    """A cached row that was never LLM-checked (Ollama was offline at
    fetch time) gets its one LLM pass: fills gaps, adds notes. The
    source gains an llm marker either way so the check never repeats."""
    llm_facts = fetch_llm(client, facts["display_name"] or
                          facts["company_norm"])
    base_source = facts["source"].replace("+llm", "")
    if llm_facts:
        founded = facts["founded"] or llm_facts["founded"]
        employees = facts["employees"] if facts["employees"] is not None \
            else llm_facts["employees"]
        notes = llm_facts["notes"]
        source = "wikidata+llm" if base_source == "wikidata" else "llm"
    else:
        founded, employees = facts["founded"], facts["employees"]
        notes = facts["notes"]
        source = base_source + "+llm"
    db.save_company_facts(facts["company_norm"], facts["display_name"],
                          founded, employees, facts["employees_asof"],
                          source, notes)
    return db.get_company_facts(facts["company_norm"])


def facts_line(facts: Optional[dict]) -> str:
    """Compact human-readable summary for cards and prompts."""
    if not facts:
        return ""
    parts = []
    if facts.get("employees"):
        asof = f" ({facts['employees_asof']})" if facts.get("employees_asof") \
            else ""
        parts.append(f"~{facts['employees']:,} employees{asof}")
    if facts.get("founded"):
        parts.append(f"founded {facts['founded']}")
    return " · ".join(parts)
