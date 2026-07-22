"""LLM rubric scoring: a second opinion on the top mechanical matches.

The deterministic + embedding score (phase 4) is cheap and runs on
everything; the local LLM is slow (~seconds per listing), so it judges
only the best `top` candidates awaiting review. Its fit score blends
into the stored score and its rationale/concerns land on the listing —
that's what the dashboard shows under the ⚠/note line.

Already-judged listings (breakdown carries "llm") are skipped unless
--rejudge, and dealbreaker-capped listings are never sent — no point
spending tokens on a hard no.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from .db import Database
from .llm import OllamaClient
from .models import Listing, Profile

JUDGE_BLEND = 0.45  # final = 0.55*mechanical + 0.45*llm
CULL_THRESHOLD = 0.50  # judged listings below this are auto-rejected

# LLM concerns that contradict source-confirmed remote arrangement
_ARRANGEMENT_CON = re.compile(
    r"on.?site|in.?office|in.?person|relocat|hybrid|not (fully )?remote|"
    r"commut", re.I)

JUDGE_SCHEMA = {
    "type": "object",
    "properties": {
        "fit_score": {"type": "number", "minimum": 0, "maximum": 1},
        "seniority_match": {"type": "string",
                            "enum": ["below", "match", "above"]},
        "strengths": {"type": "array", "items": {"type": "string"},
                      "maxItems": 4},
        "concerns": {"type": "array", "items": {"type": "string"},
                     "maxItems": 4},
        "rationale": {"type": "string"},
    },
    "required": ["fit_score", "seniority_match", "strengths", "concerns",
                 "rationale"],
}


def _skill_label(s) -> str:
    """'Python (10 yrs)' when years are known — grounds seniority calls."""
    return f"{s.name} ({s.years:g} yrs)" if s.years else s.name


def _profile_block(profile: Profile) -> str:
    skills_love = ", ".join(_skill_label(s) for s in profile.skills
                            if s.enjoys)
    skills_meh = ", ".join(_skill_label(s) for s in profile.skills
                           if not s.enjoys)
    lines = [
        f"Narrative: {profile.narrative or '(none)'}",
        f"Target titles: {', '.join(profile.target_titles) or '(any)'}",
        f"Seniority: {profile.seniority or '(unspecified)'}",
        f"Skills they want to use: {skills_love or '(none listed)'}",
    ]
    if skills_meh:
        lines.append(f"Skills they can use but would rather not: {skills_meh}")
    if profile.min_salary:
        lines.append(f"Minimum salary: {profile.min_salary:,} "
                     f"{profile.salary_currency}")
    lines.append(f"Acceptable arrangements: {', '.join(profile.arrangements)}")
    if profile.locations:
        lines.append(f"Locations: {', '.join(profile.locations)}")
    if profile.dealbreakers:
        lines.append(f"Dealbreakers: {', '.join(profile.dealbreakers)}")
    if profile.industries_excluded:
        lines.append(f"Industries to avoid: "
                     f"{', '.join(profile.industries_excluded)}")
    if profile.learned_notes:
        lines.append("Learned preferences from their past feedback:")
        lines.extend(f"  - {n}" for n in profile.learned_notes)
    return "\n".join(lines)


def _skill_evidence(profile: Profile, listing: Listing) -> str:
    """Deterministic skill-overlap line: tells the model which of the
    candidate's skills the posting actually names, so strengths/concerns
    are anchored to the text instead of guessed."""
    if not profile.skills:
        return ""
    from .scoring import _skill_present
    text = f"{listing.title}\n{listing.description}".lower()
    hit = [s.name for s in profile.skills if _skill_present(s.name, text)]
    missing = [s.name for s in profile.skills
               if s.enjoys and s.proficiency >= 4
               and not _skill_present(s.name, text)]
    lines = []
    if hit:
        lines.append("Candidate skills named in this posting: "
                     + ", ".join(hit))
    if missing:
        lines.append("Top candidate skills NOT mentioned: "
                     + ", ".join(missing[:8]))
    return "\n".join(lines)


def build_prompt(profile: Profile, listing: Listing,
                 facts: dict | None = None) -> str:
    comp = listing.salary_raw or (
        f"{listing.salary_min or '?'}-{listing.salary_max or '?'} "
        f"{listing.salary_currency}"
        if (listing.salary_min or listing.salary_max) else "not listed")
    tags = ", ".join(listing.tags) if listing.tags else "(none)"
    company_line = f"Company: {listing.company}"
    if facts:
        from .companyinfo import facts_line
        fl = facts_line(facts)
        if fl:
            company_line += f" ({fl})"
        if facts.get("notes"):
            company_line += f"\nCompany reputation note: {facts['notes']}"
    return f"""You are a careful job-search assistant scoring one listing \
for one candidate.

CANDIDATE
{_profile_block(profile)}

LISTING
{company_line}
Title: {listing.title}
Location: {listing.location or 'unknown'}
Work arrangement: {listing.arrangement.upper()} — this comes from the \
source's structured data and is authoritative. Do NOT raise \
onsite/hybrid/relocation concerns for a REMOTE listing (a city in the \
location field is just the team's base) unless the description \
explicitly contradicts it.
Tags: {tags}
Compensation: {comp}
{_skill_evidence(profile, listing)}
Description:
{listing.description[:6000]}

Score fit_score from 0 (waste of their time) to 1 (they should apply \
today). Judge seniority_match relative to the candidate's level. List \
up to 4 short strengths (why this fits: matching skills, comp, growth) \
and up to 4 short concerns (missing skills, salary risk, arrangement \
mismatch, red flags in the posting). Base skill claims on the \
skill-overlap lines above and the description — do not invent stack \
matches. Write a 1-2 sentence rationale a busy candidate can act on."""


@dataclass
class JudgeReport:
    judged: int = 0
    skipped_judged: int = 0
    skipped_dealbreaker: int = 0
    culled: int = 0
    results: list[tuple[float, float, Listing]] = field(default_factory=list)

    def summary(self) -> str:
        lines = [f"Judged {self.judged} listings "
                 f"({self.skipped_judged} already judged, "
                 f"{self.skipped_dealbreaker} dealbreakers skipped)."]
        if self.culled:
            lines.append(f"Auto-culled {self.culled} judged listings under "
                         f"{CULL_THRESHOLD:.2f} -> Rejected tab.")
        # ASCII only: Windows consoles often run cp1252 and choke on arrows
        for new, old, l in self.results:
            direction = "+" if new > old else ("-" if new < old else "=")
            lines.append(f"  {old:.2f} -> {new:.2f} {direction}  "
                         f"[{l.listing_id}] {l.company} - {l.title}")
        return "\n".join(lines)


def cull_low_scores(db: Database,
                    statuses: tuple[str, ...] = ("new", "presented"),
                    threshold: float = CULL_THRESHOLD) -> int:
    """Judged inbox listings below the threshold move to Rejected: the
    user has said a sub-0.50 combined verdict means 'not for me'. Rows
    stay in the DB (dedup still works); no feedback row is written —
    the learner trains only on human verdicts."""
    culled = 0
    for l in db.all_listings():
        if (l.status in statuses and l.score is not None
                and "llm" in l.score_breakdown and l.score < threshold):
            db.update_score(l.listing_id, l.score, l.score_breakdown,
                            f"auto-culled (< {threshold:.2f}): {l.rationale}")
            db.set_status(l.listing_id, "rejected")
            culled += 1
    return culled


def judge_listings(db: Database, profile: Profile, client: OllamaClient,
                   top: int | None = 25, rejudge: bool = False,
                   statuses: tuple[str, ...] = ("new", "presented"),
                   on_result=None, cull: bool = True) -> JudgeReport:
    """top=None judges everything eligible. Best-mechanical-score first,
    each verdict committed as it lands — an interrupted run keeps its
    progress and the next run resumes with what's still unjudged. With
    cull (default), judged listings under CULL_THRESHOLD are auto-
    rejected afterwards — including ones judged in earlier runs."""
    report = JudgeReport()
    candidates = [l for l in db.all_listings()
                  if l.status in statuses and l.score is not None]
    candidates.sort(key=lambda l: l.score, reverse=True)

    picked: list[Listing] = []
    for l in candidates:
        if top is not None and len(picked) >= top:
            break
        if l.rationale.startswith("dealbreaker"):
            report.skipped_dealbreaker += 1
            continue
        if "llm" in l.score_breakdown and not rejudge:
            report.skipped_judged += 1
            continue
        picked.append(l)

    from .normalize import normalize_company
    for l in picked:
        facts = db.get_company_facts(normalize_company(l.company))
        verdict = client.chat_json(build_prompt(profile, l, facts),
                                   JUDGE_SCHEMA)
        fit = max(0.0, min(1.0, float(verdict["fit_score"])))
        # blend against the pure mechanical score, stable across re-judging
        mech = l.score_breakdown.get("mech", l.score)
        new_score = round((1 - JUDGE_BLEND) * mech + JUDGE_BLEND * fit, 4)
        breakdown = dict(l.score_breakdown)
        breakdown["mech"] = round(mech, 4)
        breakdown["llm"] = round(fit, 4)
        pros = [s.strip() for s in verdict.get("strengths", []) if s.strip()]
        cons = [c.strip() for c in verdict.get("concerns", []) if c.strip()]
        # structured data outranks the model: a source-confirmed remote
        # job can't have onsite/relocation concerns
        if l.arrangement == "remote":
            cons = [c for c in cons if not _ARRANGEMENT_CON.search(c)]
        if verdict.get("seniority_match") != "match":
            cons.insert(0, f"seniority: {verdict['seniority_match']} "
                           "the candidate's level")
        rationale = verdict.get("rationale", "").strip()
        db.update_score(l.listing_id, new_score, breakdown, rationale,
                        pros=pros, cons=cons)
        report.results.append((new_score, l.score, l))
        report.judged += 1
        if on_result is not None:
            on_result(new_score, l.score, l, report.judged, len(picked))

    if cull:
        report.culled = cull_low_scores(db, statuses)
    report.results.sort(key=lambda r: r[0], reverse=True)
    return report
