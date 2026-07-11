"""Interactive profile interview.

Plain input()-based so it works in any terminal. Every question is skippable;
the profile can be re-run or edited later, and the feedback loop refines it
over time, so the first pass doesn't need to be exhaustive.
"""
from __future__ import annotations

from typing import Optional

from .models import ExperienceEntry, Profile, SkillEntry


def _ask(prompt: str, default: str = "") -> str:
    suffix = f" [{default}]" if default else ""
    val = input(f"{prompt}{suffix}: ").strip()
    return val or default


def _ask_int(prompt: str) -> Optional[int]:
    raw = _ask(prompt)
    if not raw:
        return None
    digits = "".join(c for c in raw if c.isdigit())
    if not digits:
        return None
    n = int(digits)
    # interpret "150" or "150k" style answers as thousands
    if n < 1000 and ("k" in raw.lower() or n >= 20):
        n *= 1000
    return n


def _ask_list(prompt: str) -> list[str]:
    raw = _ask(f"{prompt} (comma-separated)")
    return [item.strip() for item in raw.split(",") if item.strip()]


def _ask_multiline(prompt: str) -> str:
    print(f"{prompt} (finish with an empty line):")
    lines = []
    while True:
        line = input()
        if not line.strip():
            break
        lines.append(line)
    return "\n".join(lines)


def run_interview(existing: Optional[Profile] = None) -> Profile:
    p = existing or Profile()
    print("\n=== JobScout profile interview ===")
    print("Everything is optional — press Enter to skip a question.\n")

    p.name = _ask("Your name", p.name)

    print("\n--- Professional narrative ---")
    print("A few sentences about your background, what you're great at, and")
    print("what you want next. This powers semantic matching, so write it like")
    print("you'd describe yourself to a recruiter you trust.")
    narrative = _ask_multiline("Narrative")
    if narrative:
        p.narrative = narrative

    print("\n--- Experience ---")
    while True:
        title = _ask("Role title (Enter to stop adding roles)")
        if not title:
            break
        company = _ask("  Company")
        years_raw = _ask("  Years in role")
        years = float(years_raw) if years_raw.replace(".", "").isdigit() else None
        summary = _ask("  One-line summary of what you did")
        p.experiences.append(ExperienceEntry(title, company, years, summary))

    print("\n--- Skills ---")
    print("List skills; you'll rate each 1-5 and say whether you *want* to use it.")
    for name in _ask_list("Skills"):
        rating_raw = _ask(f"  {name} proficiency 1-5", "3")
        rating = int(rating_raw) if rating_raw.isdigit() else 3
        enjoys = _ask(f"  Want to keep using {name}? y/n", "y").lower().startswith("y")
        p.skills.append(SkillEntry(name, max(1, min(5, rating)), enjoys=enjoys))

    print("\n--- Targets ---")
    p.target_titles = _ask_list("Target job titles") or p.target_titles
    p.seniority = _ask("Seniority level (e.g. mid, senior, staff, manager)", p.seniority)
    p.search_terms = _ask_list("Search terms for job boards (defaults to target titles)") \
        or p.target_titles

    print("\n--- Constraints ---")
    p.min_salary = _ask_int("Minimum acceptable annual salary (e.g. 150k)") or p.min_salary
    arr = _ask_list("Acceptable arrangements: remote / hybrid / onsite")
    if arr:
        p.arrangements = [a.lower() for a in arr if a.lower() in
                          ("remote", "hybrid", "onsite")]
    p.locations = _ask_list("Acceptable locations (metros, states, or 'US')") \
        or p.locations
    p.exclude_contract = not _ask(
        "Include contract/temp roles? y/n", "n").lower().startswith("y")
    age_raw = _ask("Only show jobs posted in the last N days (blank = no limit)")
    if age_raw.isdigit() and int(age_raw) > 0:
        p.max_age_days = int(age_raw)
    p.industries_preferred = _ask_list("Industries you'd prefer") or p.industries_preferred
    p.industries_excluded = _ask_list("Industries to exclude") or p.industries_excluded
    p.dealbreakers = _ask_list("Any dealbreakers (free text)") or p.dealbreakers

    print("\nProfile captured. You can edit it anytime with "
          "`jobscout profile edit` or rerun `jobscout profile interview`.\n")
    return p


def summarize(p: Profile) -> str:
    lines = [f"Name: {p.name or '—'}",
             f"Seniority: {p.seniority or '—'}",
             f"Target titles: {', '.join(p.target_titles) or '—'}",
             f"Search terms: {', '.join(p.search_terms) or '—'}",
             f"Min salary: {p.min_salary or '—'} {p.salary_currency}",
             f"Arrangements: {', '.join(p.arrangements)}",
             f"Locations: {', '.join(p.locations) or '—'}",
             f"Skills: {', '.join(s.name for s in p.skills) or '—'}",
             f"Experience entries: {len(p.experiences)}",
             f"Excluded industries: {', '.join(p.industries_excluded) or '—'}",
             f"Dealbreakers: {', '.join(p.dealbreakers) or '—'}"]
    if p.narrative:
        lines.append(f"\nNarrative:\n{p.narrative}")
    return "\n".join(lines)
