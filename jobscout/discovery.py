"""ATS board auto-discovery.

Aggregator results constantly reveal which companies run which ATS: an
Adzuna/JobSpy listing whose URL (or direct-application URL) points at
greenhouse.io, lever.co, ashbyhq.com, or smartrecruiters.com gives away
the company's board slug. Harvesting those grows the crawl registry
organically toward companies that post the kinds of jobs the user
searches for — no external company dataset needed.

collect runs this on every fetched listing; `jobscout companies
discover` sweeps URLs already stored in the database.
"""
from __future__ import annotations

import re
from typing import Iterable, Optional

from .db import Database

# order matters: the embed form must match before the generic board form,
# or "embed" would be captured as a slug
_PATTERNS: list[tuple[str, re.Pattern]] = [
    ("greenhouse",
     re.compile(r"greenhouse\.io/embed/job_app\?for=([A-Za-z0-9_-]+)", re.I)),
    ("greenhouse",
     re.compile(r"(?:boards|job-boards)\.greenhouse\.io/([A-Za-z0-9_-]+)", re.I)),
    ("lever",
     re.compile(r"jobs\.(?:eu\.)?lever\.co/([A-Za-z0-9_-]+)", re.I)),
    ("ashby",
     re.compile(r"jobs\.ashbyhq\.com/([A-Za-z0-9_.%-]+)", re.I)),
    ("smartrecruiters",
     re.compile(r"(?:jobs|careers)\.smartrecruiters\.com/([A-Za-z0-9_-]+)", re.I)),
]

# path segments that regexes above can capture but are never board slugs
_NOT_SLUGS = {"embed", "job_app", "v0", "postings", "api", "jobs", "careers"}


def discover_ats(url: str) -> Optional[tuple[str, str]]:
    """(ats, slug) revealed by a URL, or None."""
    if not url:
        return None
    for ats, pattern in _PATTERNS:
        m = pattern.search(url)
        if m:
            slug = m.group(1).lower().strip()
            if slug and slug not in _NOT_SLUGS:
                return ats, slug
    return None


class Discoverer:
    """Registers boards as URLs reveal them; dedupes in memory so a
    collect run does one DB write per genuinely new board."""

    def __init__(self, db: Database):
        self.db = db
        self.known: set[tuple[str, str]] = {
            (c["ats"], c["slug"])
            for c in db.companies(active_only=False)}
        self.discovered: list[tuple[str, str]] = []

    def offer(self, urls: Iterable[str], company_name: str = "") -> int:
        """Inspect URLs; register any new boards. Returns how many."""
        added = 0
        for url in urls:
            hit = discover_ats(url)
            if hit is None or hit in self.known:
                continue
            ats, slug = hit
            if self.db.add_company(ats, slug, company_name):
                self.known.add(hit)
                self.discovered.append(hit)
                added += 1
        return added


def discover_from_stored(db: Database) -> list[tuple[str, str]]:
    """Sweep every stored listing URL + mirrors for board slugs."""
    disc = Discoverer(db)
    for l in db.all_listings():
        disc.offer([l.url, *l.alt_urls], company_name=l.company)
    return disc.discovered
