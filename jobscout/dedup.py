"""Cross-source duplicate detection.

The same job routinely appears on an ATS board, Adzuna, Indeed, and
LinkedIn. Exact-URL repeats are handled by the DB upsert; this module
catches the fuzzy case: same normalized company + near-identical title +
similar description (or compatible location when a description is thin).

Canonical preference: the ATS/direct posting wins over aggregator mirrors
— cleaner data, and recruiters respond better to direct applications. When
a better source arrives for a job we already hold, the row is promoted in
place: URL/source swap, old URL folds into alt_urls.
"""
from __future__ import annotations

import re

from rapidfuzz import fuzz

from .db import Database
from .models import Listing
from .normalize import normalize_company

TITLE_THRESHOLD = 88        # token_sort_ratio
DESC_THRESHOLD = 70         # ratio over the first 2000 chars
MIN_DESC_LEN = 200          # below this, fall back to location check

# lower = more canonical
SOURCE_PRIORITY = {
    "greenhouse": 0, "lever": 0, "ashby": 0, "smartrecruiters": 0,
    # direct/authoritative posts: USAJobs (official gov), remote boards
    # and HN (direct employer posts) — cleaner than scraped mirrors but
    # less canonical than the ATS itself
    "usajobs": 0,
    "remoteok": 1, "weworkremotely": 1, "remotive": 1, "hackernews": 1,
    "adzuna": 2,
}


def source_priority(source: str) -> int:
    if source.startswith("jobspy"):
        return 3
    return SOURCE_PRIORITY.get(source, 2)


_TOKEN_RE = re.compile(r"[a-z]{3,}")
_GENERIC_LOC_TOKENS = {"united", "states", "usa", "remote", "office",
                       "hybrid", "onsite", "area", "greater", "metro"}


def _locations_compatible(a: Listing, b: Listing) -> bool:
    if not a.location or not b.location:
        return True
    if a.arrangement == "remote" and b.arrangement == "remote":
        return True
    ta = set(_TOKEN_RE.findall(a.location.lower())) - _GENERIC_LOC_TOKENS
    tb = set(_TOKEN_RE.findall(b.location.lower())) - _GENERIC_LOC_TOKENS
    if not ta or not tb:
        return True
    return bool(ta & tb)


def is_duplicate(a: Listing, b: Listing) -> bool:
    """a and b are assumed to share a normalized company already.

    Location compatibility is a hard requirement: companies reuse the same
    title and description template across cities (verified live — Stripe's
    Seattle and Bengaluru staff-engineer posts are near-identical text),
    so text similarity alone must never merge. A missed merge costs seeing
    a job twice; a false merge silently hides a real job."""
    if not _locations_compatible(a, b):
        return False
    if fuzz.token_sort_ratio(a.title.lower(), b.title.lower()) < TITLE_THRESHOLD:
        return False
    da, db = a.description[:2000].lower(), b.description[:2000].lower()
    if len(da) >= MIN_DESC_LEN and len(db) >= MIN_DESC_LEN:
        if fuzz.ratio(da, db) >= DESC_THRESHOLD:
            return True
        # aggregators truncate descriptions; a strong prefix match still counts
        return fuzz.partial_ratio(da, db) >= 85
    return True


class DedupIndex:
    """In-memory view of stored listings keyed by normalized company.
    A single user's DB is thousands of rows at most — this is plenty."""

    def __init__(self, listings: list[Listing]):
        self._by_company: dict[str, list[Listing]] = {}
        for l in listings:
            self.add(l)

    def add(self, listing: Listing) -> None:
        self._by_company.setdefault(
            normalize_company(listing.company), []).append(listing)

    def find_duplicate(self, listing: Listing) -> Listing | None:
        for candidate in self._by_company.get(
                normalize_company(listing.company), []):
            if is_duplicate(listing, candidate):
                return candidate
        return None


def ingest(db: Database, index: DedupIndex, listing: Listing) -> str:
    """Store one normalized listing with dedup. Returns what happened:
    'new' | 'refreshed' (exact URL already stored) | 'merged' (fuzzy dup)."""
    if db.get_by_url(listing.url):
        db.upsert_listing(listing)
        return "refreshed"

    canonical = index.find_duplicate(listing)
    if canonical is None:
        listing_id, _ = db.upsert_listing(listing)
        listing.listing_id = listing_id
        index.add(listing)
        return "new"

    if source_priority(listing.source) < source_priority(canonical.source):
        # better source (e.g. Greenhouse over Adzuna) — promote AND
        # overwrite the stored row with its richer data, then it rescores
        db.promote_over(canonical.listing_id, listing)
        # keep the in-memory copy consistent for later candidates this run
        canonical.url, canonical.source = listing.url, listing.source
        canonical.description = listing.description or canonical.description
        canonical.company = listing.company
        canonical.score = None
        if listing.salary_min is not None or listing.salary_max is not None:
            canonical.salary_min = listing.salary_min
            canonical.salary_max = listing.salary_max
        return "promoted"
    db.merge_duplicate(canonical.listing_id, listing)
    if canonical.salary_min is None and listing.salary_min is not None:
        canonical.salary_min = listing.salary_min
        canonical.salary_max = listing.salary_max
    return "merged"
