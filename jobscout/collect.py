"""Collection orchestrator: run source adapters, normalize and store what
they return with cross-source dedup.

Each source runs independently and records a row in `runs`; an adapter
blowing up (missing credentials, network down, site blocking) is captured
as that run's error and the next source still executes. Sources run in
canonical-priority order (ATS first), so most duplicates merge into the
direct posting rather than needing promotion later.
"""
from __future__ import annotations

import traceback
from dataclasses import dataclass, field

from .db import Database
from .dedup import DedupIndex, ingest, source_priority
from .models import Profile
from .normalize import (canonical_url_key, hard_filter_reason,
                        normalize_listing)
from .sources import ADAPTERS, ATS_SOURCES
from .sources.base import PoliteSession, SearchQuery


@dataclass
class SourceResult:
    source: str
    fetched: int = 0
    inserted: int = 0
    refreshed: int = 0
    merged: int = 0
    filtered: int = 0     # hard-filtered (wrong arrangement, contract, stale)
    seen: int = 0         # skipped via the seen-URL cache
    error: str = ""


@dataclass
class CollectReport:
    results: list[SourceResult] = field(default_factory=list)

    def summary(self) -> str:
        lines = []
        for r in self.results:
            if r.error:
                lines.append(f"  {r.source:16s} ERROR: {r.error}")
            else:
                lines.append(f"  {r.source:16s} fetched {r.fetched:4d}  "
                             f"new {r.inserted:4d}  merged {r.merged:4d}  "
                             f"refreshed {r.refreshed:4d}  "
                             f"filtered {r.filtered:4d}  "
                             f"seen {r.seen:4d}")
        total_new = sum(r.inserted for r in self.results)
        total_merged = sum(r.merged for r in self.results)
        total_filtered = sum(r.filtered for r in self.results)
        total_seen = sum(r.seen for r in self.results)
        lines.append(f"Total: {total_new} new listings, "
                     f"{total_merged} duplicates merged, "
                     f"{total_filtered} hard-filtered, "
                     f"{total_seen} previously seen")
        return "\n".join(lines)


def run_collect(db: Database, profile: Profile,
                sources: list[str] | None = None,
                max_results: int = 100,
                refresh: bool = False) -> CollectReport:
    query = SearchQuery.from_profile(profile, max_results=max_results)
    http = PoliteSession()  # shared so pacing applies across adapters
    report = CollectReport()
    index = DedupIndex(db.all_listings())

    # ATS sources first so the canonical posting is usually already stored
    # when its aggregator mirrors arrive
    ordered = sorted(sources or list(ADAPTERS),
                     key=lambda n: source_priority(n))
    for name in ordered:
        if name not in ADAPTERS:
            report.results.append(SourceResult(name, error="unknown source"))
            continue
        result = SourceResult(name)
        report.results.append(result)

        companies = db.companies(ats=name) if name in ATS_SOURCES else ()
        if name in ATS_SOURCES and not companies:
            result.error = ("no companies registered — "
                            f"jobscout companies add {name} <slug>")
            continue

        run_id = db.start_run(name)
        try:
            listings = ADAPTERS[name](http).fetch(query, companies)
            result.fetched = len(listings)
            for listing in listings:
                if not listing.url:
                    continue
                # the seen cache makes repeat collects cheap: one PK lookup
                # on the canonical key (session tokens stripped) and
                # everything already processed (stored, merged, or filtered)
                # is skipped. --refresh bypasses to update data.
                url_key = canonical_url_key(listing.url)
                if not refresh and db.is_seen(url_key):
                    result.seen += 1
                    continue
                normalize_listing(listing)
                if hard_filter_reason(listing, profile):
                    db.mark_seen(url_key)
                    result.filtered += 1
                    continue
                outcome = ingest(db, index, listing)
                db.mark_seen(url_key)
                if outcome == "new":
                    result.inserted += 1
                elif outcome == "merged":
                    result.merged += 1
                else:
                    result.refreshed += 1
        except Exception as e:  # noqa: BLE001 — one source must not kill the run
            result.error = f"{type(e).__name__}: {e}"
            traceback.print_exc()
        db.finish_run(run_id, result.fetched, result.inserted,
                      result.merged, result.error)
    return report
