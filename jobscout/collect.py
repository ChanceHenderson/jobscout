"""Collection orchestrator: run source adapters, normalize and store what
they return with cross-source dedup.

Each source runs independently and records a row in `runs`; an adapter
blowing up (missing credentials, network down, site blocking) is captured
as that run's error and the next source still executes.

Sources FETCH concurrently — they hit disjoint hosts, and the shared
PoliteSession still paces per host — so wall time is the slowest source,
not the sum. Everything stateful (normalize, dedup ingest, DB writes,
board bookkeeping) stays on this thread, processed in canonical-priority
order (ATS first) exactly as the old serial loop did, so most duplicates
still merge into the direct posting rather than needing promotion later.
"""
from __future__ import annotations

import traceback
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

from .db import Database
from .dedup import DedupIndex, ingest, source_priority
from .discovery import Discoverer
from .models import Profile
from .normalize import (canonical_url_key, hard_filter_reason,
                        normalize_company, normalize_listing)
from .sources import ADAPTERS, ATS_SOURCES
from .sources.base import PoliteSession, SearchQuery, SourceUnavailable


@dataclass
class SourceResult:
    source: str
    fetched: int = 0
    inserted: int = 0
    refreshed: int = 0
    merged: int = 0
    promoted: int = 0     # higher-priority source overwrote a stored dup
    filtered: int = 0     # hard-filtered (wrong arrangement, contract, stale)
    seen: int = 0         # skipped via the seen-URL cache
    discovered: int = 0   # ATS boards revealed by this source's URLs
    closed: int = 0       # stored postings gone from the company board
    dead_disabled: int = 0  # boards 404'd and disabled this run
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
        total_promoted = sum(r.promoted for r in self.results)
        lines.append(f"Total: {total_new} new listings, "
                     f"{total_merged} duplicates merged, "
                     f"{total_promoted} promoted (overwrote lower-value dup), "
                     f"{total_filtered} hard-filtered, "
                     f"{total_seen} previously seen")
        total_disc = sum(r.discovered for r in self.results)
        total_closed = sum(r.closed for r in self.results)
        total_dead = sum(r.dead_disabled for r in self.results)
        if total_disc:
            lines.append(f"Discovered {total_disc} new ATS boards "
                         "(crawled from the next collect on)")
        if total_closed:
            lines.append(f"{total_closed} stored postings no longer on "
                         "their company board -> hidden as closed")
        if total_dead:
            lines.append(f"{total_dead} dead boards (404) disabled — "
                         "they won't be crawled again")
        return "\n".join(lines)


# max ATS boards to crawl per source per collect; 0 = no cap (crawl the
# whole registry). Boards are still ordered never-crawled/high-yield
# first, so a cap (if set) works through them incrementally. 404s
# auto-disable as they're hit, so later runs get faster.
CRAWL_CAP_PER_SOURCE = 0

# sources fetching at once. Each source targets its own hosts, so this
# doesn't concentrate load anywhere; it just bounds total threads.
MAX_PARALLEL_SOURCES = 8


def run_collect(db: Database, profile: Profile,
                sources: list[str] | None = None,
                max_results: int = 100,
                refresh: bool = False,
                crawl_cap: int = CRAWL_CAP_PER_SOURCE) -> CollectReport:
    query = SearchQuery.from_profile(profile, max_results=max_results)
    http = PoliteSession()  # shared so pacing applies across adapters
    report = CollectReport()
    index = DedupIndex(db.all_listings())
    discoverer = Discoverer(db)

    # default set excludes opt-in sources (slow local-LLM parsing); they
    # run only when named explicitly via `sources`. ATS sources first so
    # the canonical posting is usually already stored when its aggregator
    # mirrors arrive.
    default_sources = [n for n, a in ADAPTERS.items() if not a.opt_in]
    ordered = sorted(sources or default_sources,
                     key=lambda n: source_priority(n))

    # validate and instantiate everything on this thread first
    tasks = []  # (name, result, adapter, companies)
    for name in ordered:
        if name not in ADAPTERS:
            report.results.append(SourceResult(name, error="unknown source"))
            continue
        result = SourceResult(name)
        report.results.append(result)

        companies = (db.companies_for_crawl(name, crawl_cap)
                     if name in ATS_SOURCES else ())
        if name in ATS_SOURCES and not companies:
            result.error = ("no companies registered — "
                            f"jobscout companies add {name} <slug>")
            continue
        tasks.append((name, result, ADAPTERS[name](http), companies))
    if not tasks:
        return report

    # launch every fetch, then consume the futures in priority order so
    # ingest happens exactly as it did serially (ATS postings first)
    with ThreadPoolExecutor(
            max_workers=min(len(tasks), MAX_PARALLEL_SOURCES)) as ex:
        run_ids = {}
        futures = {}
        for name, result, adapter, companies in tasks:
            run_ids[name] = db.start_run(name)
            futures[name] = ex.submit(adapter.fetch, query, companies)
        for name, result, adapter, companies in tasks:
            _ingest_source(db, profile, index, discoverer, refresh,
                           name, result, adapter, companies, futures[name])
            db.finish_run(run_ids[name], result.fetched, result.inserted,
                          result.merged, result.error,
                          filtered=result.filtered, seen=result.seen)
    return report


def _ingest_source(db: Database, profile: Profile, index: DedupIndex,
                   discoverer: Discoverer, refresh: bool,
                   name: str, result: SourceResult, adapter,
                   companies, future) -> None:
    """Wait for one source's fetch and process its listings on the calling
    (main) thread: discovery, seen-cache, normalize, hard filter, dedup
    ingest, closed sweep, and board bookkeeping."""
    try:
        listings = future.result()
        result.fetched = len(listings)
        # matching-listings-per-company, for crawl-yield scheduling
        per_company: dict[str, int] = {}
        for lst in listings:
            key = normalize_company(lst.company)
            per_company[key] = per_company.get(key, 0) + 1
        for listing in listings:
            if not listing.url:
                continue
            # every URL is a chance to learn a new ATS board — even
            # ones we end up filtering or already have
            result.discovered += discoverer.offer(
                [listing.url, *listing.alt_urls], listing.company)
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
            elif outcome == "promoted":
                result.promoted += 1
            else:
                result.refreshed += 1
        if name in ATS_SOURCES:
            result.closed = _sweep_closed(db, adapter, name, companies)
            dead = getattr(adapter, "dead_boards", set())
            for co in companies:
                slug = co["slug"]
                # a definitive 404 means the board is gone — disable it
                # now instead of wasting two more crawl cycles (Common
                # Crawl slugs are historical, so many are dead)
                if slug in dead:
                    db.set_company_active(name, slug, False)
                    result.dead_disabled += 1
                    continue
                fetched_ok = slug in adapter.board_urls
                # transient failures keep the 3-strike grace
                disabled = db.record_board_result(name, slug, fetched_ok)
                if disabled:
                    print(f"  note: {name}:{slug} failed 3 collects in a "
                          "row - disabled (jobscout companies enable to "
                          "revive)")
                elif fetched_ok:
                    # record how many matching listings it produced so
                    # scheduling can prioritize fruitful boards
                    yielded = per_company.get(
                        normalize_company(co.get("name") or slug), 0)
                    db.record_crawl_yield(name, slug, yielded)
    except SourceUnavailable as e:
        # not a crash — missing creds or an optional dependency; skip
        # cleanly with a one-line note, no traceback
        result.error = f"skipped: {e}"
        print(f"  {name}: skipped ({e})", flush=True)
    except Exception as e:  # noqa: BLE001 — one source must not kill the run
        result.error = f"{type(e).__name__}: {e}"
        traceback.print_exc()


def _sweep_closed(db: Database, adapter, source: str,
                  companies: list[dict]) -> int:
    """A stored inbox posting whose company board was just fetched in full
    and no longer lists it has been filled or pulled — hide it. Boards
    whose fetch failed prove nothing and are skipped, and listings the
    user already acted on are left alone."""
    stored = [l for l in db.all_listings()
              if l.source == source and l.status in ("new", "presented")]
    if not stored:
        return 0
    by_company: dict[str, set[str]] = {}
    for co in companies:
        keys = adapter.board_urls.get(co["slug"])
        if keys is not None:
            by_company[normalize_company(co.get("name") or co["slug"])] = keys
    closed = 0
    for l in stored:
        board = by_company.get(normalize_company(l.company))
        if board is None:
            continue
        if canonical_url_key(l.url) not in board:
            db.mark_filtered(l.listing_id, "closed: no longer on the "
                                           "company board")
            closed += 1
    return closed
