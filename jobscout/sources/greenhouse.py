"""Greenhouse job-board adapter.

Public JSON endpoint per company, no auth:
    https://boards-api.greenhouse.io/v1/boards/{slug}/jobs?content=true
Returns every open job on the board; we filter titles against the query
terms client-side.

With a large discovered registry (thousands of boards) a serial crawl at
one request per board is slow, and it's all I/O — so board JSON is
fetched by the bounded thread pool in SourceAdapter._parallel. All boards
hit the same host (boards-api.greenhouse.io), so concurrency is kept
modest (workers, default 8, override via secrets.json greenhouse.workers)
and 429/5xx are honored with backoff. Only the HTTP fetch is parallel;
every board is still parsed and every matching job still collected on the
main thread, so the result set is identical to the serial crawl — only
the order differs.
"""
from __future__ import annotations

from typing import Iterable, Optional

from ..models import Listing
from .base import (SearchQuery, SourceAdapter, board_workers,
                   detect_arrangement, strip_html, title_matches)

BOARD_URL = "https://boards-api.greenhouse.io/v1/boards/{slug}/jobs"


class GreenhouseAdapter(SourceAdapter):
    name = "greenhouse"

    def __init__(self, http=None):
        super().__init__(http)
        self.workers = board_workers(self.name)

    def _board_json(self, session, slug: str
                    ) -> tuple[Optional[dict], Optional[int]]:
        """Fetch one board's JSON (worker thread; no shared state)."""
        return self._session_json(session, BOARD_URL.format(slug=slug),
                                  params={"content": "true"})

    def fetch(self, query: SearchQuery,
              companies: Iterable[dict] = ()) -> list[Listing]:
        from ..normalize import canonical_url_key
        companies = list(companies)
        total = len(companies)
        out: list[Listing] = []
        done = 0
        for co, res in self._parallel(
                companies,
                lambda session, c: self._board_json(session, c["slug"]),
                self.workers):
            slug = co["slug"]
            done += 1
            data, status = res if res is not None else (None, None)
            if not data or "jobs" not in data:
                # 404 → gone (Common Crawl slugs are historical),
                # flag for immediate disable; other failures may be
                # transient and keep the 3-strike grace
                if status == 404:
                    self.dead_boards.add(slug)
                    note = "gone (404)"
                else:
                    note = "unreachable"
                print(f"  #{done}/{total} greenhouse:{slug} — {note}",
                      flush=True)
                continue
            self.board_urls[slug] = {
                canonical_url_key(j.get("absolute_url", ""))
                for j in data["jobs"]}
            matched = self._collect_board(co, data, query, out)
            print(f"  #{done}/{total} greenhouse:{slug} — "
                  f"{len(data['jobs'])} jobs, {matched} match",
                  flush=True)
        return out

    def _collect_board(self, co: dict, data: dict, query: SearchQuery,
                       out: list[Listing]) -> int:
        """Append matching jobs from one board to `out`; return how many.
        Runs on the main thread, so `out` is mutated safely."""
        company_name = co.get("name") or co["slug"]
        matched = 0
        for job in data["jobs"]:
            title = job.get("title", "")
            if not title_matches(title, query.terms):
                continue
            location = (job.get("location") or {}).get("name", "")
            description = strip_html(job.get("content", ""))
            tags = [d.get("name", "") for d in job.get("departments") or []]
            tags += [o.get("name", "") for o in job.get("offices") or []]
            for meta in job.get("metadata") or []:
                val = meta.get("value")
                if isinstance(val, str) and 0 < len(val) <= 40:
                    tags.append(val)
            tags = [t for t in tags if t]
            out.append(Listing(
                company=company_name,
                title=title,
                description=description,
                url=job.get("absolute_url", ""),
                source=self.name,
                location=location,
                arrangement=detect_arrangement(location, title),
                posted_at=job.get("updated_at"),
                tags=tags,
            ))
            matched += 1
        return matched
