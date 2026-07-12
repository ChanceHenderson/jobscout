"""Greenhouse job-board adapter.

Public JSON endpoint per company, no auth:
    https://boards-api.greenhouse.io/v1/boards/{slug}/jobs?content=true
Returns every open job on the board; we filter titles against the query
terms client-side.
"""
from __future__ import annotations

from typing import Iterable

from ..models import Listing
from .base import (SearchQuery, SourceAdapter, detect_arrangement, strip_html,
                   title_matches)

BOARD_URL = "https://boards-api.greenhouse.io/v1/boards/{slug}/jobs"


class GreenhouseAdapter(SourceAdapter):
    name = "greenhouse"

    def fetch(self, query: SearchQuery,
              companies: Iterable[dict] = ()) -> list[Listing]:
        from ..normalize import canonical_url_key
        out: list[Listing] = []
        companies = list(companies)
        total = len(companies)
        for i, co in enumerate(companies, 1):
            slug = co["slug"]
            before = len(out)
            data = self.http.get_json(
                BOARD_URL.format(slug=slug), params={"content": "true"}
            )
            if not data or "jobs" not in data:
                # progress line even for dead/unreachable boards so the
                # user can watch a large crawl advance
                print(f"  #{i}/{total} greenhouse:{slug} — unreachable",
                      flush=True)
                continue
            self.board_urls[slug] = {
                canonical_url_key(j.get("absolute_url", ""))
                for j in data["jobs"]}
            company_name = co.get("name") or slug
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
            print(f"  #{i}/{total} greenhouse:{slug} — "
                  f"{len(data['jobs'])} jobs, {len(out) - before} match",
                  flush=True)
        return out
