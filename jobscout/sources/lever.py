"""Lever postings adapter.

Public JSON endpoint per company, no auth:
    https://api.lever.co/v0/postings/{slug}?mode=json
Returns all published postings; titles filtered client-side. Some postings
carry a salaryRange block.

Boards are fetched by the bounded thread pool in SourceAdapter._parallel
(workers override via secrets.json lever.workers) and parsed on the main
thread; 404s flag dead_boards for immediate disable.
"""
from __future__ import annotations

from datetime import datetime, timezone
from typing import Iterable, Optional

from ..models import Listing
from .base import (SearchQuery, SourceAdapter, board_workers,
                   detect_arrangement, title_matches)

POSTINGS_URL = "https://api.lever.co/v0/postings/{slug}"


class LeverAdapter(SourceAdapter):
    name = "lever"

    def __init__(self, http=None):
        super().__init__(http)
        self.workers = board_workers(self.name)

    def _board_json(self, session, slug: str
                    ) -> tuple[Optional[list], Optional[int]]:
        return self._session_json(session, POSTINGS_URL.format(slug=slug),
                                  params={"mode": "json"})

    def fetch(self, query: SearchQuery,
              companies: Iterable[dict] = ()) -> list[Listing]:
        from ..normalize import canonical_url_key
        out: list[Listing] = []
        for co, res in self._parallel(
                list(companies),
                lambda session, c: self._board_json(session, c["slug"]),
                self.workers):
            data, status = res if res is not None else (None, None)
            if not isinstance(data, list):
                if status == 404:
                    self.dead_boards.add(co["slug"])
                continue
            self.board_urls[co["slug"]] = {
                canonical_url_key(j.get("hostedUrl", "")) for j in data}
            company_name = co.get("name") or co["slug"]
            for job in data:
                title = job.get("text", "")
                if not title_matches(title, query.terms):
                    continue
                cats = job.get("categories") or {}
                location = cats.get("location", "") or ""
                tags = [cats.get(k, "") for k in
                        ("commitment", "team", "department")]
                if job.get("workplaceType"):
                    tags.append(job["workplaceType"])
                tags = [t for t in tags if t]
                workplace = (job.get("workplaceType") or "").lower()
                arrangement = workplace if workplace in (
                    "remote", "hybrid", "onsite") else detect_arrangement(location, title)

                salary_min = salary_max = None
                salary_raw = ""
                currency = "USD"
                srange = job.get("salaryRange") or {}
                if srange.get("min") or srange.get("max"):
                    salary_min = srange.get("min")
                    salary_max = srange.get("max")
                    currency = srange.get("currency") or "USD"
                    interval = srange.get("interval", "")
                    salary_raw = f"{salary_min}-{salary_max} {currency} {interval}".strip()
                    if "hour" in interval.lower():
                        # annualize hourly figures; raw text keeps the original
                        salary_min = int(salary_min * 2080) if salary_min else None
                        salary_max = int(salary_max * 2080) if salary_max else None

                posted_at = None
                if job.get("createdAt"):
                    posted_at = datetime.fromtimestamp(
                        job["createdAt"] / 1000, tz=timezone.utc).isoformat()

                out.append(Listing(
                    company=company_name,
                    title=title,
                    description=job.get("descriptionPlain", "") or "",
                    url=job.get("hostedUrl", ""),
                    source=self.name,
                    location=location,
                    arrangement=arrangement,
                    salary_min=salary_min,
                    salary_max=salary_max,
                    salary_currency=currency,
                    salary_raw=salary_raw,
                    posted_at=posted_at,
                    tags=tags,
                ))
        return out
