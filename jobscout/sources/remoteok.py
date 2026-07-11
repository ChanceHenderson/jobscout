"""RemoteOK adapter.

Official public API, one request for the whole board:
    https://remoteok.com/api
First array element is a legal notice, not a job. Everything here is
remote by definition. Salaries arrive as annual integers (0 = absent).
"""
from __future__ import annotations

from typing import Iterable

from ..models import Listing
from .base import SearchQuery, SourceAdapter, strip_html, title_matches

API_URL = "https://remoteok.com/api"


class RemoteOKAdapter(SourceAdapter):
    name = "remoteok"

    def fetch(self, query: SearchQuery,
              companies: Iterable[dict] = ()) -> list[Listing]:
        data = self.http.get_json(API_URL)
        if not isinstance(data, list):
            return []
        out: list[Listing] = []
        for job in data:
            if not isinstance(job, dict) or "legal" in job:
                continue
            title = job.get("position", "") or ""
            if not title or not title_matches(title, query.terms):
                continue
            salary_min = job.get("salary_min") or None
            salary_max = job.get("salary_max") or None
            out.append(Listing(
                company=job.get("company", "") or "",
                title=title,
                description=strip_html(job.get("description", "")),
                url=job.get("url", ""),
                source=self.name,
                location=job.get("location", "") or "Remote",
                arrangement="remote",
                salary_min=int(salary_min) if salary_min else None,
                salary_max=int(salary_max) if salary_max else None,
                posted_at=job.get("date"),
                tags=[t for t in (job.get("tags") or []) if t][:10],
            ))
        return out
