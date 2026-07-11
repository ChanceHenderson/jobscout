"""Remotive adapter.

Official public API with server-side search:
    https://remotive.com/api/remote-jobs?search=…
Remotive asks integrators to keep call volume low (a few per day) —
one request per search term per collect run is well within that.
"""
from __future__ import annotations

from typing import Iterable

from ..models import Listing
from .base import SearchQuery, SourceAdapter, strip_html

API_URL = "https://remotive.com/api/remote-jobs"


class RemotiveAdapter(SourceAdapter):
    name = "remotive"

    def fetch(self, query: SearchQuery,
              companies: Iterable[dict] = ()) -> list[Listing]:
        out: list[Listing] = []
        seen: set[str] = set()
        for term in query.terms or [""]:
            data = self.http.get_json(API_URL, params={
                "search": term, "limit": min(query.max_results, 100)})
            for job in (data or {}).get("jobs") or []:
                url = job.get("url", "")
                title = job.get("title", "")
                if not url or url in seen:
                    continue
                # server-side search already filtered (like Adzuna/JobSpy);
                # a client title filter here would drop relevant roles whose
                # titles don't literally contain the term — scoring ranks
                seen.add(url)
                tags = [t for t in (job.get("tags") or []) if t][:8]
                if job.get("job_type"):
                    tags.append(str(job["job_type"]).replace("_", "-"))
                if job.get("category"):
                    tags.append(str(job["category"]))
                out.append(Listing(
                    company=job.get("company_name", "") or "",
                    title=title,
                    description=strip_html(job.get("description", "")),
                    url=url,
                    source=self.name,
                    location=job.get("candidate_required_location", "")
                    or "Remote",
                    arrangement="remote",
                    salary_raw=job.get("salary", "") or "",
                    posted_at=job.get("publication_date"),
                    tags=tags,
                ))
        return out
