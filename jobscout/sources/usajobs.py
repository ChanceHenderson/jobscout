"""USAJobs adapter — the U.S. federal government's official jobs API.

Free, generous, and authoritative for federal roles. Requires a free
key (register at https://developer.usajobs.gov/apirequest/) plus the
email it was issued to; put both in secrets.json:
    "usajobs": {"email": "you@example.com", "api_key": "..."}
or set USAJOBS_EMAIL / USAJOBS_API_KEY. Without them the adapter
reports a run error and the other sources proceed.

Auth is by header (User-Agent = your email, Authorization-Key = key);
this is a sanctioned public API, not scraping.
"""
from __future__ import annotations

from typing import Iterable

from ..config import get_secret
from ..models import Listing
from .base import (SearchQuery, SourceAdapter, SourceUnavailable, strip_html)

SEARCH_URL = "https://data.usajobs.gov/api/search"
PAGE_SIZE = 50


class USAJobsAdapter(SourceAdapter):
    name = "usajobs"

    def __init__(self, http=None):
        super().__init__(http)
        self.email = get_secret("usajobs", "email", "USAJOBS_EMAIL")
        self.api_key = get_secret("usajobs", "api_key", "USAJOBS_API_KEY")

    def _headers(self) -> dict:
        return {"Host": "data.usajobs.gov", "User-Agent": self.email,
                "Authorization-Key": self.api_key}

    def fetch(self, query: SearchQuery,
              companies: Iterable[dict] = ()) -> list[Listing]:
        if not self.email or not self.api_key:
            raise SourceUnavailable(
                "USAJobs credentials not set (usajobs section of "
                "secrets.json; free key at "
                "https://developer.usajobs.gov/apirequest/)")
        out: list[Listing] = []
        seen: set[str] = set()
        for term in query.terms or [""]:
            params = {"Keyword": term, "ResultsPerPage": PAGE_SIZE}
            if query.remote_ok:
                params["RemoteIndicator"] = "True"
            data = self.http.get_json(SEARCH_URL, params=params,
                                      headers=self._headers())
            items = (((data or {}).get("SearchResult") or {})
                     .get("SearchResultItems") or [])
            for item in items:
                job = item.get("MatchedObjectDescriptor") or {}
                url = job.get("PositionURI", "") or ""
                if not url or url in seen:
                    continue
                seen.add(url)
                out.append(self._to_listing(job, url))
        return out

    def _to_listing(self, job: dict, url: str) -> Listing:
        locs = job.get("PositionLocationDisplay", "") or ""
        remote = "remote" in locs.lower() or bool(job.get("RemoteIndicator"))
        # pay range
        pay = (job.get("PositionRemuneration") or [{}])[0]
        salary_min = salary_max = None
        try:
            if pay.get("MinimumRange"):
                salary_min = int(float(pay["MinimumRange"]))
            if pay.get("MaximumRange"):
                salary_max = int(float(pay["MaximumRange"]))
        except (TypeError, ValueError):
            pass
        # description: assemble from the user-area details when present
        ua = ((job.get("UserArea") or {}).get("Details") or {})
        desc_parts = [job.get("QualificationSummary", "") or "",
                      strip_html(ua.get("JobSummary", "") or ""),
                      strip_html(" ".join(ua.get("MajorDuties", []) or []))]
        description = "\n\n".join(p for p in desc_parts if p)
        tags = []
        for sched in job.get("PositionSchedule") or []:
            if sched.get("Name"):
                tags.append(sched["Name"])
        org = job.get("OrganizationName", "") or \
            job.get("DepartmentName", "") or "U.S. Government"
        return Listing(
            company=org,
            title=job.get("PositionTitle", "") or "",
            description=description,
            url=url,
            source=self.name,
            location=locs,
            arrangement="remote" if remote else "onsite",
            salary_min=salary_min,
            salary_max=salary_max,
            salary_raw=(f"{pay.get('MinimumRange')}-{pay.get('MaximumRange')} "
                        f"{pay.get('RateIntervalCode', '')}").strip()
            if salary_min or salary_max else "",
            posted_at=job.get("PublicationStartDate"),
            tags=tags,
        )
