"""Adzuna API adapter.

Official, free-tier API (aggregates Indeed and others). Requires
credentials — register at https://developer.adzuna.com/ and put them in
`secrets.json` (see secrets.example.json). ADZUNA_APP_ID / ADZUNA_APP_KEY /
ADZUNA_COUNTRY environment variables override the file when set.
"""
from __future__ import annotations

from typing import Iterable

from ..config import get_secret
from ..models import Listing
from .base import (SearchQuery, SourceAdapter, SourceUnavailable,
                   detect_arrangement, strip_html)

SEARCH_URL = "https://api.adzuna.com/v1/api/jobs/{country}/search/{page}"
PAGE_SIZE = 50
MAX_PAGES = 20   # hard stop; pagination must always terminate


class AdzunaAdapter(SourceAdapter):
    name = "adzuna"

    def __init__(self, http=None):
        super().__init__(http)
        self.app_id = get_secret("adzuna", "app_id", "ADZUNA_APP_ID")
        self.app_key = get_secret("adzuna", "app_key", "ADZUNA_APP_KEY")
        self.country = get_secret("adzuna", "country", "ADZUNA_COUNTRY", "us")

    def fetch(self, query: SearchQuery,
              companies: Iterable[dict] = ()) -> list[Listing]:
        if not self.app_id or not self.app_key:
            raise SourceUnavailable(
                "Adzuna credentials not set (adzuna section of "
                "secrets.json; free keys at https://developer.adzuna.com/)")
        out: list[Listing] = []
        seen: set[str] = set()
        where = query.locations[0] if query.locations else ""
        for term in query.terms or [""]:
            page = 1
            fetched_for_term = 0
            while fetched_for_term < query.max_results and page <= MAX_PAGES:
                new_this_page = 0
                params = {
                    "app_id": self.app_id,
                    "app_key": self.app_key,
                    "what": term,
                    "results_per_page": PAGE_SIZE,
                    "content-type": "application/json",
                }
                if query.max_age_days:
                    params["max_days_old"] = query.max_age_days
                if where and where.lower() not in ("us", "usa", "remote"):
                    params["where"] = where
                data = self.http.get_json(
                    SEARCH_URL.format(country=self.country, page=page),
                    params=params,
                )
                results = (data or {}).get("results") or []
                if not results:
                    break
                for job in results:
                    url = job.get("redirect_url", "")
                    if not url or url in seen:
                        continue
                    seen.add(url)
                    location = (job.get("location") or {}).get("display_name", "")
                    title = job.get("title", "")
                    tags = [(job.get("category") or {}).get("label", "")]
                    for key in ("contract_type", "contract_time"):
                        if job.get(key):
                            tags.append(job[key].replace("_", "-"))
                    # Adzuna often *estimates* pay and marks it — surface
                    # that so a precise-looking figure isn't trusted
                    if str(job.get("salary_is_predicted", "0")) == "1" \
                            and job.get("salary_min"):
                        tags.append("salary-estimated")
                    tags = [t for t in tags if t]
                    out.append(Listing(
                        company=(job.get("company") or {}).get("display_name", ""),
                        title=strip_html(title),
                        description=strip_html(job.get("description", "")),
                        url=url,
                        source=self.name,
                        location=location,
                        arrangement=detect_arrangement(location, title),
                        salary_min=int(job["salary_min"]) if job.get("salary_min") else None,
                        salary_max=int(job["salary_max"]) if job.get("salary_max") else None,
                        posted_at=job.get("created"),
                        tags=tags,
                    ))
                    fetched_for_term += 1
                    new_this_page += 1
                    if fetched_for_term >= query.max_results:
                        break
                if new_this_page == 0:
                    break  # page was all repeats — overlapping pages would
                           # otherwise loop forever
                page += 1
        return out
