"""Ashby job-board adapter.

Public JSON endpoint per company, no auth:
    https://api.ashbyhq.com/posting-api/job-board/{slug}?includeCompensation=true
`isRemote` is explicit; compensation arrives as a summary string when
published.
"""
from __future__ import annotations

from typing import Iterable

from ..models import Listing
from .base import (SearchQuery, SourceAdapter, detect_arrangement, strip_html,
                   title_matches)

BOARD_URL = "https://api.ashbyhq.com/posting-api/job-board/{slug}"


class AshbyAdapter(SourceAdapter):
    name = "ashby"

    def fetch(self, query: SearchQuery,
              companies: Iterable[dict] = ()) -> list[Listing]:
        out: list[Listing] = []
        for co in companies:
            data = self.http.get_json(
                BOARD_URL.format(slug=co["slug"]),
                params={"includeCompensation": "true"},
            )
            if not data or "jobs" not in data:
                continue
            from ..normalize import canonical_url_key
            self.board_urls[co["slug"]] = {
                canonical_url_key(j.get("jobUrl", "") or j.get("applyUrl", ""))
                for j in data["jobs"] if j.get("isListed") is not False}
            company_name = co.get("name") or co["slug"]
            for job in data["jobs"]:
                if job.get("isListed") is False:
                    continue
                title = job.get("title", "")
                if not title_matches(title, query.terms):
                    continue
                location = job.get("location", "") or ""
                if job.get("isRemote"):
                    arrangement = "remote"
                else:
                    arrangement = detect_arrangement(location, title)
                description = job.get("descriptionPlain") or strip_html(
                    job.get("descriptionHtml", ""))
                tags = [job.get(k, "") for k in
                        ("department", "team", "employmentType")]
                if job.get("isRemote"):
                    tags.append("Remote")
                tags = [t for t in tags if t]
                out.append(Listing(
                    company=company_name,
                    title=title,
                    description=description,
                    url=job.get("jobUrl", "") or job.get("applyUrl", ""),
                    source=self.name,
                    location=location,
                    arrangement=arrangement,
                    salary_raw=job.get("compensationTierSummary", "") or "",
                    posted_at=job.get("publishedAt"),
                    tags=tags,
                ))
        return out
