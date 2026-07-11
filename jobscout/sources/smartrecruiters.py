"""SmartRecruiters adapter.

Public endpoints per company, no auth:
    list:   https://api.smartrecruiters.com/v1/companies/{slug}/postings
    detail: https://api.smartrecruiters.com/v1/companies/{slug}/postings/{id}
The list call has no description, so we fetch details — but only for
postings whose title already matches the query, keeping request volume low.
"""
from __future__ import annotations

from typing import Iterable

from ..models import Listing
from .base import (SearchQuery, SourceAdapter, detect_arrangement, strip_html,
                   title_matches)

LIST_URL = "https://api.smartrecruiters.com/v1/companies/{slug}/postings"
DETAIL_URL = "https://api.smartrecruiters.com/v1/companies/{slug}/postings/{pid}"
PAGE_SIZE = 100


class SmartRecruitersAdapter(SourceAdapter):
    name = "smartrecruiters"

    def _description(self, slug: str, pid: str) -> str:
        detail = self.http.get_json(DETAIL_URL.format(slug=slug, pid=pid))
        if not detail:
            return ""
        sections = (detail.get("jobAd") or {}).get("sections") or {}
        parts = [strip_html((sections.get(key) or {}).get("text", ""))
                 for key in ("companyDescription", "jobDescription",
                             "qualifications", "additionalInformation")]
        return "\n\n".join(p for p in parts if p)

    def fetch(self, query: SearchQuery,
              companies: Iterable[dict] = ()) -> list[Listing]:
        out: list[Listing] = []
        from ..normalize import canonical_url_key
        for co in companies:
            slug = co["slug"]
            company_name = co.get("name") or slug
            offset = 0
            board_keys: set[str] | None = None
            while True:
                data = self.http.get_json(
                    LIST_URL.format(slug=slug),
                    params={"limit": PAGE_SIZE, "offset": offset},
                )
                if not data or not data.get("content"):
                    break
                if board_keys is None:
                    board_keys = set()
                    self.board_urls[slug] = board_keys
                board_keys.update(
                    canonical_url_key(
                        f"https://jobs.smartrecruiters.com/{slug}/"
                        f"{post.get('id', '')}")
                    for post in data["content"])
                for post in data["content"]:
                    title = post.get("name", "")
                    if not title_matches(title, query.terms):
                        continue
                    loc = post.get("location") or {}
                    location = ", ".join(
                        p for p in (loc.get("city"), loc.get("region"),
                                    loc.get("country")) if p)
                    arrangement = ("remote" if loc.get("remote")
                                   else detect_arrangement(location, title))
                    pid = str(post.get("id", ""))
                    url = f"https://jobs.smartrecruiters.com/{slug}/{pid}"
                    tags = [(post.get(k) or {}).get("label", "") for k in
                            ("typeOfEmployment", "experienceLevel",
                             "department", "industry")]
                    if loc.get("remote"):
                        tags.append("Remote")
                    tags = [t for t in tags if t]
                    out.append(Listing(
                        company=company_name,
                        title=title,
                        description=self._description(slug, pid),
                        url=url,
                        source=self.name,
                        location=location,
                        arrangement=arrangement,
                        posted_at=post.get("releasedDate"),
                        tags=tags,
                    ))
                offset += PAGE_SIZE
                if offset >= data.get("totalFound", 0):
                    break
        return out
