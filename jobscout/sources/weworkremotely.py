"""WeWorkRemotely adapter.

Public all-jobs RSS feed, one request:
    https://weworkremotely.com/remote-jobs.rss
Item titles are "Company: Role". Everything is remote; the <region>
element (when present) narrows geography.
"""
from __future__ import annotations

import xml.etree.ElementTree as ET
from email.utils import parsedate_to_datetime
from typing import Iterable

from ..models import Listing
from .base import SearchQuery, SourceAdapter, strip_html, title_matches

FEED_URL = "https://weworkremotely.com/remote-jobs.rss"


def _first_text(item: ET.Element, *tags: str) -> str:
    for tag in tags:
        el = item.find(tag)
        if el is not None and el.text:
            return el.text.strip()
    return ""


class WeWorkRemotelyAdapter(SourceAdapter):
    name = "weworkremotely"

    def fetch(self, query: SearchQuery,
              companies: Iterable[dict] = ()) -> list[Listing]:
        raw = self.http.get_text(FEED_URL)
        if not raw:
            return []
        try:
            root = ET.fromstring(raw)
        except ET.ParseError:
            return []
        out: list[Listing] = []
        for item in root.iter("item"):
            raw_title = _first_text(item, "title")
            company, _, title = raw_title.partition(":")
            company, title = company.strip(), title.strip()
            if not title:   # no "Company:" prefix — treat whole as title
                company, title = "", company
            if not title_matches(title, query.terms):
                continue
            posted_at = None
            pub = _first_text(item, "pubDate")
            if pub:
                try:
                    posted_at = parsedate_to_datetime(pub).isoformat()
                except (ValueError, TypeError):
                    pass
            region = _first_text(item, "region")
            tags = [c.text.strip() for c in item.findall("category")
                    if c.text and c.text.strip()][:8]
            out.append(Listing(
                company=company,
                title=title,
                description=strip_html(_first_text(item, "description")),
                url=_first_text(item, "link"),
                source=self.name,
                location=region or "Remote",
                arrangement="remote",
                posted_at=posted_at,
                tags=tags,
            ))
        return out
