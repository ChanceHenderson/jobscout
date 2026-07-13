"""Hacker News "Ask HN: Who is hiring?" adapter.

Each month HN's `whoishiring` account posts a thread whose top-level
comments are individual, free-text job posts — a rich source of
startup/remote roles that never touch an ATS or aggregator. Structuring
free text is exactly what the local LLM is for: unstructured -> Listing.

To keep it cheap, comments are keyword-pre-filtered against the search
terms before the LLM ever sees them (a thread has hundreds of posts;
only a handful match), and parsing is capped per run. Requires Ollama;
without it the adapter reports a run error and the pipeline proceeds.
"""
from __future__ import annotations

import html
import re
from typing import Iterable, Optional

from ..llm import OllamaClient, OllamaError
from ..models import Listing
from .base import (SearchQuery, SourceAdapter, SourceUnavailable, strip_html)

ALGOLIA_SEARCH = "https://hn.algolia.com/api/v1/search_by_date"
ALGOLIA_ITEM = "https://hn.algolia.com/api/v1/items/{id}"
MAX_PARSE_PER_RUN = 40   # cap LLM calls per collect

PARSE_SCHEMA = {
    "type": "object",
    "properties": {
        "is_job_post": {"type": "boolean"},
        "company": {"type": "string"},
        "title": {"type": "string"},
        "location": {"type": "string"},
        "remote": {"type": "boolean"},
        "salary": {"type": "string"},
        "apply_url": {"type": "string"},
    },
    "required": ["is_job_post", "company", "title", "location", "remote"],
}

_URL_RE = re.compile(r"https?://[^\s\"'<>)]+")


class HackerNewsAdapter(SourceAdapter):
    name = "hackernews"
    # LLM-parses hundreds of free-text posts — slow. Opt in explicitly
    # (--source hackernews); not part of a default collect.
    opt_in = True

    def __init__(self, http=None, client: Optional[OllamaClient] = None):
        super().__init__(http)
        self._client = client

    def _thread_id(self) -> Optional[str]:
        data = self.http.get_json(ALGOLIA_SEARCH, params={
            "query": "Ask HN: Who is hiring?",
            "tags": "story,author_whoishiring", "hitsPerPage": 1})
        hits = (data or {}).get("hits") or []
        return hits[0].get("objectID") if hits else None

    def fetch(self, query: SearchQuery,
              companies: Iterable[dict] = ()) -> list[Listing]:
        client = self._client or OllamaClient()
        if not client.available():
            raise SourceUnavailable(
                "Hacker News parsing needs Ollama (local LLM) — start it "
                "or drop 'hackernews' from your sources")
        thread_id = self._thread_id()
        if not thread_id:
            return []
        thread = self.http.get_json(ALGOLIA_ITEM.format(id=thread_id),
                                    timeout=45)
        comments = (thread or {}).get("children") or []
        terms = [t.lower() for t in query.terms]

        out: list[Listing] = []
        parsed = 0
        for c in comments:
            if parsed >= MAX_PARSE_PER_RUN:
                break
            text = strip_html(html.unescape(c.get("text") or ""))
            if len(text) < 40:
                continue
            # cheap pre-filter: only spend an LLM call on posts that
            # mention something the user searches for
            if terms and not any(t in text.lower() for t in terms):
                continue
            parsed += 1
            listing = self._parse(client, text, c)
            if listing is not None:
                out.append(listing)
        return out

    def _parse(self, client: OllamaClient, text: str,
               comment: dict) -> Optional[Listing]:
        prompt = f"""This is one comment from Hacker News "Who is hiring?".
Extract the job into structured fields. If it is not a genuine job
posting (e.g. a "seeking work" post or meta comment), set is_job_post
false. Use "" / false when a field isn't stated — never invent details.
remote = true only if the post says remote is allowed.

POST:
{text[:2500]}"""
        try:
            v = client.chat_json(prompt, PARSE_SCHEMA)
        except OllamaError:
            return None
        if not v.get("is_job_post") or not v.get("title"):
            return None
        # prefer the LLM-found apply URL, else the first link in the post,
        # else the HN comment permalink (always a valid destination)
        url = (v.get("apply_url") or "").strip()
        if not _URL_RE.match(url):
            m = _URL_RE.search(text)
            url = m.group(0) if m else \
                f"https://news.ycombinator.com/item?id={comment.get('id')}"
        return Listing(
            company=(v.get("company") or "").strip() or "(HN post)",
            title=v["title"].strip(),
            description=text,
            url=url,
            source=self.name,
            location=(v.get("location") or "").strip(),
            arrangement="remote" if v.get("remote") else "unknown",
            salary_raw=(v.get("salary") or "").strip(),
            posted_at=comment.get("created_at"),
            tags=["Hacker News Who's Hiring"],
        )
