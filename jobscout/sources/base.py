"""Shared plumbing for source adapters: polite HTTP, query shape, and the
light text helpers every adapter needs (HTML stripping, title matching,
arrangement detection). Heavier normalization lands in phase 3."""
from __future__ import annotations

import html
import re
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Iterable, Optional

import requests

from ..models import Listing, Profile

USER_AGENT = "JobScout/0.1 (personal job-search tool; single user; low volume)"

# per-host request pacing; ATS APIs are permissive but we stay polite anyway
MIN_REQUEST_INTERVAL = 1.0   # seconds between requests to the same host
MAX_RETRIES = 3
BACKOFF_BASE = 5.0           # 5s, 10s, 20s on 429/5xx
# (connect, read): fail fast if a host won't connect, but give a slow
# board plenty of read time so it isn't dropped mid-response during a
# large multi-hundred-board crawl
DEFAULT_TIMEOUT = (15.0, 60.0)


@dataclass
class SearchQuery:
    """What the orchestrator asks a source for, derived from the profile."""
    terms: list[str] = field(default_factory=list)
    locations: list[str] = field(default_factory=list)
    remote_ok: bool = True
    max_results: int = 100        # per source, aggregators only
    max_age_days: Optional[int] = None  # only postings this fresh

    @classmethod
    def from_profile(cls, profile: Profile, max_results: int = 100) -> "SearchQuery":
        return cls(
            terms=profile.search_terms or profile.target_titles,
            locations=profile.locations,
            remote_ok="remote" in profile.arrangements,
            max_results=max_results,
            max_age_days=profile.max_age_days,
        )


class PoliteSession:
    """requests.Session wrapper: identifies itself, paces per-host, backs off
    on 429/5xx, and never raises — failures return None so one bad company
    slug or flaky endpoint can't kill a collect run."""

    def __init__(self):
        self.session = requests.Session()
        self.session.headers["User-Agent"] = USER_AGENT
        self._last_request: dict[str, float] = {}
        self._last_status: Optional[int] = None

    def _pace(self, url: str) -> None:
        host = url.split("/")[2] if "://" in url else url
        elapsed = time.monotonic() - self._last_request.get(host, 0.0)
        if elapsed < MIN_REQUEST_INTERVAL:
            time.sleep(MIN_REQUEST_INTERVAL - elapsed)
        self._last_request[host] = time.monotonic()

    def _get(self, url: str, params: Optional[dict], timeout,
             headers: Optional[dict] = None) -> Optional[requests.Response]:
        for attempt in range(MAX_RETRIES):
            self._pace(url)
            try:
                resp = self.session.get(url, params=params, timeout=timeout,
                                        headers=headers)
            except requests.RequestException:
                self._last_status = None
                time.sleep(BACKOFF_BASE * (2 ** attempt))
                continue
            self._last_status = resp.status_code
            if resp.status_code == 200:
                return resp
            if resp.status_code == 404:
                return None  # unknown board/company slug — not retryable
            if resp.status_code in (429, 500, 502, 503, 504):
                time.sleep(BACKOFF_BASE * (2 ** attempt))
                continue
            return None  # other 4xx — give up quietly
        return None

    def get_json(self, url: str, params: Optional[dict] = None,
                 timeout=DEFAULT_TIMEOUT,
                 headers: Optional[dict] = None) -> Optional[dict | list]:
        return self.get_json_status(url, params, timeout, headers)[0]

    def get_json_status(self, url: str, params: Optional[dict] = None,
                        timeout=DEFAULT_TIMEOUT, headers: Optional[dict] = None
                        ) -> tuple[Optional[dict | list], Optional[int]]:
        """Like get_json but also reports the HTTP status (or None on a
        network failure) so callers can tell a definitive 404 from a
        transient error worth retrying later."""
        self._last_status = None
        resp = self._get(url, params, timeout, headers)
        status = self._last_status
        if resp is None:
            return None, status
        try:
            return resp.json(), status
        except ValueError:
            return None, status

    def get_text(self, url: str, params: Optional[dict] = None,
                 timeout=DEFAULT_TIMEOUT) -> Optional[str]:
        """For non-JSON endpoints (RSS feeds)."""
        resp = self._get(url, params, timeout)
        return resp.text if resp is not None else None


class SourceUnavailable(RuntimeError):
    """A source can't run in this environment — missing credentials or an
    optional dependency, not a crash. collect skips it cleanly (no
    traceback) and moves on. Subclasses RuntimeError so callers that
    already `except RuntimeError` keep working."""


class SourceAdapter(ABC):
    """One job source. `companies` is only consulted by ATS adapters."""
    name: str = "base"
    # opt-in sources are expensive/slow (e.g. local-LLM parsing) and are
    # skipped by a default all-sources collect — run them with an explicit
    # --source. Keeps `jobscout run` from silently doing minutes of work.
    opt_in: bool = False

    def __init__(self, http: Optional[PoliteSession] = None):
        self.http = http or PoliteSession()
        # ATS adapters record every job URL key present on each fetched
        # board (pre-filtering): slug -> set of canonical URL keys. A slug
        # missing from this dict means the fetch failed — no conclusions.
        # collect uses it to notice stored postings that have vanished.
        self.board_urls: dict[str, set[str]] = {}
        # slugs that returned a definitive 404 (board doesn't exist) this
        # run — collect disables these immediately rather than after the
        # 3-strike grace meant for transient failures. Common Crawl
        # harvested slugs are historical, so many are dead.
        self.dead_boards: set[str] = set()

    @abstractmethod
    def fetch(self, query: SearchQuery,
              companies: Iterable[dict] = ()) -> list[Listing]:
        """Return listings matching the query. Must not raise on per-item
        failures; collect() records adapter-level errors."""


# ---------- text helpers ----------

_TAG_RE = re.compile(r"<[^>]+>")
_WS_RE = re.compile(r"[ \t]+")
_BLOCK_RE = re.compile(r"</?(p|div|br|li|ul|ol|h[1-6]|tr)[^>]*>", re.I)


def strip_html(raw: str) -> str:
    """HTML → readable plain text. Greenhouse double-escapes entities."""
    if not raw:
        return ""
    text = html.unescape(html.unescape(raw))
    text = _BLOCK_RE.sub("\n", text)
    text = _TAG_RE.sub(" ", text)
    text = _WS_RE.sub(" ", text)
    lines = [ln.strip() for ln in text.splitlines()]
    return "\n".join(ln for ln in lines if ln)


def title_matches(title: str, terms: list[str]) -> bool:
    """True if any search term's words all appear in the title.
    Empty terms accept everything (aggregators pre-filter server-side)."""
    if not terms:
        return True
    t = title.lower()
    for term in terms:
        words = term.lower().split()
        if words and all(w in t for w in words):
            return True
    return False


_REMOTE_RE = re.compile(r"\b(fully.?remote|remote.?(first|friendly|only)?|work from home|wfh)\b", re.I)
_HYBRID_RE = re.compile(r"\bhybrid\b", re.I)
_ONSITE_RE = re.compile(r"\b(on.?site|in.?office|in.?person)\b", re.I)


def detect_arrangement(*texts: str) -> str:
    """Best-effort remote/hybrid/onsite from location + title text. Checked
    in priority order; phase 3 refines this with description analysis."""
    blob = " ".join(t for t in texts if t)
    if _HYBRID_RE.search(blob):
        return "hybrid"
    if _REMOTE_RE.search(blob):
        return "remote"
    if _ONSITE_RE.search(blob):
        return "onsite"
    return "unknown"
