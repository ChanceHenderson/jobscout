"""Shared plumbing for source adapters: polite HTTP, query shape, and the
light text helpers every adapter needs (HTML stripping, title matching,
arrangement detection). Heavier normalization lands in phase 3."""
from __future__ import annotations

import html
import re
import threading
import time
from abc import ABC, abstractmethod
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from typing import Callable, Iterable, Iterator, Optional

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


def _term_words(term: str) -> frozenset[str]:
    """A term's identity for dedup: its set of lowercase words, lightly
    stemmed so 'automation testing engineer' == 'test automation engineer'."""
    words = re.split(r"[^a-z0-9+#]+", term.lower())
    return frozenset(w[:-3] if w.endswith("ing") and len(w) > 5 else w
                     for w in words if w)


def dedupe_terms(terms: Iterable[str]) -> list[str]:
    """Collapse a redundant term list to the distinct queries worth running.

    Two reductions, both recall-safe for AND-semantics matching (server-side
    search engines and title_matches alike):
    - word-set duplicates ('automation test engineer' vs 'test automation
      engineer') keep only the first;
    - a term whose word set strictly contains another term's is dropped —
      anything 'senior test automation engineer' would match, plain 'test
      automation engineer' already matches.
    Order is preserved, so broad terms stay in profile order."""
    cleaned = [(t.strip(), _term_words(t)) for t in terms if t and t.strip()]
    all_sets = [ws for _, ws in cleaned if ws]
    kept, seen = [], set()
    for text, ws in cleaned:
        if not ws or ws in seen:
            continue
        if any(other < ws for other in all_sets):
            continue
        seen.add(ws)
        kept.append(text)
    return kept


@dataclass
class SearchQuery:
    """What the orchestrator asks a source for, derived from the profile."""
    terms: list[str] = field(default_factory=list)
    locations: list[str] = field(default_factory=list)
    remote_ok: bool = True
    remote_only: bool = False     # profile accepts remote and nothing else
    max_results: int = 100        # per source, aggregators only
    max_age_days: Optional[int] = None  # only postings this fresh

    @classmethod
    def from_profile(cls, profile: Profile, max_results: int = 100) -> "SearchQuery":
        # search_terms AND target_titles: search_terms alone missed roles
        # whose titles only a target_title matches (e.g. plain 'QA
        # Engineer'); dedupe_terms keeps the union from bloating queries
        terms = dedupe_terms((profile.search_terms or [])
                             + (profile.target_titles or []))
        arrangements = set(profile.arrangements or [])
        return cls(
            terms=terms,
            locations=profile.locations,
            remote_ok="remote" in arrangements,
            remote_only=arrangements == {"remote"},
            max_results=max_results,
            max_age_days=profile.max_age_days,
        )


class PoliteSession:
    """requests.Session wrapper: identifies itself, paces per-host, backs off
    on 429/5xx, and never raises — failures return None so one bad company
    slug or flaky endpoint can't kill a collect run.

    Thread-safe: sources fetch concurrently and share one instance, so
    pacing takes a per-host lock (callers to the same host serialize at
    MIN_REQUEST_INTERVAL; different hosts don't block each other) and the
    last-status bookkeeping is thread-local."""

    def __init__(self):
        self.session = requests.Session()
        self.session.headers["User-Agent"] = USER_AGENT
        self._last_request: dict[str, float] = {}
        self._locks_guard = threading.Lock()
        self._host_locks: dict[str, threading.Lock] = {}
        self._tls = threading.local()

    @property
    def _last_status(self) -> Optional[int]:
        return getattr(self._tls, "status", None)

    @_last_status.setter
    def _last_status(self, value: Optional[int]) -> None:
        self._tls.status = value

    def _pace(self, url: str) -> None:
        host = url.split("/")[2] if "://" in url else url
        with self._locks_guard:
            host_lock = self._host_locks.setdefault(host, threading.Lock())
        with host_lock:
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


# default thread-pool width for ATS board crawls. All of a vendor's boards
# live behind one API host, so this is also the per-host concurrency —
# kept modest, with 429/5xx still honored by backoff in _session_json.
DEFAULT_BOARD_WORKERS = 8
_RETRY_STATUS = (429, 500, 502, 503, 504)


def board_workers(source: str, default: int = DEFAULT_BOARD_WORKERS) -> int:
    """Crawl concurrency for an ATS source, overridable per vendor via
    secrets.json `{source: {workers: N}}` or JOBSCOUT_{SOURCE}_WORKERS."""
    from ..config import get_secret
    try:
        n = int(get_secret(source, "workers",
                           f"JOBSCOUT_{source.upper()}_WORKERS",
                           str(default)))
    except ValueError:
        n = default
    return max(1, n)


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

    # ---------- parallel board crawling (ATS adapters) ----------

    def _new_session(self) -> requests.Session:
        """Dedicated session for worker threads (bypasses PoliteSession's
        per-host pacing — concurrency is bounded instead). Overridable so
        tests can inject a fake without real HTTP."""
        session = requests.Session()
        session.headers["User-Agent"] = USER_AGENT
        return session

    def _session_json(self, session, url: str,
                      params: Optional[dict] = None
                      ) -> tuple[Optional[dict | list], Optional[int]]:
        """One GET on a dedicated session → (json, status). Retries 429/5xx
        and network errors with backoff so a transient blip doesn't drop a
        live board; 404 is definitive (board gone)."""
        for attempt in range(3):
            try:
                r = session.get(url, params=params, timeout=DEFAULT_TIMEOUT)
            except requests.RequestException:
                time.sleep(2 * (attempt + 1))
                continue
            if r.status_code == 200:
                try:
                    return r.json(), 200
                except ValueError:
                    return None, 200
            if r.status_code == 404:
                return None, 404
            if r.status_code in _RETRY_STATUS:
                time.sleep(2 * (attempt + 1))
                continue
            return None, r.status_code
        return None, None

    def _parallel(self, items: Iterable, work: Callable, workers: int
                  ) -> Iterator[tuple[dict, object]]:
        """Run `work(session, item)` for every item on a bounded thread
        pool sharing one dedicated session; yield (item, result) in
        completion order ON THE CALLER'S THREAD, so consumers can parse and
        mutate shared state (board_urls, dead_boards, out) without locks.
        A worker exception yields (item, None)."""
        items = list(items)
        session = self._new_session()
        try:
            with ThreadPoolExecutor(max_workers=max(1, workers)) as ex:
                futures = {ex.submit(work, session, item): item
                           for item in items}
                for fut in as_completed(futures):
                    item = futures[fut]
                    try:
                        result = fut.result()
                    except Exception:  # noqa: BLE001 — one board must not kill the crawl
                        result = None
                    yield item, result
        finally:
            close = getattr(session, "close", None)
            if close is not None:
                close()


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
