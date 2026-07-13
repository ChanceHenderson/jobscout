"""ATS board discovery — growing the crawl registry from many angles.

The Greenhouse/Lever/Ashby/SmartRecruiters public JSON boards are the
canonical, reliable source, but only for companies whose slug we know.
Four compounding strategies fill the registry:

1. Aggregator harvest (Discoverer): every Adzuna/JobSpy listing URL (or
   its direct-apply mirror) that points at an ATS host reveals a slug.
   collect runs this on every fetched listing; `companies discover`
   sweeps URLs already stored.
2. Common Crawl (harvest_common_crawl): the free CDX index is the
   closest thing to a central directory of ATS boards — query it for
   each ATS host and extract slugs from the captured URLs.
3. Slug probing (probe_names): ATS slugs are almost always the
   normalized company name, so name lists can be validated straight
   against the public board APIs; dead guesses are cached, never
   retried.
4. Public/seed corpora (seed_companies): curated name lists feed the
   probe, validated before anything enters the registry.
"""
from __future__ import annotations

import json
import re
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from typing import Callable, Iterable, Optional

import requests

from .db import Database
from .normalize import normalize_company
from .sources.base import USER_AGENT, PoliteSession

# order matters: the embed form must match before the generic board form,
# or "embed" would be captured as a slug
_PATTERNS: list[tuple[str, re.Pattern]] = [
    ("greenhouse",
     re.compile(r"greenhouse\.io/embed/job_app\?for=([A-Za-z0-9_-]+)", re.I)),
    ("greenhouse",
     re.compile(r"(?:boards|job-boards)\.greenhouse\.io/([A-Za-z0-9_-]+)", re.I)),
    ("lever",
     re.compile(r"jobs\.(?:eu\.)?lever\.co/([A-Za-z0-9_-]+)", re.I)),
    ("ashby",
     re.compile(r"jobs\.ashbyhq\.com/([A-Za-z0-9_.%-]+)", re.I)),
    ("smartrecruiters",
     re.compile(r"(?:jobs|careers)\.smartrecruiters\.com/([A-Za-z0-9_-]+)", re.I)),
]

# path segments that regexes above can capture but are never board slugs
_NOT_SLUGS = {"embed", "job_app", "v0", "postings", "api", "jobs", "careers"}


def discover_ats(url: str) -> Optional[tuple[str, str]]:
    """(ats, slug) revealed by a URL, or None."""
    if not url:
        return None
    for ats, pattern in _PATTERNS:
        m = pattern.search(url)
        if m:
            slug = m.group(1).lower().strip()
            if slug and slug not in _NOT_SLUGS:
                return ats, slug
    return None


class Discoverer:
    """Registers boards as URLs reveal them; dedupes in memory so a
    collect run does one DB write per genuinely new board."""

    def __init__(self, db: Database):
        self.db = db
        self.known: set[tuple[str, str]] = {
            (c["ats"], c["slug"])
            for c in db.companies(active_only=False)}
        self.discovered: list[tuple[str, str]] = []

    def offer(self, urls: Iterable[str], company_name: str = "") -> int:
        """Inspect URLs; register any new boards. Returns how many."""
        added = 0
        for url in urls:
            hit = discover_ats(url)
            if hit is None or hit in self.known:
                continue
            ats, slug = hit
            if self.db.add_company(ats, slug, company_name,
                                   discovered_via="aggregator"):
                self.known.add(hit)
                self.discovered.append(hit)
                added += 1
        return added


def discover_from_stored(db: Database) -> list[tuple[str, str]]:
    """Sweep every stored listing URL + mirrors for board slugs."""
    disc = Discoverer(db)
    for l in db.all_listings():
        disc.offer([l.url, *l.alt_urls], company_name=l.company)
    return disc.discovered


def slugs_in_text(text: str) -> set[tuple[str, str]]:
    """Every (ats, slug) pair mentioned anywhere in a blob — used to mine
    Common Crawl responses and public dataset READMEs uniformly."""
    found: set[tuple[str, str]] = set()
    if not text:
        return found
    for ats, pattern in _PATTERNS:
        for m in pattern.finditer(text):
            slug = m.group(1).lower().strip()
            if slug and slug not in _NOT_SLUGS:
                found.add((ats, slug))
    return found


# ---------- Common Crawl slug harvest (B2a) ----------

# the public host that carries each ATS's boards, for CDX host queries
_CDX_HOSTS = {
    "greenhouse": ["boards.greenhouse.io", "job-boards.greenhouse.io"],
    "lever": ["jobs.lever.co"],
    "ashby": ["jobs.ashbyhq.com"],
    "smartrecruiters": ["jobs.smartrecruiters.com"],
}
_COLLINFO_URL = "https://index.commoncrawl.org/collinfo.json"


def _cdx_endpoints(http: PoliteSession, indexes: int) -> list[str]:
    """The most recent `indexes` CDX query endpoints (boards come and go,
    so several crawls are worth scanning)."""
    info = http.get_json(_COLLINFO_URL, timeout=30)
    if not isinstance(info, list):
        return []
    out = []
    for entry in info[:indexes]:
        api = entry.get("cdx-api")
        if api:
            out.append(api)
    return out


def harvest_common_crawl(http: PoliteSession, ats: str, indexes: int = 2,
                         per_query_limit: int = 20000) -> set[str]:
    """Slugs for one ATS from the free Common Crawl CDX index. Never
    raises — a CDX outage returns whatever was gathered so a harvest run
    degrades gracefully."""
    slugs: set[str] = set()
    endpoints = _cdx_endpoints(http, indexes)
    for host in _CDX_HOSTS.get(ats, []):
        for endpoint in endpoints:
            text = http.get_text(endpoint, params={
                "url": host, "matchType": "host", "fl": "url",
                "collapse": "urlkey", "output": "text",
                "limit": per_query_limit}, timeout=90)
            if not text:
                continue
            for ats2, slug in slugs_in_text(text):
                if ats2 == ats:
                    slugs.add(slug)
    return slugs


# ---------- slug probing from company names (B2c) ----------

_PUNCT_RE = re.compile(r"[^a-z0-9\s]")

# public board endpoints: 200 with a non-empty posting list = live board
_PROBE = {
    "greenhouse": ("https://boards-api.greenhouse.io/v1/boards/{slug}/jobs",
                   "jobs"),
    "lever": ("https://api.lever.co/v0/postings/{slug}?mode=json", None),
    "ashby": ("https://api.ashbyhq.com/posting-api/job-board/{slug}", "jobs"),
    "smartrecruiters":
        ("https://api.smartrecruiters.com/v1/companies/{slug}/postings",
         "content"),
}


def slug_variants(name: str) -> list[str]:
    """Plausible ATS slugs for a company name: slugs are almost always
    the normalized name (stripe, hashicorp), sometimes hyphenated or the
    first word alone."""
    raw = _PUNCT_RE.sub(" ", (name or "").lower()).split()
    if not raw:
        return []
    variants = ["".join(raw), "-".join(raw)]
    norm = normalize_company(name)          # legal suffixes stripped
    nraw = _PUNCT_RE.sub(" ", norm).split()
    if nraw:
        variants += ["".join(nraw), "-".join(nraw)]
    if len(raw) > 1:
        variants.append(raw[0])             # "acme corp" -> "acme"
    # dedupe, keep order, drop 1-char noise
    seen, out = set(), []
    for v in variants:
        if len(v) >= 2 and v not in seen:
            seen.add(v)
            out.append(v)
    return out


def probe_slug(http: PoliteSession, ats: str, slug: str) -> bool:
    """Is {slug} a live board on {ats}? (public read-only API)."""
    spec = _PROBE.get(ats)
    if spec is None:
        return False
    url, key = spec
    data = http.get_json(url.format(slug=slug), timeout=20)
    if data is None:
        return False
    if key is None:                          # lever: bare list
        return isinstance(data, list) and len(data) > 0
    items = data.get(key) if isinstance(data, dict) else None
    return bool(items)


@dataclass
class ProbeReport:
    probed: int = 0
    live: int = 0
    cached_skips: int = 0
    found: list[tuple[str, str, str]] = field(default_factory=list)  # ats,slug,name

    def summary(self) -> str:
        return (f"Probed {self.probed} slug guesses, {self.live} live boards "
                f"registered ({self.cached_skips} skipped as already probed).")


def probe_names(db: Database, names: Iterable[str],
                ats_types: tuple[str, ...] = ("greenhouse", "lever"),
                http: Optional[PoliteSession] = None,
                on_find=None) -> ProbeReport:
    """Turn a company-name list into live boards by probing public APIs.
    Dead guesses are cached so they're never retried."""
    http = http or PoliteSession()
    report = ProbeReport()
    known = {(c["ats"], c["slug"])
             for c in db.companies(active_only=False)}
    for name in names:
        for slug in slug_variants(name):
            for ats in ats_types:
                if (ats, slug) in known:
                    continue
                cached = db.probe_seen(ats, slug)
                if cached is not None:
                    report.cached_skips += 1
                    if cached and (ats, slug) not in known:
                        db.add_company(ats, slug, name, discovered_via="probe")
                        known.add((ats, slug))
                    continue
                alive = probe_slug(http, ats, slug)
                db.record_probe(ats, slug, alive)
                report.probed += 1
                if alive:
                    db.add_company(ats, slug, name, discovered_via="probe")
                    known.add((ats, slug))
                    report.live += 1
                    report.found.append((ats, slug, name))
                    if on_find is not None:
                        on_find(ats, slug, name)
    return report


def board_reachable(session: requests.Session, ats: str, slug: str,
                    timeout=(10, 20)) -> Optional[bool]:
    """Reachability of one board, by HTTP status only:
    True = exists (200, even with no current openings),
    False = gone (404),
    None = unknown (5xx/429/network) — never disable on a transient.
    Distinct from probe_slug, which requires *open jobs* (for discovery)."""
    spec = _PROBE.get(ats)
    if spec is None:
        return None
    url = spec[0].format(slug=slug)
    try:
        r = session.get(url, timeout=timeout,
                        headers={"User-Agent": USER_AGENT})
    except requests.RequestException:
        return None
    if r.status_code == 404:
        return False
    if r.status_code == 200:
        return True
    return None


@dataclass
class PruneReport:
    checked: int = 0
    alive: int = 0
    disabled: int = 0
    unknown: int = 0      # transient/unclear — left active

    def summary(self) -> str:
        extra = f", {self.unknown} unclear (kept)" if self.unknown else ""
        return (f"Reachability: checked {self.checked} boards — "
                f"{self.alive} alive, {self.disabled} gone (404) and "
                f"disabled{extra}.")


def prune_dead_boards(db: Database, ats_types: Optional[Iterable[str]] = None,
                      limit: int = 0, workers: int = 8,
                      probe_fn: Optional[Callable[[str, str], Optional[bool]]]
                      = None, on_each=None) -> PruneReport:
    """Standalone reachability sweep: check active boards concurrently and
    disable only the ones that return a definitive 404. The HTTP probes
    run in a bounded thread pool (I/O-bound — many can be in flight at
    once); all DB writes happen on this thread, so SQLite is never
    touched concurrently. Only 404s disable — a 200 (even with no current
    openings) or a transient error leaves the board active."""
    report = PruneReport()
    boards = [c for c in db.companies(active_only=True)
              if ats_types is None or c["ats"] in ats_types]
    if limit:
        boards = boards[:limit]
    total = len(boards)

    # default probe shares one Session (its urllib3 pool is thread-safe)
    session = None
    if probe_fn is None:
        session = requests.Session()
        probe_fn = lambda ats, slug: board_reachable(session, ats, slug)

    done = 0
    try:
        with ThreadPoolExecutor(max_workers=max(1, workers)) as ex:
            futures = {ex.submit(probe_fn, c["ats"], c["slug"]): c
                       for c in boards}
            for fut in as_completed(futures):
                c = futures[fut]
                ats, slug = c["ats"], c["slug"]
                try:
                    status = fut.result()
                except Exception:  # noqa: BLE001 — worker error = unknown
                    status = None
                done += 1
                report.checked += 1
                if status is False:
                    db.record_probe(ats, slug, False)
                    db.set_company_active(ats, slug, False)
                    report.disabled += 1
                elif status is True:
                    db.record_probe(ats, slug, True)
                    report.alive += 1
                else:
                    report.unknown += 1
                if on_each is not None:
                    on_each(done, total, ats, slug, status)
    finally:
        if session is not None:
            session.close()
    return report


@dataclass
class HarvestReport:
    per_ats: dict = field(default_factory=dict)   # ats -> (found, new)
    total_new: int = 0

    def summary(self) -> str:
        lines = ["Common Crawl harvest:"]
        for ats, (found, new) in sorted(self.per_ats.items()):
            lines.append(f"  {ats:16s} {found:6d} slugs seen, {new} new")
        lines.append(f"Total new boards: {self.total_new} "
                     "(crawled from the next collect on)")
        return "\n".join(lines)


def harvest_all(db: Database, ats_types: Iterable[str] = _CDX_HOSTS,
                indexes: int = 2, http: Optional[PoliteSession] = None,
                validate: bool = False) -> HarvestReport:
    """Harvest Common Crawl for each ATS and register new boards. With
    validate, each new slug is probed live before registering (slower,
    but no dead boards enter the crawl)."""
    http = http or PoliteSession()
    report = HarvestReport()
    known = {(c["ats"], c["slug"]) for c in db.companies(active_only=False)}
    for ats in ats_types:
        slugs = harvest_common_crawl(http, ats, indexes=indexes)
        new = 0
        for slug in slugs:
            if (ats, slug) in known:
                continue
            if validate and not probe_slug(http, ats, slug):
                db.record_probe(ats, slug, False)
                continue
            if db.add_company(ats, slug, discovered_via="commoncrawl"):
                known.add((ats, slug))
                new += 1
        report.per_ats[ats] = (len(slugs), new)
        report.total_new += new
    return report
