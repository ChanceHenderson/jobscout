"""Tests for the ATS slug-discovery subsystem (B2): text harvesting,
Common Crawl parsing, slug-variant generation, probing with caching,
and crawl-yield recording. All offline (canned CDX/probe responses)."""
import os
import tempfile

from jobscout.db import Database
from jobscout.discovery import (harvest_all, probe_names, probe_slug,
                                prune_dead_boards, slug_variants,
                                slugs_in_text)
from jobscout.models import Listing


def _tmp_db():
    fd, path = tempfile.mkstemp(suffix=".db"); os.close(fd); os.unlink(path)
    return path


def test_crawl_scheduling():
    """Incremental crawl order: never-crawled first, then most fruitful,
    then stalest zero-yield; capped per cycle."""
    path = _tmp_db()
    with Database(path) as db:
        for slug in ("fresh", "high", "low", "zero"):
            db.add_company("greenhouse", slug)
        db.record_crawl_yield("greenhouse", "high", 12)
        db.record_crawl_yield("greenhouse", "low", 2)
        db.record_crawl_yield("greenhouse", "zero", 0)
        # 'fresh' left never-crawled (last_yield = -1)
        order = [c["slug"] for c in
                 db.companies_for_crawl("greenhouse", limit=0)]
        assert order[0] == "fresh"          # never-crawled first
        assert order.index("high") < order.index("low")   # yield desc
        assert order[-1] == "zero"          # zero-yield last
        # cap limits the batch, preserving priority
        assert db.companies_for_crawl("greenhouse", limit=2) == order[:2] \
            or [c["slug"] for c in db.companies_for_crawl("greenhouse", 2)] \
            == order[:2]
        # disabled boards are excluded
        db.set_company_active("greenhouse", "high", False)
        assert "high" not in [c["slug"] for c in
                              db.companies_for_crawl("greenhouse", 0)]
    os.unlink(path)
    print("crawl scheduling OK")


def test_slugs_in_text():
    blob = """
    https://boards.greenhouse.io/stripe/jobs/123
    https://job-boards.greenhouse.io/datadog
    check out jobs.lever.co/netflix and jobs.ashbyhq.com/linear
    https://jobs.smartrecruiters.com/Visa/456
    https://boards.greenhouse.io/embed/job_app?for=acme&token=1
    unrelated https://indeed.com/whatever
    """
    found = slugs_in_text(blob)
    assert ("greenhouse", "stripe") in found
    assert ("greenhouse", "datadog") in found
    assert ("greenhouse", "acme") in found        # embed form
    assert ("lever", "netflix") in found
    assert ("ashby", "linear") in found
    assert ("smartrecruiters", "visa") in found
    assert not any(a == "greenhouse" and s in ("embed", "jobs")
                   for a, s in found)
    print("slugs_in_text OK")


def test_slug_variants():
    assert slug_variants("Stripe") == ["stripe"]
    v = slug_variants("Acme Corp")
    assert "acmecorp" in v and "acme-corp" in v and "acme" in v
    v2 = slug_variants("Weights & Biases")
    assert "weightsbiases" in v2 and "weights-biases" in v2
    assert slug_variants("") == []
    assert slug_variants("!!!") == []
    print("slug_variants OK")


class FakeHttp:
    """Canned CDX + probe responses keyed by URL substring."""
    def __init__(self, json_map=None, text_map=None):
        self.json_map = json_map or {}
        self.text_map = text_map or {}
        self.probe_calls = []

    def get_json(self, url, params=None, timeout=30.0):
        for k, v in self.json_map.items():
            if k in url:
                if "boards-api.greenhouse.io" in url or "api.lever.co" in url:
                    self.probe_calls.append(url)
                return v
        if "boards-api.greenhouse.io" in url or "api.lever.co" in url:
            self.probe_calls.append(url)
        return None

    def get_text(self, url, params=None, timeout=30.0):
        for k, v in self.text_map.items():
            if k in url:
                return v
        return None


def test_harvest_common_crawl():
    path = _tmp_db()
    with Database(path) as db:
        db.add_company("greenhouse", "stripe", "Stripe")  # already known
        http = FakeHttp(
            json_map={"collinfo.json": [
                {"id": "CC-2026-05", "cdx-api": "https://index.commoncrawl.org/CC-2026-05-index"},
                {"id": "CC-2026-01", "cdx-api": "https://index.commoncrawl.org/CC-2026-01-index"},
            ]},
            text_map={"index": (
                "https://boards.greenhouse.io/stripe/jobs/1\n"
                "https://boards.greenhouse.io/notion\n"
                "https://boards.greenhouse.io/ramp/jobs/9\n")})
        report = harvest_all(db, ["greenhouse"], indexes=2, http=http)
        # stripe already known, notion + ramp are new
        assert report.total_new == 2
        regs = {(c["ats"], c["slug"]) for c in db.companies()}
        assert ("greenhouse", "notion") in regs
        assert ("greenhouse", "ramp") in regs
        vias = {c["slug"]: c["discovered_via"] for c in db.companies()}
        assert vias["notion"] == "commoncrawl"
    os.unlink(path)
    print("harvest_common_crawl OK")


def test_probe_names_with_cache():
    path = _tmp_db()
    with Database(path) as db:
        # notion is live on greenhouse; nothing on lever
        http = FakeHttp(json_map={
            "boards-api.greenhouse.io/v1/boards/notion/jobs":
                {"jobs": [{"id": 1}]},
        })
        report = probe_names(db, ["Notion"], ("greenhouse", "lever"), http)
        assert report.live == 1
        assert ("greenhouse", "notion") in {
            (c["ats"], c["slug"]) for c in db.companies()}
        assert db.companies()[0]["discovered_via"] == "probe"
        n_probes = len(http.probe_calls)

        # re-probing hits the cache — no new HTTP probes for dead guesses
        http.probe_calls.clear()
        report2 = probe_names(db, ["Notion"], ("greenhouse", "lever"), http)
        assert report2.probed == 0
        assert report2.cached_skips > 0
        assert len(http.probe_calls) == 0
    os.unlink(path)
    print("probe_names caching OK")


def test_probe_slug_shapes():
    # greenhouse: dict with non-empty 'jobs'
    http = FakeHttp(json_map={
        "boards-api.greenhouse.io/v1/boards/live/jobs": {"jobs": [{"id": 1}]},
        "boards-api.greenhouse.io/v1/boards/empty/jobs": {"jobs": []},
    })
    assert probe_slug(http, "greenhouse", "live") is True
    assert probe_slug(http, "greenhouse", "empty") is False
    assert probe_slug(http, "greenhouse", "missing") is False
    # lever: bare non-empty list
    http2 = FakeHttp(json_map={
        "api.lever.co/v0/postings/live": [{"id": "a"}],
        "api.lever.co/v0/postings/empty": [],
    })
    assert probe_slug(http2, "lever", "live") is True
    assert probe_slug(http2, "lever", "empty") is False
    print("probe_slug shapes OK")


def test_crawl_yield_recording():
    from jobscout import collect as collect_mod
    from jobscout.sources.base import SourceAdapter
    from jobscout.models import Profile
    from jobscout.normalize import canonical_url_key

    class FakeGH(SourceAdapter):
        name = "greenhouse"
        def fetch(self, query, companies=()):
            self.board_urls["acme"] = {
                canonical_url_key("https://boards.greenhouse.io/acme/jobs/1")}
            self.board_urls["deadco"] = set()   # fetched, zero jobs
            return [Listing(company="Acme", title="Data Engineer",
                            description="Pipelines and warehouses here.",
                            url="https://boards.greenhouse.io/acme/jobs/1",
                            source="greenhouse", arrangement="remote")]

    path = _tmp_db()
    with Database(path) as db:
        db.save_profile(Profile(search_terms=["data engineer"],
                                arrangements=["remote", "hybrid", "onsite"]))
        db.add_company("greenhouse", "acme", "Acme")
        db.add_company("greenhouse", "deadco", "DeadCo")
        orig = dict(collect_mod.ADAPTERS)
        collect_mod.ADAPTERS.clear()
        collect_mod.ADAPTERS["greenhouse"] = FakeGH
        try:
            collect_mod.run_collect(db, db.load_profile(),
                                    sources=["greenhouse"])
        finally:
            collect_mod.ADAPTERS.clear()
            collect_mod.ADAPTERS.update(orig)
        cos = {c["slug"]: c for c in db.companies()}
        assert cos["acme"]["last_yield"] == 1
        assert cos["acme"]["last_crawled"]
        assert cos["deadco"]["last_yield"] == 0
    os.unlink(path)
    print("crawl yield recording OK")


def test_dead_board_immediate_disable():
    """A board that 404s is disabled on first contact, not after 3
    strikes; a transiently-unreachable board keeps the grace."""
    from jobscout import collect as collect_mod
    from jobscout.sources.base import SourceAdapter
    from jobscout.models import Profile
    from jobscout.normalize import canonical_url_key

    class FakeGH(SourceAdapter):
        name = "greenhouse"
        def fetch(self, query, companies=()):
            self.board_urls["live"] = {
                canonical_url_key("https://boards.greenhouse.io/live/jobs/1")}
            self.dead_boards.add("gone")     # returned 404
            # 'flaky' is neither live nor dead → transient, keeps grace
            return [Listing(company="Live Co", title="Data Engineer",
                            description="Pipelines here at scale.",
                            url="https://boards.greenhouse.io/live/jobs/1",
                            source="greenhouse", arrangement="remote")]

    path = _tmp_db()
    with Database(path) as db:
        db.save_profile(Profile(search_terms=["data engineer"],
                                arrangements=["remote", "hybrid", "onsite"]))
        for slug in ("live", "gone", "flaky"):
            db.add_company("greenhouse", slug)
        orig = dict(collect_mod.ADAPTERS)
        collect_mod.ADAPTERS.clear()
        collect_mod.ADAPTERS["greenhouse"] = FakeGH
        try:
            report = collect_mod.run_collect(db, db.load_profile(),
                                             sources=["greenhouse"])
        finally:
            collect_mod.ADAPTERS.clear()
            collect_mod.ADAPTERS.update(orig)
        active = {c["slug"] for c in db.companies()}   # active_only
        assert "gone" not in active                    # disabled immediately
        assert "live" in active and "flaky" in active  # both still active
        allc = {c["slug"]: c for c in db.companies(active_only=False)}
        assert allc["flaky"]["fail_count"] == 1        # 3-strike grace
        assert report.results[0].dead_disabled == 1
    os.unlink(path)
    print("dead board immediate disable OK")


test_crawl_scheduling()
test_slugs_in_text()
test_slug_variants()
test_harvest_common_crawl()
test_probe_names_with_cache()
test_probe_slug_shapes()
def test_prune_dead_boards():
    """Parallel reachability check: 404 disables, 200 keeps, transient
    (None) leaves the board active. DB writes stay on the main thread."""
    path = _tmp_db()
    with Database(path) as db:
        db.add_company("greenhouse", "live")     # 200 -> alive
        db.add_company("greenhouse", "gone")     # 404 -> disabled
        db.add_company("greenhouse", "empty")    # 200 (no openings) -> alive
        db.add_company("lever", "flaky")         # transient -> kept, unknown

        # injected probe: (ats,slug) -> True/False/None, no real HTTP
        status_map = {("greenhouse", "live"): True,
                      ("greenhouse", "gone"): False,
                      ("greenhouse", "empty"): True,
                      ("lever", "flaky"): None}
        seen = []
        report = prune_dead_boards(
            db, workers=4, probe_fn=lambda a, s: status_map[(a, s)],
            on_each=lambda d, t, a, s, st: seen.append((s, st)))
        assert report.checked == 4
        assert report.alive == 2       # live + empty
        assert report.disabled == 1    # gone
        assert report.unknown == 1     # flaky kept
        active = {(c["ats"], c["slug"]) for c in db.companies()}
        assert ("greenhouse", "gone") not in active
        assert ("greenhouse", "live") in active
        assert ("greenhouse", "empty") in active     # not disabled!
        assert ("lever", "flaky") in active          # transient kept
        assert db.probe_seen("greenhouse", "gone") is False
        assert len(seen) == 4          # progress fired for every board
        # ats filter + limit
        report2 = prune_dead_boards(
            db, ats_types=["greenhouse"], limit=1,
            probe_fn=lambda a, s: True)
        assert report2.checked == 1
    os.unlink(path)
    print("prune dead boards (parallel) OK")


test_crawl_yield_recording()
test_dead_board_immediate_disable()
test_prune_dead_boards()
print("ALL DISCOVERY TESTS PASSED")
