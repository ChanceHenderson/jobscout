"""Tests for the polish batch: auto-cull, run/expand CLI wiring, board
health auto-disable, estimated-salary marking, cover-letter plumbing,
and the dashboard's filters/search/pagination."""
import os
import tempfile
import threading
import urllib.request
from urllib.parse import quote

from jobscout.db import Database
from jobscout.judge import CULL_THRESHOLD, cull_low_scores
from jobscout.models import Listing, Profile


def L(**kw):
    base = dict(company="Acme", title="Data Engineer",
                description="Build pipelines for the data platform team.",
                url="https://x.example/1", source="greenhouse")
    base.update(kw)
    return Listing(**base)


def _tmp_db():
    fd, path = tempfile.mkstemp(suffix=".db"); os.close(fd); os.unlink(path)
    return path


def test_cull():
    path = _tmp_db()
    with Database(path) as db:
        low, _ = db.upsert_listing(L(url="https://x.example/low"))
        db.update_score(low, 0.42, {"mech": 0.6, "llm": 0.2}, "Weak fit.")
        high, _ = db.upsert_listing(L(url="https://x.example/high"))
        db.update_score(high, 0.80, {"mech": 0.8, "llm": 0.8}, "Great.")
        unjudged, _ = db.upsert_listing(L(url="https://x.example/unjudged"))
        db.update_score(unjudged, 0.30, {"title": 0.3}, "")  # no llm key
        interested, _ = db.upsert_listing(L(url="https://x.example/int"))
        db.update_score(interested, 0.10, {"mech": 0.1, "llm": 0.1}, "")
        db.set_status(interested, "interested")

        culled = cull_low_scores(db)
        assert culled == 1
        assert db.get_listing(low).status == "rejected"
        assert db.get_listing(low).rationale.startswith(
            f"auto-culled (< {CULL_THRESHOLD:.2f})")
        assert db.get_listing(high).status == "new"
        # mechanical-only scores are never culled — the judge hasn't spoken
        assert db.get_listing(unjudged).status == "new"
        # user-marked listings are never touched
        assert db.get_listing(interested).status == "interested"
        # no training signal was fabricated
        assert not db.unprocessed_feedback()
    os.unlink(path)
    print("cull OK")


def test_board_health():
    path = _tmp_db()
    with Database(path) as db:
        db.add_company("greenhouse", "deadco", "DeadCo")
        assert not db.record_board_result("greenhouse", "deadco", ok=False)
        assert not db.record_board_result("greenhouse", "deadco", ok=False)
        # success resets the strike count
        assert not db.record_board_result("greenhouse", "deadco", ok=True)
        assert not db.record_board_result("greenhouse", "deadco", ok=False)
        assert not db.record_board_result("greenhouse", "deadco", ok=False)
        assert db.record_board_result("greenhouse", "deadco", ok=False)
        assert db.companies(ats="greenhouse") == []          # disabled
        rows = db.companies(ats="greenhouse", active_only=False)
        assert rows[0]["active"] == 0 and rows[0]["fail_count"] == 3
    os.unlink(path)
    print("board health OK")


def test_estimated_salary_tag_and_format():
    from jobscout.dashboard import _fmt_comp
    from jobscout.sources.adzuna import AdzunaAdapter
    os.environ["ADZUNA_APP_ID"] = "id"; os.environ["ADZUNA_APP_KEY"] = "key"

    class FakeHttp:
        def get_json(self, url, params=None, timeout=30.0):
            return {"results": [
                {"title": "Data Engineer", "redirect_url": "https://a.example/1",
                 "description": "x", "company": {"display_name": "A"},
                 "location": {"display_name": "Chicago"},
                 "salary_min": 161356.0, "salary_max": 161356.0,
                 "salary_is_predicted": "1"},
                {"title": "Data Engineer II", "redirect_url": "https://a.example/2",
                 "description": "x", "company": {"display_name": "B"},
                 "location": {"display_name": "Denver"},
                 "salary_min": 150000.0, "salary_max": 180000.0,
                 "salary_is_predicted": "0"},
            ]}

    from jobscout.sources.base import SearchQuery
    got = AdzunaAdapter(FakeHttp()).fetch(SearchQuery(terms=["data engineer"]))
    est, real = got[0], got[1]
    assert "salary-estimated" in est.tags
    assert "salary-estimated" not in real.tags
    assert _fmt_comp(est) == "~USD 161,356 – 161,356 (estimated)"
    assert _fmt_comp(real) == "USD 150,000 – 180,000"
    os.environ.pop("ADZUNA_APP_ID"); os.environ.pop("ADZUNA_APP_KEY")
    print("estimated salary OK")


def test_cli_wiring():
    from jobscout.cli import build_parser
    p = build_parser()
    a = p.parse_args(["run", "--source", "greenhouse", "--limit", "50"])
    assert a.func.__name__ == "cmd_run" and a.source == "greenhouse"
    a = p.parse_args(["profile", "expand"])
    assert a.action == "expand"
    a = p.parse_args(["judge", "--all", "--keep-low"])
    assert a.keep_low and a.all
    print("cli wiring OK")


def test_cover_letter_plumbing():
    from jobscout.autofill import draft_cover_letter

    class FakeLLM:
        def chat_json(self, prompt, schema, temperature=0.2):
            assert "Dear Acme team," in prompt
            assert "never invent" in prompt
            return {"text": "Dear Acme team,\nI build pipelines.\nChance"}

    p = Profile(name="Chance", narrative="data engineer")
    text = draft_cover_letter(FakeLLM(), p, L())
    assert text.startswith("Dear Acme team,")

    # handwritten template: minimal-edit instructions + the template and
    # the posting's requirements are all in the prompt
    class TemplateLLM:
        def chat_json(self, prompt, schema, temperature=0.2):
            assert "SMALLEST possible edits" in prompt
            assert "My hand-written letter body." in prompt
            assert "not read as auto-generated" in prompt
            assert "mind its stated requirements" in prompt
            return {"text": "My hand-written letter body, now for Acme."}

    text = draft_cover_letter(TemplateLLM(), p, L(),
                              template="My hand-written letter body.")
    assert "now for Acme" in text
    print("cover letter plumbing OK")


def test_jobspy_circuit_breaker():
    """An exception benches a site for the whole run instead of re-hitting
    it per search term — repeat requests against a 403 escalate blocks.
    Empty responses get EMPTY_BENCH_AFTER consecutive tries of grace (a
    niche term legitimately returning nothing must not cost the run's
    whole coverage of that site)."""
    import sys
    import types
    from jobscout.sources import jobspy_source
    from jobscout.sources.base import SearchQuery

    calls = []

    class FakeDF:
        def __init__(self, rows):
            self._rows = rows

        def to_dict(self, kind):
            return self._rows

    def fake_scrape(site_name, search_term, **kw):
        site = site_name[0]
        calls.append((site, search_term))
        if site == "zip_recruiter":
            raise RuntimeError("403 forbidden aa")
        if site == "linkedin":
            return FakeDF([])
        return FakeDF([{"job_url": f"https://{site}.example/{search_term}",
                        "title": "Data Engineer", "company": "A",
                        "location": "US", "site": site}])

    fake_mod = types.ModuleType("jobspy")
    fake_mod.scrape_jobs = fake_scrape
    old_mod = sys.modules.get("jobspy")
    sys.modules["jobspy"] = fake_mod
    old_pause = jobspy_source.PAUSE_BETWEEN_CALLS
    jobspy_source.PAUSE_BETWEEN_CALLS = 0
    try:
        adapter = jobspy_source.JobSpyAdapter()
        got = adapter.fetch(SearchQuery(
            terms=["data engineer", "platform engineer", "etl developer"]))
        per_site = {}
        for site, _ in calls:
            per_site[site] = per_site.get(site, 0) + 1
        assert per_site["zip_recruiter"] == 1     # benched after the 403
        # benched after EMPTY_BENCH_AFTER consecutive empties, not the first
        assert per_site["linkedin"] == jobspy_source.EMPTY_BENCH_AFTER
        assert per_site["indeed"] == 3            # healthy sites: per term
        assert per_site["google"] == 3
        assert len(got) == 6                      # indeed+google × 3 terms
    finally:
        jobspy_source.PAUSE_BETWEEN_CALLS = old_pause
        if old_mod is not None:
            sys.modules["jobspy"] = old_mod
        else:
            del sys.modules["jobspy"]
    print("jobspy circuit breaker OK")


def test_source_unavailable_skip_and_optin():
    """A source that can't run (missing creds/deps) is skipped cleanly,
    not crashed; opt-in sources are excluded from a default collect but
    run when named explicitly."""
    from jobscout import collect as collect_mod
    from jobscout.sources.base import SourceAdapter, SourceUnavailable
    from jobscout.models import Profile

    class NoCreds(SourceAdapter):
        name = "nocreds"
        def fetch(self, query, companies=()):
            raise SourceUnavailable("no api key")

    class Expensive(SourceAdapter):
        name = "expensive"
        opt_in = True
        def fetch(self, query, companies=()):
            return []

    path = _tmp_db()
    with Database(path) as db:
        db.save_profile(Profile(search_terms=["data engineer"]))
        orig = dict(collect_mod.ADAPTERS)
        collect_mod.ADAPTERS.clear()
        collect_mod.ADAPTERS.update({"nocreds": NoCreds,
                                     "expensive": Expensive})
        try:
            # default collect: opt-in 'expensive' excluded, 'nocreds' runs
            # and is skipped cleanly (no exception escapes)
            rep = collect_mod.run_collect(db, db.load_profile())
            names = {r.source for r in rep.results}
            assert names == {"nocreds"}          # expensive excluded
            nc = next(r for r in rep.results if r.source == "nocreds")
            assert nc.error.startswith("skipped:")
            # explicit --source runs the opt-in one
            rep2 = collect_mod.run_collect(db, db.load_profile(),
                                           sources=["expensive"])
            assert {r.source for r in rep2.results} == {"expensive"}
        finally:
            collect_mod.ADAPTERS.clear()
            collect_mod.ADAPTERS.update(orig)
    os.unlink(path)
    print("source unavailable skip + opt-in OK")


def test_jobspy_nan_rows():
    """Regression: pandas NaN floats in missing cells must not leak into
    Listings (NaN is truthy, so `x or ''` was passing floats through and
    crashing normalize_listing downstream — killing whole 500-row runs)."""
    from jobscout.sources.jobspy_source import JobSpyAdapter
    from jobscout.normalize import normalize_listing
    nan = float("nan")
    rows = [{
        "job_url": "https://indeed.example/1", "title": "Data Engineer",
        "company": "Acme",
        # every optional text field missing → NaN from pandas
        "description": nan, "location": nan, "job_type": nan,
        "company_industry": nan, "currency": nan, "interval": nan,
        "date_posted": nan, "job_url_direct": nan, "site": "indeed",
        "min_amount": nan, "max_amount": nan, "is_remote": nan,
    }]
    listings = JobSpyAdapter.__new__(JobSpyAdapter)._to_listings(rows, set())
    assert len(listings) == 1
    l = listings[0]
    assert l.description == "" and l.location == "" and l.tags == []
    assert l.salary_min is None and l.posted_at is None
    assert isinstance(l.description, str)
    # the real test: it must survive normalization without throwing
    normalize_listing(l)
    print("jobspy NaN rows OK")


def test_dashboard_filters_search_pagination():
    from jobscout.dashboard import DashboardServer, PAGE_SIZE
    path = _tmp_db()
    db = Database(path)
    # 35 inbox rows → 2 pages; varied attributes for filtering
    for i in range(35):
        lid, _ = db.upsert_listing(L(
            url=f"https://x.example/{i}",
            company=f"Co{i}",
            title="Data Engineer" if i % 2 == 0 else "Platform Engineer",
            arrangement="remote" if i % 3 == 0 else "unknown",
            source="greenhouse" if i < 20 else "adzuna",
            description="kafka streaming" if i == 7 else "warehouse work"))
        db.update_score(lid, 0.9 - i * 0.01, {"title": 0.9}, "")

    server = DashboardServer(db, port=0)
    base = f"http://127.0.0.1:{server.server_address[1]}"
    threading.Thread(target=server.serve_forever, daemon=True).start()

    def get(qs):
        with urllib.request.urlopen(base + qs) as r:
            return r.read().decode()

    try:
        page = get("/?show=inbox")
        assert "page 1 / 2" in page
        assert page.count('class="card"') == PAGE_SIZE
        page2 = get("/?show=inbox&page=2")
        assert page2.count('class="card"') == 5

        # search hits description text
        page = get("/?show=inbox&q=kafka")
        assert "Co7" in page and "1 match filters" in page

        # arrangement filter
        page = get("/?show=inbox&arr=remote")
        assert "12 match filters" in page

        # source filter
        page = get("/?show=inbox&src=adzuna")
        assert "15 match filters" in page

        # min score
        page = get("/?show=inbox&min_score=0.8")
        assert "11 match filters" in page

        # combined + pagination link preserves filters
        page = get("/?show=inbox&q=" + quote("data engineer"))
        assert "18 match filters" in page

        # score breakdown + description preview render without clicks
        assert 'class="breakdown"' in page
        assert 'class="desc-preview"' in page
    finally:
        server.shutdown(); server.server_close(); db.close()
        os.unlink(path)
    print("dashboard filters OK")


def test_relabel_no_fetch():
    from jobscout.cli import main
    path = _tmp_db()
    with Database(path) as db:
        db.save_profile(Profile(name="T", arrangements=["remote"]))
        # description carries the answer
        rem, _ = db.upsert_listing(L(
            url="https://x.example/rem", arrangement="unknown",
            description="This position is remote within the US."))
        # tags carry it
        hyb, _ = db.upsert_listing(L(
            url="https://x.example/hyb", arrangement="unknown",
            tags=["Hybrid"]))
        # nothing anywhere → assumed onsite → filtered for remote-only
        silent, _ = db.upsert_listing(L(
            url="https://x.example/silent", arrangement="unknown"))
        # already-labeled listings are not touched
        keep, _ = db.upsert_listing(L(
            url="https://x.example/keep", arrangement="remote"))

    assert main(["--db", path, "relabel", "--no-fetch"]) == 0
    with Database(path) as db:
        assert db.get_listing(rem).arrangement == "remote"
        assert db.get_listing(rem).status == "new"
        assert db.get_listing(hyb).arrangement == "hybrid"
        assert db.get_listing(hyb).status == "hidden"      # remote-only
        got = db.get_listing(silent)
        assert got.arrangement == "onsite"
        assert "assumed-onsite" in got.tags
        assert got.status == "hidden"
        assert db.get_listing(keep).arrangement == "remote"
    os.unlink(path)
    print("relabel no-fetch OK")


def test_page_pill_scan():
    try:
        import playwright  # noqa: F401
    except ImportError:
        print("page pill scan SKIPPED (playwright not installed)")
        return
    from pathlib import Path
    from jobscout.autofill import scan_pages_for_arrangement
    tmp = Path(tempfile.mkdtemp())
    (tmp / "remote.html").write_text(
        "<html><body><h1>Data Engineer</h1>"
        "<span class='chip'>Full-Time</span><span class='chip'>Remote</span>"
        "<p>Our large office campus is in Austin where many teams sit "
        "on site every day.</p></body></html>", encoding="utf-8")
    (tmp / "onsite.html").write_text(
        "<html><body><li>On-Site</li><li>Full-Time</li></body></html>",
        encoding="utf-8")
    (tmp / "nopills.html").write_text(
        "<html><body><p>A long paragraph about the role with no chips "
        "at all, mentioning remote collaboration in passing.</p>"
        "</body></html>", encoding="utf-8")
    got = scan_pages_for_arrangement({
        1: (tmp / "remote.html").as_uri(),
        2: (tmp / "onsite.html").as_uri(),
        3: (tmp / "nopills.html").as_uri(),
    })
    # pills win; prose (even the on-site sentence on page 1) is ignored
    assert got[1] == "remote"
    assert got[2] == "onsite"
    assert got[3] == "unknown"
    print("page pill scan OK")


test_cull()
test_relabel_no_fetch()
test_page_pill_scan()
test_board_health()
test_estimated_salary_tag_and_format()
test_cli_wiring()
test_cover_letter_plumbing()
test_jobspy_circuit_breaker()
test_jobspy_nan_rows()
test_source_unavailable_skip_and_optin()
test_dashboard_filters_search_pagination()
print("ALL POLISH TESTS PASSED")
