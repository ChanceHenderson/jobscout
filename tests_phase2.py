"""Non-interactive smoke tests for phase 2: adapters against canned JSON
(no network), company registry, collect pipeline. Same plain-script style
as tests_phase1."""
import os
import tempfile

from jobscout.db import Database
from jobscout.models import Profile
from jobscout.sources.base import (SearchQuery, detect_arrangement,
                                   strip_html, title_matches)
from jobscout.sources.greenhouse import GreenhouseAdapter
from jobscout.sources.lever import LeverAdapter
from jobscout.sources.ashby import AshbyAdapter
from jobscout.sources.smartrecruiters import SmartRecruitersAdapter
from jobscout.sources.adzuna import AdzunaAdapter


class FakeHttp:
    """PoliteSession stand-in: returns canned JSON keyed by URL substring."""
    def __init__(self, responses):
        self.responses = responses
        self.calls = []

    def get_json(self, url, params=None, timeout=30.0):
        self.calls.append((url, params))
        for key, value in self.responses.items():
            if key in url:
                return value
        return None

    def get_json_status(self, url, params=None, timeout=30.0, headers=None):
        data = self.get_json(url, params, timeout)
        return data, (200 if data is not None else 404)


QUERY = SearchQuery(terms=["data engineer"], locations=["US"])
COMPANIES = [{"ats": "x", "slug": "acme", "name": "Acme", "active": 1}]


def test_helpers():
    assert strip_html("&lt;p&gt;Hello &amp;amp; goodbye&lt;/p&gt;") == "Hello & goodbye"
    assert strip_html("<ul><li>One</li><li>Two</li></ul>") == "One\nTwo"
    assert title_matches("Senior Data Engineer", ["data engineer"])
    assert not title_matches("Account Executive", ["data engineer"])
    assert title_matches("Anything", [])  # empty terms accept all
    assert detect_arrangement("Remote - US", "") == "remote"
    assert detect_arrangement("NYC (Hybrid)", "") == "hybrid"
    assert detect_arrangement("On-site, Austin TX", "") == "onsite"
    assert detect_arrangement("Chicago, IL", "") == "unknown"
    print("helpers OK")


def test_dedupe_terms():
    from jobscout.sources.base import dedupe_terms
    # word-order duplicates collapse to the first spelling
    assert dedupe_terms(["test automation engineer",
                         "automation test engineer"]) \
        == ["test automation engineer"]
    # light stemming: 'testing' == 'test'
    assert dedupe_terms(["test automation engineer",
                         "automation testing engineer"]) \
        == ["test automation engineer"]
    # a strictly-narrower superset term is redundant (AND semantics)
    assert dedupe_terms(["SDET", "Sr. SDET"]) == ["SDET"]
    assert dedupe_terms(["software test automation engineer",
                         "test automation engineer"]) \
        == ["test automation engineer"]
    # unrelated terms all survive, order preserved
    assert dedupe_terms(["QA Lead", "Automation Lead", "QA Engineer"]) \
        == ["QA Lead", "Automation Lead", "QA Engineer"]
    assert dedupe_terms(["", "  ", "SDET"]) == ["SDET"]
    print("dedupe_terms OK")


def test_from_profile_unions_titles():
    """search_terms alone used to shadow target_titles, so a board job
    titled plain 'QA Engineer' was never matched. from_profile now feeds
    the deduped union to every adapter."""
    q = SearchQuery.from_profile(Profile(
        search_terms=["test automation engineer"],
        target_titles=["QA Engineer", "Automation Test Engineer"],
        arrangements=["remote"], locations=["US"]))
    assert q.terms == ["test automation engineer", "QA Engineer"]
    assert title_matches("Senior QA Engineer", q.terms)
    assert q.remote_only is True
    q2 = SearchQuery.from_profile(Profile(
        search_terms=["x"], arrangements=["remote", "hybrid"]))
    assert q2.remote_ok and not q2.remote_only
    print("from_profile union OK")


def test_greenhouse():
    # greenhouse now fetches board JSON via a thread pool with its own
    # session, so inject canned data by overriding _board_json (per slug)
    boards = {"acme": {"jobs": [
        {"title": "Staff Data Engineer", "absolute_url": "https://boards.greenhouse.io/acme/jobs/1",
         "location": {"name": "Remote - US"}, "updated_at": "2026-07-01",
         "departments": [{"name": "Data Platform"}],
         "offices": [{"name": "Remote"}],
         "metadata": [{"value": "Full-Time"}],
         "content": "&lt;p&gt;Build &amp;amp; run pipelines&lt;/p&gt;"},
        {"title": "Account Executive", "absolute_url": "https://boards.greenhouse.io/acme/jobs/2",
         "location": {"name": "NYC"}, "content": "sell"},
    ]}}
    adapter = GreenhouseAdapter(FakeHttp({}))
    adapter._new_session = lambda: None
    adapter._board_json = lambda session, slug: (
        (boards[slug], 200) if slug in boards else (None, 404))
    got = adapter.fetch(QUERY, COMPANIES)
    assert len(got) == 1, "title filter should drop the AE role"
    l = got[0]
    assert l.company == "Acme" and l.source == "greenhouse"
    assert l.description == "Build & run pipelines"
    assert l.arrangement == "remote"
    assert l.tags == ["Data Platform", "Remote", "Full-Time"]
    # board_urls populated for closed-detection, as before
    assert "acme" in adapter.board_urls and len(adapter.board_urls["acme"]) == 2
    print("greenhouse OK")


def test_greenhouse_parallel_completeness():
    """Concurrency must not drop results: every matching job from every
    reachable board is collected (order may differ); 404s flag dead."""
    def board(slug, n):
        return {"jobs": [
            {"title": f"Data Engineer {slug}{k}",
             "absolute_url": f"https://boards.greenhouse.io/{slug}/jobs/{k}",
             "location": {"name": "Remote"}, "content": "x"}
            for k in range(n)]}
    live = {f"co{i}": board(f"co{i}", i % 4 + 1) for i in range(40)}
    dead = {f"dead{i}" for i in range(15)}
    companies = ([{"slug": s} for s in live] +
                 [{"slug": s} for s in dead])

    adapter = GreenhouseAdapter(FakeHttp({}))
    adapter.workers = 12
    adapter._new_session = lambda: None        # unused by the fake probe
    adapter._board_json = lambda session, slug: (
        (live[slug], 200) if slug in live else (None, 404))
    got = adapter.fetch(SearchQuery(terms=["data engineer"]), companies)

    # exactly the union of every board's jobs, nothing lost or duplicated
    expected_urls = {j["absolute_url"]
                     for b in live.values() for j in b["jobs"]}
    assert {l.url for l in got} == expected_urls
    assert len(got) == sum(len(b["jobs"]) for b in live.values())
    # board_urls for all live boards; dead ones flagged for disable
    assert set(adapter.board_urls) == set(live)
    assert adapter.dead_boards == dead
    print("greenhouse parallel completeness OK")


def _board_adapter(cls, boards):
    """Adapter with canned per-slug board JSON injected at the thread-pool
    seam (same pattern as the greenhouse tests): boards maps slug ->
    (data, status)."""
    adapter = cls(FakeHttp({}))
    adapter._new_session = lambda: None
    adapter._board_json = lambda session, slug: boards.get(slug, (None, 404))
    return adapter


def test_lever():
    adapter = _board_adapter(LeverAdapter, {"acme": ([
        {"text": "Data Engineer II", "hostedUrl": "https://jobs.lever.co/acme/abc",
         "categories": {"location": "Austin, TX", "commitment": "Full-Time",
                        "team": "Data"}, "workplaceType": "hybrid",
         "descriptionPlain": "Do data things.", "createdAt": 1751328000000,
         "salaryRange": {"min": 150000, "max": 180000, "currency": "USD",
                          "interval": "per-year-salary"}},
    ], 200)})
    got = adapter.fetch(QUERY, COMPANIES)
    assert len(got) == 1
    l = got[0]
    assert l.arrangement == "hybrid"
    assert l.tags == ["Full-Time", "Data", "hybrid"]
    assert l.salary_min == 150000 and l.salary_max == 180000
    assert l.posted_at and l.posted_at.startswith("2025-06-30") or l.posted_at.startswith("2025-07-01")
    print("lever OK")


def test_lever_hourly_annualized():
    adapter = _board_adapter(LeverAdapter, {"acme": ([
        {"text": "Data Engineer (Contract)", "hostedUrl": "https://jobs.lever.co/acme/h1",
         "categories": {}, "descriptionPlain": "",
         "salaryRange": {"min": 75, "max": 90, "currency": "USD",
                          "interval": "hourly"}},
    ], 200)})
    l = adapter.fetch(QUERY, COMPANIES)[0]
    assert l.salary_min == 75 * 2080 and l.salary_max == 90 * 2080
    assert "75-90" in l.salary_raw  # original figures preserved
    print("lever hourly OK")


def test_ashby():
    adapter = _board_adapter(AshbyAdapter, {"acme": ({"jobs": [
        {"title": "Senior Data Engineer", "jobUrl": "https://jobs.ashbyhq.com/acme/1",
         "location": "San Francisco", "isRemote": True, "isListed": True,
         "department": "Engineering", "employmentType": "FullTime",
         "descriptionHtml": "<p>ETL at scale</p>",
         "compensationTierSummary": "$170K – $210K",
         "publishedAt": "2026-07-02T00:00:00Z"},
        {"title": "Data Engineer (unlisted)", "jobUrl": "https://jobs.ashbyhq.com/acme/2",
         "isListed": False, "descriptionHtml": ""},
    ]}, 200)})
    got = adapter.fetch(QUERY, COMPANIES)
    assert len(got) == 1, "unlisted jobs skipped"
    l = got[0]
    assert l.arrangement == "remote"
    assert l.description == "ETL at scale"
    assert "170K" in l.salary_raw
    assert l.tags == ["Engineering", "FullTime", "Remote"]
    print("ashby OK")


def test_smartrecruiters():
    # crawls run through a dedicated session now, so canned JSON is
    # injected at the _session_json seam (checked most-specific first)
    responses = {
        "/postings/99": {"jobAd": {"sections": {
            "jobDescription": {"text": "<p>Pipelines &amp; warehouses</p>"},
            "qualifications": {"text": "<p>5 years SQL</p>"}}}},
        "/postings": {"totalFound": 2, "content": [
            {"id": "99", "name": "Lead Data Engineer",
             "location": {"city": "Denver", "region": "CO", "country": "us",
                          "remote": False},
             "typeOfEmployment": {"label": "Full-time"},
             "experienceLevel": {"label": "Senior"},
             "releasedDate": "2026-07-03T00:00:00Z"},
            {"id": "98", "name": "Recruiter",
             "location": {"city": "Denver"}},
        ]},
    }
    calls = []

    def fake_session_json(session, url, params=None):
        calls.append((url, params))
        for key, value in responses.items():
            if key in url:
                return value, 200
        return None, 404

    adapter = SmartRecruitersAdapter(FakeHttp({}))
    adapter._new_session = lambda: None
    adapter._session_json = fake_session_json
    got = adapter.fetch(QUERY, COMPANIES)
    assert len(got) == 1
    l = got[0]
    assert "Pipelines & warehouses" in l.description and "5 years SQL" in l.description
    assert l.url == "https://jobs.smartrecruiters.com/acme/99"
    assert l.tags == ["Full-time", "Senior"]
    # detail fetched only for the matching posting: 1 list + 1 detail call
    assert len(calls) == 2
    print("smartrecruiters OK")


def test_config_secrets():
    import json as _json
    from jobscout.config import get_secret
    fd, path = tempfile.mkstemp(suffix=".json"); os.close(fd)
    try:
        with open(path, "w", encoding="utf-8") as f:
            _json.dump({"adzuna": {"app_id": "from-file"}}, f)
        os.environ["JOBSCOUT_SECRETS"] = path
        os.environ.pop("ADZUNA_APP_ID", None)
        assert get_secret("adzuna", "app_id", "ADZUNA_APP_ID") == "from-file"
        # env var wins over the file
        os.environ["ADZUNA_APP_ID"] = "from-env"
        assert get_secret("adzuna", "app_id", "ADZUNA_APP_ID") == "from-env"
        # default when neither has it
        os.environ.pop("ADZUNA_APP_ID")
        assert get_secret("adzuna", "country", "ADZUNA_COUNTRY", "us") == "us"
    finally:
        os.environ.pop("JOBSCOUT_SECRETS", None)
        os.unlink(path)
    print("config secrets OK")


def test_adzuna():
    os.environ["ADZUNA_APP_ID"] = "id"
    os.environ["ADZUNA_APP_KEY"] = "key"
    http = FakeHttp({"api.adzuna.com/v1/api/jobs/us/search/1": {"results": [
        {"title": "Data Engineer", "redirect_url": "https://adzuna.example/j/5",
         "description": "Great <strong>role</strong>",
         "company": {"display_name": "Acme"},
         "category": {"label": "IT Jobs"},
         "contract_type": "permanent", "contract_time": "full_time",
         "location": {"display_name": "Chicago, IL"},
         "salary_min": 140000.0, "salary_max": 160000.0,
         "created": "2026-07-04T00:00:00Z"},
    ]}})
    adapter = AdzunaAdapter(http)
    got = adapter.fetch(QUERY, ())
    assert len(got) == 1
    # no age window on the query → no max_days_old param sent
    assert "max_days_old" not in http.calls[0][1]
    l = got[0]
    assert l.salary_min == 140000 and l.company == "Acme"
    assert "<strong>" not in l.description
    assert l.tags == ["IT Jobs", "permanent", "full-time"]

    # a profile age window flows through as Adzuna's max_days_old
    http2 = FakeHttp(http.responses)
    AdzunaAdapter(http2).fetch(
        SearchQuery(terms=["data engineer"], max_age_days=1), ())
    assert http2.calls[0][1]["max_days_old"] == 1

    # missing creds must raise (collect() records it as a source error);
    # point the secrets file somewhere empty so real local creds don't leak in
    os.environ.pop("ADZUNA_APP_ID"); os.environ.pop("ADZUNA_APP_KEY")
    os.environ["JOBSCOUT_SECRETS"] = os.path.join(tempfile.gettempdir(), "nope.json")
    try:
        AdzunaAdapter(http).fetch(QUERY, ())
        raise AssertionError("expected RuntimeError for missing creds")
    except RuntimeError:
        pass
    finally:
        os.environ.pop("JOBSCOUT_SECRETS", None)
    print("adzuna OK")


def test_collect_pipeline():
    from jobscout import collect as collect_mod
    from jobscout.models import Listing
    from jobscout.sources.base import SourceAdapter

    class FakeAdapter(SourceAdapter):
        name = "fake"
        def fetch(self, query, companies=()):
            return [Listing(company="Acme", title="Data Engineer",
                            description="x", url="https://x.example/1",
                            source="fake")]

    class BoomAdapter(SourceAdapter):
        name = "boom"
        def fetch(self, query, companies=()):
            raise RuntimeError("site blocked us")

    fd, path = tempfile.mkstemp(suffix=".db"); os.close(fd); os.unlink(path)
    original = dict(collect_mod.ADAPTERS)
    collect_mod.ADAPTERS.clear()
    collect_mod.ADAPTERS.update({"fake": FakeAdapter, "boom": BoomAdapter})
    try:
        with Database(path) as db:
            profile = Profile(search_terms=["data engineer"])
            report = collect_mod.run_collect(db, profile)
            by_name = {r.source: r for r in report.results}
            assert by_name["fake"].inserted == 1 and not by_name["fake"].error
            assert "site blocked us" in by_name["boom"].error
            # second run skips via the seen cache instead of duplicating
            report2 = collect_mod.run_collect(db, profile, sources=["fake"])
            assert report2.results[0].inserted == 0
            assert report2.results[0].seen == 1
            assert len(db.all_listings()) == 1
            # runs table recorded all three runs
            runs = db.conn.execute("SELECT * FROM runs").fetchall()
            assert len(runs) == 3
            # company registry
            assert db.add_company("greenhouse", "acme", "Acme")
            assert not db.add_company("greenhouse", "acme")  # duplicate
            assert db.companies(ats="greenhouse")[0]["slug"] == "acme"
            db.set_company_active("greenhouse", "acme", False)
            assert db.companies(ats="greenhouse") == []
    finally:
        collect_mod.ADAPTERS.clear()
        collect_mod.ADAPTERS.update(original)
        os.unlink(path)
    print("collect pipeline OK")


test_helpers()
test_greenhouse()
test_greenhouse_parallel_completeness()
test_lever()
test_lever_hourly_annualized()
test_ashby()
test_smartrecruiters()
test_config_secrets()
test_adzuna()
test_collect_pipeline()
print("ALL PHASE 2 TESTS PASSED")
