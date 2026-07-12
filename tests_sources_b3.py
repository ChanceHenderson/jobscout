"""Tests for the B3 source adapters (USAJobs, Hacker News Who's Hiring)
against canned API payloads — no network, no live Ollama."""
import os

from jobscout.sources.base import SearchQuery
from jobscout.sources.hackernews import HackerNewsAdapter
from jobscout.sources.usajobs import USAJobsAdapter

QUERY = SearchQuery(terms=["data engineer"], remote_ok=True)


class FakeHttp:
    def __init__(self, responses):
        self.responses = responses
        self.calls = []

    def get_json(self, url, params=None, timeout=30.0, headers=None):
        self.calls.append((url, params, headers))
        for key, val in self.responses.items():
            if key in url:
                return val
        return None


USAJOBS_RESP = {"SearchResult": {"SearchResultItems": [
    {"MatchedObjectDescriptor": {
        "PositionTitle": "Data Engineer",
        "PositionURI": "https://www.usajobs.gov/job/1",
        "OrganizationName": "Department of Energy",
        "PositionLocationDisplay": "Remote, US",
        "RemoteIndicator": True,
        "PositionRemuneration": [{"MinimumRange": "120000",
                                  "MaximumRange": "150000",
                                  "RateIntervalCode": "PA"}],
        "PositionSchedule": [{"Name": "Full-Time"}],
        "QualificationSummary": "Build federal data pipelines.",
        "PublicationStartDate": "2026-07-01",
        "UserArea": {"Details": {"JobSummary": "<p>Great role</p>",
                                 "MajorDuties": ["Own ETL", "Mentor"]}},
    }},
]}}


def test_usajobs():
    os.environ["USAJOBS_EMAIL"] = "me@example.com"
    os.environ["USAJOBS_API_KEY"] = "key123"
    http = FakeHttp({"data.usajobs.gov/api/search": USAJOBS_RESP})
    got = USAJobsAdapter(http).fetch(QUERY)
    assert len(got) == 1
    l = got[0]
    assert l.company == "Department of Energy"
    assert l.title == "Data Engineer"
    assert l.arrangement == "remote"
    assert l.salary_min == 120000 and l.salary_max == 150000
    assert "Full-Time" in l.tags
    assert "Own ETL" in l.description
    # auth headers were sent
    assert http.calls[0][2]["Authorization-Key"] == "key123"
    assert http.calls[0][2]["User-Agent"] == "me@example.com"
    # remote filter requested
    assert http.calls[0][1]["RemoteIndicator"] == "True"

    # missing creds → clear error (collect records it, others proceed)
    os.environ.pop("USAJOBS_EMAIL"); os.environ.pop("USAJOBS_API_KEY")
    os.environ["JOBSCOUT_SECRETS"] = os.path.join(
        os.environ.get("TEMP", "/tmp"), "nope-usajobs.json")
    try:
        USAJobsAdapter(http).fetch(QUERY)
        raise AssertionError("expected RuntimeError")
    except RuntimeError:
        pass
    finally:
        os.environ.pop("JOBSCOUT_SECRETS", None)
    print("usajobs OK")


HN_SEARCH = {"hits": [{"objectID": "42"}]}
HN_THREAD = {"children": [
    {"id": 101, "created_at": "2026-07-01T00:00:00Z",
     "text": "Acme Corp | Senior Data Engineer | Remote (US) | $180k-$220k. "
             "We build data pipelines. Apply: https://acme.example/apply"},
    {"id": 102, "created_at": "2026-07-01T00:00:00Z",
     "text": "SomeStartup | Frontend Designer | NYC onsite. Make things pretty."},
    {"id": 103, "created_at": "2026-07-01T00:00:00Z",
     "text": "short"},   # too short, skipped before LLM
]}


class FakeLLM:
    """Parses the fixture posts deterministically."""
    def available(self):
        return True

    def chat_json(self, prompt, schema, temperature=0.2):
        if "Acme Corp" in prompt:
            return {"is_job_post": True, "company": "Acme Corp",
                    "title": "Senior Data Engineer", "location": "US",
                    "remote": True, "salary": "$180k-$220k",
                    "apply_url": "https://acme.example/apply"}
        return {"is_job_post": True, "company": "SomeStartup",
                "title": "Frontend Designer", "location": "NYC",
                "remote": False, "salary": "", "apply_url": ""}


def test_hackernews():
    http = FakeHttp({"search_by_date": HN_SEARCH,
                     "items/42": HN_THREAD})
    # term filter: only the "data engineer" post survives pre-filtering,
    # so the LLM is only asked about it
    got = HackerNewsAdapter(http, client=FakeLLM()).fetch(QUERY)
    assert len(got) == 1
    l = got[0]
    assert l.company == "Acme Corp"
    assert l.title == "Senior Data Engineer"
    assert l.arrangement == "remote"
    assert l.url == "https://acme.example/apply"
    assert l.tags == ["Hacker News Who's Hiring"]

    # no search terms → both real posts parsed; short one still skipped
    got2 = HackerNewsAdapter(http, client=FakeLLM()).fetch(
        SearchQuery(terms=[]))
    assert len(got2) == 2

    # LLM unavailable → clean RuntimeError (graceful in collect)
    class DownLLM:
        def available(self):
            return False
    try:
        HackerNewsAdapter(http, client=DownLLM()).fetch(QUERY)
        raise AssertionError("expected RuntimeError")
    except RuntimeError:
        pass
    print("hackernews OK")


test_usajobs()
test_hackernews()
print("ALL B3 SOURCE TESTS PASSED")
