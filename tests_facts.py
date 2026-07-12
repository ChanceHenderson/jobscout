"""Tests for company trustworthiness facts: Wikidata parsing, LLM
fallback merging, caching, the enrich pass, and display plumbing. All
offline (canned Wikidata payloads, fake LLM)."""
import os
import tempfile

from jobscout.companyinfo import (enrich_company, enrich_missing,
                                  facts_line, fetch_wikidata)
from jobscout.db import Database
from jobscout.models import Listing


def _tmp_db():
    fd, path = tempfile.mkstemp(suffix=".db"); os.close(fd); os.unlink(path)
    return path


WD_SEARCH = {"search": [
    {"id": "Q999", "label": "Acme River", "description": "river in Peru"},
    {"id": "Q123", "label": "Acme Corp",
     "description": "American software company"},
]}
WD_ENTITY = {"entities": {"Q123": {"claims": {
    "P571": [{"mainsnak": {"datavalue": {"value":
        {"time": "+2012-03-00T00:00:00Z"}}}}],
    "P1128": [
        {"mainsnak": {"datavalue": {"value": {"amount": "+1500"}}},
         "qualifiers": {"P585": [{"datavalue": {"value":
             {"time": "+2020-00-00T00:00:00Z"}}}]}},
        {"mainsnak": {"datavalue": {"value": {"amount": "+2300"}}},
         "qualifiers": {"P585": [{"datavalue": {"value":
             {"time": "+2024-00-00T00:00:00Z"}}}]}},
    ],
}}}}


class FakeHttp:
    def __init__(self, search=WD_SEARCH, entity=WD_ENTITY):
        self.search, self.entity = search, entity
        self.calls = 0

    def get_json(self, url, params=None, timeout=30.0):
        self.calls += 1
        if params.get("action") == "wbsearchentities":
            return self.search
        return self.entity


class FakeLLM:
    def __init__(self, out):
        self.out = out

    def chat_json(self, prompt, schema, temperature=0.2):
        return self.out


def test_fetch_wikidata():
    facts = fetch_wikidata(FakeHttp(), "Acme")
    # the river is skipped; the company hit is used
    assert facts["display_name"] == "Acme Corp"
    assert facts["founded"] == "2012"
    assert facts["employees"] == 2300         # most recent count wins
    assert facts["employees_asof"] == "2024"
    assert fetch_wikidata(FakeHttp(search={"search": []}), "Nobody") is None
    print("fetch_wikidata OK")


def test_enrich_merge_and_cache():
    path = _tmp_db()
    with Database(path) as db:
        llm = FakeLLM({"known": True, "founded": "2011", "employees": 9999,
                       "notes": "Two rounds of layoffs in 2024."})
        http = FakeHttp()
        facts = enrich_company(db, "Acme Corp", http, llm)
        # wikidata numbers win; LLM contributes only the notes
        assert facts["founded"] == "2012"
        assert facts["employees"] == 2300
        assert facts["source"] == "wikidata+llm"
        assert facts["notes"].startswith("[unverified, LLM training data]")
        assert "layoffs" in facts["notes"]

        # second call is a pure cache hit — no HTTP
        before = http.calls
        again = enrich_company(db, "ACME Corp, Inc.", http, llm)
        assert http.calls == before
        assert again["employees"] == 2300

        # unknown company with unknowing LLM → negative-cached
        facts2 = enrich_company(
            db, "Totally Unknown LLC", FakeHttp(search={"search": []}),
            FakeLLM({"known": False, "founded": "", "employees": 0,
                     "notes": ""}))
        assert facts2["source"] == "none"
        assert facts_line(facts2) == ""

        # LLM-only path (startup not in wikidata)
        facts3 = enrich_company(
            db, "TinyStartup", FakeHttp(search={"search": []}),
            FakeLLM({"known": True, "founded": "2022", "employees": 40,
                     "notes": ""}))
        assert facts3["source"] == "llm" and facts3["founded"] == "2022"
    os.unlink(path)
    print("enrich merge/cache OK")


def test_enrich_missing_pass():
    path = _tmp_db()
    with Database(path) as db:
        for i, (co, status) in enumerate([("Acme", "new"),
                                          ("Acme Inc", "presented"),
                                          ("Hidden Co", "hidden")]):
            lid, _ = db.upsert_listing(Listing(
                company=co, title="T", description="d",
                url=f"https://x.example/{i}", source="s"))
            db.set_status(lid, status)
        import jobscout.companyinfo as ci
        orig = ci.fetch_wikidata
        looked: list[str] = []
        ci.fetch_wikidata = lambda http, name: (
            looked.append(name) or {"display_name": name, "founded": "2012",
                                    "employees": 10, "employees_asof": "",
                                    "source": "wikidata", "notes": ""})
        try:
            report = enrich_missing(db, client=None)
            # Acme + Acme Inc normalize identically → one lookup;
            # hidden listings aren't in the active pipeline
            assert report.looked_up == 1 and report.with_facts == 1
            assert looked in (["Acme"], ["Acme Inc"])
            report2 = enrich_missing(db, client=None)
            assert report2.looked_up == 0 and report2.cached == 1

            # a wikidata-only row gets exactly one LLM upgrade pass
            llm = FakeLLM({"known": True, "founded": "", "employees": 0,
                           "notes": "High churn reputation."})
            report3 = enrich_missing(db, client=llm)
            assert report3.looked_up == 1
            from jobscout.normalize import normalize_company
            got = db.get_company_facts(normalize_company("Acme"))
            assert got["source"] == "wikidata+llm"
            assert "churn" in got["notes"]
            assert got["founded"] == "2012"      # wikidata data kept
            # …and never again
            report4 = enrich_missing(db, client=llm)
            assert report4.looked_up == 0 and report4.cached == 1
        finally:
            ci.fetch_wikidata = orig
    os.unlink(path)
    print("enrich_missing OK")


def test_facts_line_and_judge_prompt():
    from jobscout.judge import build_prompt
    from jobscout.models import Profile
    facts = {"display_name": "Acme", "founded": "2012", "employees": 2300,
             "employees_asof": "2024", "source": "wikidata+llm",
             "notes": "[unverified, LLM training data] Layoffs in 2024."}
    assert facts_line(facts) == "~2,300 employees (2024) · founded 2012"
    listing = Listing(company="Acme", title="DE", description="d",
                      url="https://x.example/1", source="greenhouse")
    prompt = build_prompt(Profile(name="T"), listing, facts)
    assert "~2,300 employees (2024)" in prompt
    assert "Layoffs in 2024" in prompt
    # without facts the prompt stays clean
    assert "reputation note" not in build_prompt(Profile(name="T"), listing)
    print("facts line/judge prompt OK")


test_fetch_wikidata()
test_enrich_merge_and_cache()
test_enrich_missing_pass()
test_facts_line_and_judge_prompt()
print("ALL FACTS TESTS PASSED")
