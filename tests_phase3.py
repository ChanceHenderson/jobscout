"""Non-interactive tests for phase 3: salary parsing, company
normalization, arrangement refinement, cross-source dedup, and the
integrated collect pipeline. No network."""
import os
import tempfile

from jobscout.db import Database
from jobscout.dedup import DedupIndex, ingest, is_duplicate, source_priority
from jobscout.models import Listing, Profile
from jobscout.normalize import (hard_filter_reason, is_contract,
                                normalize_company, normalize_listing,
                                parse_salary, refine_arrangement)

DESC = ("We are hiring a data engineer to build and operate our warehouse, "
        "batch and streaming pipelines, and analytics tooling. You will work "
        "with Python, SQL, Spark, and Airflow across a modern data stack, "
        "partnering with analytics and ML teams to deliver reliable data.")


def L(**kw):
    base = dict(company="Acme", title="Data Engineer", description=DESC,
                url="https://x.example/1", source="greenhouse")
    base.update(kw)
    return Listing(**base)


def test_normalize_company():
    assert normalize_company("Acme, Inc.") == "acme"
    assert normalize_company("ACME Inc") == "acme"
    assert normalize_company("Acme Co, Inc.") == "acme"
    assert normalize_company("Stripe") == "stripe"
    # 'Company' as the whole name shouldn't vanish entirely… edge case:
    assert normalize_company("Big Data Ltd") == "big data"
    print("normalize_company OK")


def test_parse_salary():
    lo, hi, cur, raw = parse_salary("The range is $150,000 - $180,000 plus equity.")
    assert (lo, hi, cur) == (150000, 180000, "USD") and "$150,000" in raw

    lo, hi, cur, _ = parse_salary("Pay: $150k to $185K depending on level")
    assert (lo, hi) == (150000, 185000)

    lo, hi, _, _ = parse_salary("Compensation of $70 - $85 per hour, 40 hrs/week")
    assert (lo, hi) == (70 * 2080, 85 * 2080)

    lo, hi, cur, _ = parse_salary("£90,000 – £110,000 a year")
    assert (lo, hi, cur) == (90000, 110000, "GBP")

    lo, hi, _, _ = parse_salary("Mixed style range $150 - $180k for this role")
    assert (lo, hi) == (150000, 180000)

    # rejections: 401(k) match, tiny numbers, revenue-sized numbers
    assert parse_salary("We offer 401(k) matching up to $5,000")[:2] == (None, None)
    assert parse_salary("Grew revenue from $5,000,000 - $9,000,000")[:2] == (None, None)
    assert parse_salary("no numbers here")[:2] == (None, None)

    # "up to" single-ended
    lo, hi, _, _ = parse_salary("earn up to $180,000 annually")
    assert lo is None and hi == 180000
    print("parse_salary OK")


def test_refine_arrangement():
    l = L(arrangement="unknown",
          description=DESC + " This position is fully remote within the US.")
    assert refine_arrangement(l) == "remote"
    # weak mention must NOT flip it
    l2 = L(arrangement="unknown",
           description=DESC + " You will collaborate with remote teams.")
    assert refine_arrangement(l2) == "unknown"
    # explicit source metadata always wins
    l3 = L(arrangement="onsite", description="fully remote btw")
    assert refine_arrangement(l3) == "onsite"
    # tags fill in an unknown arrangement
    l4 = L(arrangement="unknown", tags=["Engineering", "Remote"])
    assert refine_arrangement(l4) == "remote"
    l5 = L(arrangement="unknown", tags=["Hybrid"])
    assert refine_arrangement(l5) == "hybrid"
    print("refine_arrangement OK")


def test_is_contract():
    assert is_contract(L(tags=["Contract"]))
    assert is_contract(L(tags=["Temporary"]))
    assert is_contract(L(title="Data Engineer (Contract)"))
    assert is_contract(L(title="Data Engineer - 6 Month Contract"))
    assert is_contract(L(title="1099 Data Engineer"))
    assert is_contract(L(description=DESC + " This is a contract position "
                                            "through December."))
    assert is_contract(L(description=DESC + " W2 contract, 12 months."))
    assert is_contract(L(description=DESC + " Contract-to-hire opportunity."))
    # must not trip on ordinary full-time listings
    assert not is_contract(L(tags=["Full-Time"]))
    assert not is_contract(L(description=DESC + " We honor the social "
                                                "contract with our users."))
    assert not is_contract(L())
    print("is_contract OK")


def test_hard_filter_reason():
    remote_only = Profile(arrangements=["remote"], exclude_contract=True)
    assert hard_filter_reason(L(arrangement="onsite"), remote_only) \
        == "onsite, not remote"
    assert hard_filter_reason(L(arrangement="hybrid"), remote_only)
    assert hard_filter_reason(L(arrangement="remote"), remote_only) == ""
    # unknown arrangement is not evidence of a violation
    assert hard_filter_reason(L(arrangement="unknown"), remote_only) == ""
    # contract exclusion
    assert hard_filter_reason(L(arrangement="remote", tags=["Contract"]),
                              remote_only) == "contract/temp role"
    keeps_contract = Profile(arrangements=["remote"], exclude_contract=False)
    assert hard_filter_reason(L(arrangement="remote", tags=["Contract"]),
                              keeps_contract) == ""
    # permissive profile lets hybrid through
    flexible = Profile(arrangements=["remote", "hybrid"])
    assert hard_filter_reason(L(arrangement="hybrid"), flexible) == ""
    print("hard_filter_reason OK")


def test_normalize_listing_fills_salary():
    l = L(description=DESC + " The base salary range is $140,000 - $170,000.")
    normalize_listing(l)
    assert l.salary_min == 140000 and l.salary_max == 170000
    assert "$140,000" in l.salary_raw
    # explicit source salary is never overwritten
    l2 = L(salary_min=100000, salary_max=120000,
           description="range $150,000 - $180,000")
    normalize_listing(l2)
    assert l2.salary_min == 100000
    print("normalize_listing OK")


def test_is_duplicate():
    a = L(source="greenhouse", url="https://boards.greenhouse.io/acme/1")
    # same job mirrored on adzuna: slightly different title, truncated desc
    b = L(company="Acme Inc", title="Data Engineer ", source="adzuna",
          url="https://adzuna.example/9", description=DESC[:150])
    assert is_duplicate(a, b)  # thin desc → location check (both empty → ok)

    # same title, clearly different long descriptions → not dup
    other_desc = ("Join our platform security team to harden Kubernetes "
                  "clusters, own IAM policy, run incident response, and "
                  "build zero-trust networking across all our cloud "
                  "environments. Experience with Go and eBPF required, "
                  "plus deep familiarity with threat modeling practices.")
    c = L(title="Data Engineer", description=other_desc + other_desc,
          url="https://x.example/3")
    assert not is_duplicate(L(description=DESC + DESC), c)

    # different titles → not dup
    d = L(title="Engineering Manager", url="https://x.example/4")
    assert not is_duplicate(L(), d)

    # same thin-desc job in different cities → not dup
    e = L(description="short", location="Austin, TX", url="https://x.example/5")
    f = L(description="short", location="Boston, MA", url="https://x.example/6")
    assert not is_duplicate(e, f)

    # the Stripe case from live testing: near-identical title AND identical
    # description template, but different cities → different jobs, never merge
    g = L(title="Staff Engineer, Data Engineering Solutions",
          description=DESC + DESC, location="Bengaluru",
          url="https://x.example/7")
    h = L(title="Staff Software Engineer, Data Engineering Solutions",
          description=DESC + DESC, location="Seattle",
          url="https://x.example/8")
    assert not is_duplicate(g, h)
    # …but the same posting mirrored with a generic location still merges
    i = L(title="Staff Engineer, Data Engineering Solutions",
          description=DESC + DESC, location="Bengaluru, India",
          url="https://x.example/9")
    assert is_duplicate(g, i)
    print("is_duplicate OK")


def test_source_priority():
    assert source_priority("greenhouse") < source_priority("adzuna")
    assert source_priority("adzuna") < source_priority("jobspy:indeed")
    assert source_priority("unheard_of") == 2
    print("source_priority OK")


def _tmp_db():
    fd, path = tempfile.mkstemp(suffix=".db"); os.close(fd); os.unlink(path)
    return path


def test_ingest_merge_and_promote():
    path = _tmp_db()
    with Database(path) as db:
        index = DedupIndex(db.all_listings())

        # aggregator copy arrives first (with salary the ATS post lacks)
        agg = L(source="adzuna", url="https://adzuna.example/1",
                company="Acme Inc", salary_min=150000, salary_max=180000,
                salary_raw="$150k-$180k")
        assert ingest(db, index, agg) == "new"

        # ATS copy arrives second → merged AND promoted to canonical
        ats = L(source="greenhouse", url="https://boards.greenhouse.io/acme/1",
                description=DESC + " More detail than the mirror had.")
        assert ingest(db, index, ats) == "merged"
        stored = db.all_listings()
        assert len(stored) == 1
        row = stored[0]
        assert row.url == "https://boards.greenhouse.io/acme/1"  # promoted
        assert row.source == "greenhouse"
        assert "https://adzuna.example/1" in row.alt_urls
        assert row.salary_min == 150000          # mirror's salary retained
        assert "More detail" in row.description  # longer description won

        # third mirror (jobspy) folds in without promotion
        spy = L(source="jobspy:indeed", url="https://indeed.example/7",
                company="ACME")
        assert ingest(db, index, spy) == "merged"
        row = db.all_listings()[0]
        assert row.url == "https://boards.greenhouse.io/acme/1"
        assert "https://indeed.example/7" in row.alt_urls

        # exact same URL again → refreshed
        assert ingest(db, index, L(source="greenhouse",
                                   url="https://boards.greenhouse.io/acme/1")) == "refreshed"

        # genuinely different role at same company → new row
        other = L(title="Engineering Manager", url="https://x.example/em",
                  source="lever")
        assert ingest(db, index, other) == "new"
        assert len(db.all_listings()) == 2
    os.unlink(path)
    print("ingest merge/promote OK")


def test_collect_integration():
    from jobscout import collect as collect_mod
    from jobscout.sources.base import SourceAdapter

    class FakeATS(SourceAdapter):
        name = "fakeats"
        def fetch(self, query, companies=()):
            return [L(source="greenhouse",
                      url="https://boards.greenhouse.io/acme/1")]

    class FakeAgg(SourceAdapter):
        name = "fakeagg"
        def fetch(self, query, companies=()):
            return [
                # mirror of the ATS job
                L(company="Acme, Inc.", source="adzuna",
                  url="https://adzuna.example/1"),
                # unrelated job
                L(company="Other Corp", title="Data Engineer",
                  source="adzuna", url="https://adzuna.example/2"),
                # hard-filtered: contract role never lands in the DB
                L(company="Staffing LLC", title="Data Engineer (Contract)",
                  source="adzuna", url="https://adzuna.example/3"),
            ]

    path = _tmp_db()
    original = dict(collect_mod.ADAPTERS)
    collect_mod.ADAPTERS.clear()
    # 'fakeats' isn't in SOURCE_PRIORITY (defaults to 2) but adapter listing
    # sources are what matter; ordering here: default 2 vs adzuna 2 — fine.
    collect_mod.ADAPTERS.update({"fakeats": FakeATS, "fakeagg": FakeAgg})
    try:
        with Database(path) as db:
            report = collect_mod.run_collect(
                db, Profile(search_terms=["data engineer"]),
                sources=["fakeats", "fakeagg"])
            by = {r.source: r for r in report.results}
            assert by["fakeats"].inserted == 1
            assert by["fakeagg"].inserted == 1 and by["fakeagg"].merged == 1
            assert by["fakeagg"].filtered == 1
            rows = db.all_listings()
            assert len(rows) == 2
            assert not any("Staffing" in r.company for r in rows)
            acme = [r for r in rows if "acme" in r.company.lower()][0]
            assert acme.url == "https://boards.greenhouse.io/acme/1"
            assert acme.alt_urls == ["https://adzuna.example/1"]
    finally:
        collect_mod.ADAPTERS.clear()
        collect_mod.ADAPTERS.update(original)
        os.unlink(path)
    print("collect integration OK")


test_normalize_company()
test_parse_salary()
test_refine_arrangement()
test_is_contract()
test_hard_filter_reason()
test_normalize_listing_fills_salary()
test_is_duplicate()
test_source_priority()
test_ingest_merge_and_promote()
test_collect_integration()
print("ALL PHASE 3 TESTS PASSED")
