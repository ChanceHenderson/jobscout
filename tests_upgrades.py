"""Tests for the upgrade batch: ATS auto-discovery, remote-board
adapters, history-centroid scoring, description backfill, closed-job
detection, and the inbox purge. All offline."""
import os
import tempfile

from jobscout.db import Database
from jobscout.discovery import Discoverer, discover_ats, discover_from_stored
from jobscout.models import Listing, Profile, SkillEntry
from jobscout.sources.base import SearchQuery
from jobscout.sources.remoteok import RemoteOKAdapter
from jobscout.sources.remotive import RemotiveAdapter
from jobscout.sources.weworkremotely import WeWorkRemotelyAdapter

QUERY = SearchQuery(terms=["data engineer"])

DESC = ("Build batch and streaming pipelines in Python and Spark, "
        "own the warehouse and analytics tooling end to end across a "
        "modern cloud data platform with strong engineering practices.")


def L(**kw):
    base = dict(company="Acme", title="Senior Data Engineer",
                description=DESC, url="https://x.example/1",
                source="greenhouse")
    base.update(kw)
    return Listing(**base)


def _tmp_db():
    fd, path = tempfile.mkstemp(suffix=".db"); os.close(fd); os.unlink(path)
    return path


class FakeHttp:
    def __init__(self, responses=None, texts=None):
        self.responses = responses or {}
        self.texts = texts or {}
        self.calls = []

    def get_json(self, url, params=None, timeout=30.0):
        self.calls.append((url, params))
        for k, v in self.responses.items():
            if k in url:
                return v
        return None

    def get_text(self, url, params=None, timeout=30.0):
        self.calls.append((url, params))
        for k, v in self.texts.items():
            if k in url:
                return v
        return None


# ---------- discovery ----------

def test_discover_ats():
    assert discover_ats("https://boards.greenhouse.io/stripe/jobs/123") == \
        ("greenhouse", "stripe")
    assert discover_ats("https://job-boards.greenhouse.io/datadog/jobs/9") == \
        ("greenhouse", "datadog")
    assert discover_ats("https://boards.greenhouse.io/embed/job_app?for=acme&token=1") == \
        ("greenhouse", "acme")
    assert discover_ats("https://jobs.lever.co/netflix/uuid-here") == \
        ("lever", "netflix")
    assert discover_ats("https://jobs.eu.lever.co/spotify/x") == \
        ("lever", "spotify")
    assert discover_ats("https://jobs.ashbyhq.com/linear/123") == \
        ("ashby", "linear")
    assert discover_ats("https://jobs.smartrecruiters.com/Visa/456-title") == \
        ("smartrecruiters", "visa")
    assert discover_ats("https://www.adzuna.com/land/ad/123") is None
    assert discover_ats("") is None
    print("discover_ats OK")


def test_discoverer_and_stored_sweep():
    path = _tmp_db()
    with Database(path) as db:
        db.add_company("greenhouse", "stripe", "Stripe")  # already known
        disc = Discoverer(db)
        n = disc.offer(["https://boards.greenhouse.io/stripe/jobs/1",   # known
                        "https://jobs.lever.co/netflix/abc",            # new
                        "https://jobs.lever.co/netflix/def",            # dup
                        "https://indeed.com/whatever"],                 # n/a
                       company_name="Netflix")
        assert n == 1
        regs = {(c["ats"], c["slug"]): c for c in db.companies()}
        assert ("lever", "netflix") in regs
        assert regs[("lever", "netflix")]["name"] == "Netflix"

        # sweep of stored listings finds boards in alt_urls too
        db.upsert_listing(L(
            url="https://indeed.example/j/1", source="jobspy:indeed",
            company="Linear",
            alt_urls=["https://jobs.ashbyhq.com/linear/xyz"]))
        found = discover_from_stored(db)
        assert ("ashby", "linear") in found
    os.unlink(path)
    print("discoverer OK")


# ---------- remote boards ----------

def test_remoteok():
    http = FakeHttp(responses={"remoteok.com/api": [
        {"legal": "API terms blah"},
        {"position": "Senior Data Engineer", "company": "Acme",
         "description": "<p>Pipelines</p>", "url": "https://remoteok.com/l/1",
         "location": "Worldwide", "salary_min": 140000, "salary_max": 180000,
         "date": "2026-07-10T00:00:00Z", "tags": ["python", "aws"]},
        {"position": "Account Exec", "company": "B",
         "url": "https://remoteok.com/l/2", "salary_min": 0, "tags": []},
    ]})
    got = RemoteOKAdapter(http).fetch(QUERY)
    assert len(got) == 1
    l = got[0]
    assert l.arrangement == "remote" and l.salary_min == 140000
    assert l.tags == ["python", "aws"]
    assert l.description == "Pipelines"
    print("remoteok OK")


WWR_XML = """<?xml version="1.0" encoding="UTF-8"?>
<rss version="2.0"><channel><title>WWR</title>
<item>
  <title>Acme Corp: Data Engineer</title>
  <link>https://weworkremotely.com/jobs/1</link>
  <region>USA Only</region>
  <category>full-time</category>
  <pubDate>Fri, 10 Jul 2026 08:00:00 +0000</pubDate>
  <description>&lt;p&gt;Build pipelines&lt;/p&gt;</description>
</item>
<item>
  <title>Other Inc: Designer</title>
  <link>https://weworkremotely.com/jobs/2</link>
  <description>design</description>
</item>
</channel></rss>"""


def test_weworkremotely():
    http = FakeHttp(texts={"weworkremotely.com/remote-jobs.rss": WWR_XML})
    got = WeWorkRemotelyAdapter(http).fetch(QUERY)
    assert len(got) == 1
    l = got[0]
    assert l.company == "Acme Corp" and l.title == "Data Engineer"
    assert l.arrangement == "remote" and l.location == "USA Only"
    assert l.tags == ["full-time"]
    assert l.posted_at.startswith("2026-07-10")
    assert "Build pipelines" in l.description
    print("weworkremotely OK")


def test_remotive():
    http = FakeHttp(responses={"remotive.com/api/remote-jobs": {"jobs": [
        {"title": "Data Engineer", "company_name": "Acme",
         "url": "https://remotive.com/j/1", "job_type": "full_time",
         "category": "Data", "tags": ["sql"],
         "candidate_required_location": "USA",
         "salary": "$150k-$180k", "publication_date": "2026-07-10T08:00:00",
         "description": "<p>Warehouse work</p>"},
        {"title": "Chef", "company_name": "Diner",
         "url": "https://remotive.com/j/2", "description": "cook"},
    ]}})
    got = RemotiveAdapter(http).fetch(QUERY)
    # server-side search is trusted — no client title filter (scoring ranks)
    assert len(got) == 2
    l = got[0]
    assert l.salary_raw == "$150k-$180k" and l.location == "USA"
    assert "full-time" in l.tags and "Data" in l.tags
    print("remotive OK")


# ---------- history centroid ----------

class VecEmbedder:
    """2-d embedding stand-in: [data-ness, sales-ness]."""
    def _embed(self, text):
        return self._vec(text)

    @staticmethod
    def _vec(text):
        t = text.lower()
        v = [1.0 if "pipeline" in t or "data" in t else 0.0,
             1.0 if "sales" in t else 0.0]
        n = (v[0] ** 2 + v[1] ** 2) ** 0.5 or 1.0
        return [v[0] / n, v[1] / n]

    @staticmethod
    def profile_text(profile):
        return profile.narrative

    def listing_vector(self, listing):
        return self._vec(listing.title + " " + listing.description)

    def centroid(self, listings):
        vecs = [self.listing_vector(l) for l in listings]
        mean = [sum(v[i] for v in vecs) / len(vecs) for i in (0, 1)]
        n = (mean[0] ** 2 + mean[1] ** 2) ** 0.5 or 1.0
        return [mean[0] / n, mean[1] / n]

    def similarity(self, vec, listing):
        lv = self.listing_vector(listing)
        sim = vec[0] * lv[0] + vec[1] * lv[1]
        return max(0.0, min(1.0, (sim + 1) / 2))


def test_history_centroid():
    from jobscout.scoring import score_listings
    path = _tmp_db()
    with Database(path) as db:
        profile = Profile(name="T", narrative="data pipelines",
                          target_titles=["Data Engineer"])
        db.save_profile(profile)
        # three hand-picked positives (enough for a centroid)
        for i in range(3):
            lid, _ = db.upsert_listing(L(
                url=f"https://x.example/applied{i}",
                title="Data Engineer", description=DESC))
            db.set_status(lid, "applied")
        data_id, _ = db.upsert_listing(L(
            url="https://x.example/new-data", title="Data Engineer",
            description=DESC))
        sales_id, _ = db.upsert_listing(L(
            url="https://x.example/new-sales", title="Sales Data Engineer",
            description="Sell sales quota sales calls."))

        score_listings(db, profile, embedder=VecEmbedder())
        data_row = db.get_listing(data_id)
        sales_row = db.get_listing(sales_id)
        assert "history" in data_row.score_breakdown
        assert data_row.score_breakdown["history"] > \
            sales_row.score_breakdown["history"]
        assert data_row.score > sales_row.score

        # too few positives → component absent
        path2 = _tmp_db()
        with Database(path2) as db2:
            db2.save_profile(profile)
            nid, _ = db2.upsert_listing(L(url="https://x.example/solo"))
            score_listings(db2, profile, embedder=VecEmbedder())
            assert "history" not in db2.get_listing(nid).score_breakdown
        os.unlink(path2)
    os.unlink(path)
    print("history centroid OK")


# ---------- backfill ----------

def test_backfill():
    from jobscout.applications import backfill_descriptions
    path = _tmp_db()
    with Database(path) as db:
        gh_id, _ = db.upsert_listing(L(
            url="https://boards.greenhouse.io/acme/jobs/123",
            description=""))
        db.add_application(gh_id, "2026-06-01")
        gone_id, _ = db.upsert_listing(L(
            url="https://jobs.lever.co/dead/00000000-0000-0000-0000-000000000000",
            company="Dead", title="Data Engineer", description=""))
        db.add_application(gone_id, "2026-05-01")
        manual_id, _ = db.upsert_listing(L(
            url="manual://someco/data-engineer", company="SomeCo",
            description=""))
        db.add_application(manual_id, "2026-05-02")
        full_id, _ = db.upsert_listing(L(
            url="https://x.example/full", description=DESC))
        db.add_application(full_id, "2026-05-03")
        db.save_embedding(gh_id, "m", b"stale")

        http = FakeHttp(responses={
            "boards-api.greenhouse.io/v1/boards/acme/jobs/123": {
                "content": "&lt;p&gt;Real posting text here, plenty of detail "
                           "about pipelines and warehouses.&lt;/p&gt;",
                "location": {"name": "Remote - US"}},
        })
        report = backfill_descriptions(db, http)
        assert report.updated == 1
        assert report.gone == 1          # lever 404
        assert report.unsupported == 1   # manual:// pseudo-URL
        assert report.skipped == 1       # already had text

        got = db.get_listing(gh_id)
        assert "Real posting text" in got.description
        assert db.get_embedding(gh_id, "m") is None  # stale vector dropped
    os.unlink(path)
    print("backfill OK")


# ---------- closed detection ----------

def test_closed_sweep():
    from jobscout import collect as collect_mod
    from jobscout.sources.base import SourceAdapter

    class FakeATS(SourceAdapter):
        name = "greenhouse"
        def fetch(self, query, companies=()):
            # board now only lists job/2; job/1 has vanished
            self.board_urls["acme"] = {
                "https://boards.greenhouse.io/acme/jobs/2"}
            return []

    path = _tmp_db()
    with Database(path) as db:
        db.add_company("greenhouse", "acme", "Acme")
        open_id, _ = db.upsert_listing(L(
            url="https://boards.greenhouse.io/acme/jobs/2"))
        gone_id, _ = db.upsert_listing(L(
            url="https://boards.greenhouse.io/acme/jobs/1"))
        applied_id, _ = db.upsert_listing(L(
            url="https://boards.greenhouse.io/acme/jobs/0"))
        db.set_status(applied_id, "applied")   # user acted → never swept
        other_id, _ = db.upsert_listing(L(
            url="https://boards.greenhouse.io/other/jobs/9",
            company="OtherCo"))                 # board not fetched → skip

        original = dict(collect_mod.ADAPTERS)
        collect_mod.ADAPTERS.clear()
        collect_mod.ADAPTERS.update({"greenhouse": FakeATS})
        try:
            report = collect_mod.run_collect(
                db, Profile(search_terms=["data engineer"]),
                sources=["greenhouse"])
            assert report.results[0].closed == 1
        finally:
            collect_mod.ADAPTERS.clear()
            collect_mod.ADAPTERS.update(original)

        assert db.get_listing(gone_id).status == "hidden"
        assert db.get_listing(gone_id).rationale.startswith("filtered: closed")
        assert db.get_listing(open_id).status == "new"
        assert db.get_listing(applied_id).status == "applied"
        assert db.get_listing(other_id).status == "new"
    os.unlink(path)
    print("closed sweep OK")


# ---------- purge ----------

def test_purge():
    from jobscout.cli import main
    path = _tmp_db()
    with Database(path) as db:
        db.save_profile(Profile(name="T", arrangements=["remote"],
                                exclude_contract=True))
        # onsite by stored location-derived arrangement
        a, _ = db.upsert_listing(L(url="https://x.example/a",
                                   arrangement="onsite"))
        # contract evidence sits in the description text
        b, _ = db.upsert_listing(L(
            url="https://x.example/b", arrangement="unknown",
            description=DESC + " This is a contract position through EOY."))
        # unknown arrangement, no violations
        c, _ = db.upsert_listing(L(url="https://x.example/c",
                                   arrangement="unknown"))
        # confirmed remote
        d, _ = db.upsert_listing(L(url="https://x.example/d",
                                   arrangement="remote"))
        # interested is never purged even when it violates
        e, _ = db.upsert_listing(L(url="https://x.example/e",
                                   arrangement="onsite"))
        db.set_status(e, "interested")

    assert main(["--db", path, "purge"]) == 0
    with Database(path) as db:
        assert db.get_listing(a).status == "hidden"
        assert db.get_listing(b).status == "hidden"
        assert "contract" in db.get_listing(b).rationale
        assert db.get_listing(c).status == "new"      # unknown survives
        assert db.get_listing(d).status == "new"
        assert db.get_listing(e).status == "interested"

    # strict mode: unknown-arrangement listings go too
    assert main(["--db", path, "purge", "--strict"]) == 0
    with Database(path) as db:
        assert db.get_listing(c).status == "hidden"
        assert "strict" in db.get_listing(c).rationale
        assert db.get_listing(d).status == "new"      # confirmed remote stays
    os.unlink(path)
    print("purge OK")


test_discover_ats()
test_discoverer_and_stored_sweep()
test_remoteok()
test_weworkremotely()
test_remotive()
test_history_centroid()
test_backfill()
test_closed_sweep()
test_purge()
print("ALL UPGRADE TESTS PASSED")
