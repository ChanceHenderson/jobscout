"""Non-interactive tests for phase 4: component scores, weight
renormalization, dealbreaker caps, embedding cache plumbing (via a fake
embedder — sentence-transformers not required), and the scoring pipeline."""
import os
import tempfile

from jobscout.db import Database
from jobscout.models import Listing, Profile, SkillEntry
from jobscout.scoring import (DEALBREAKER_CAP, combine,
                              deterministic_components, dealbreaker_hit,
                              score_arrangement, score_keywords,
                              score_location, score_salary, score_skills,
                              score_title, score_listings)

PROFILE = Profile(
    name="Test", narrative="Senior data engineer.",
    target_titles=["Senior Data Engineer", "Staff Data Engineer"],
    skills=[SkillEntry("python", 5), SkillEntry("spark", 4),
            SkillEntry("sql", 3, enjoys=False), SkillEntry("go", 2)],
    min_salary=150000, arrangements=["remote", "hybrid"],
    locations=["Austin", "US"], dealbreakers=["security clearance"],
)

DESC = ("Build batch and streaming pipelines in Python and Spark. "
        "Own our warehouse models and analytics tooling end to end.")


def L(**kw):
    base = dict(company="Acme", title="Senior Data Engineer",
                description=DESC, url="https://x.example/1",
                source="greenhouse", listing_id=1)
    base.update(kw)
    return Listing(**base)


def test_title():
    assert score_title(L(), PROFILE) == 1.0
    assert score_title(L(title="Senior Data Engineer, Payments"), PROFILE) == 1.0
    mid = score_title(L(title="Data Analyst"), PROFILE)
    assert 0.3 < mid < 0.9
    assert score_title(L(), Profile()) is None
    print("title OK")


def test_skills():
    s = score_skills(L(), PROFILE)
    # python(5) + spark(4) matched of python(5)+spark(4)+sql(0.9)+go(2)
    expected = 9 / (5 + 4 + 0.9 + 2)
    assert abs(s - expected) < 1e-6
    # word boundaries: "go" must not match inside "algorithms"
    s2 = score_skills(L(description="algorithms and mongodb"), PROFILE)
    assert s2 == 0.0
    s3 = score_skills(L(description="we write Go services"), PROFILE)
    assert s3 > 0
    assert score_skills(L(), Profile()) is None
    print("skills OK")


def test_salary():
    assert score_salary(L(salary_max=180000), PROFILE) == 1.0
    assert score_salary(L(salary_max=120000), PROFILE) == 0.8
    assert score_salary(L(), PROFILE) == 0.5           # unlisted → neutral
    assert score_salary(L(salary_max=999999), Profile()) is None
    print("salary OK")


def test_arrangement_location():
    assert score_arrangement(L(arrangement="remote"), PROFILE) == 1.0
    assert score_arrangement(L(arrangement="onsite"), PROFILE) == 0.0
    assert score_arrangement(L(arrangement="unknown"), PROFILE) == 0.5
    all_ok = Profile(arrangements=["remote", "hybrid", "onsite"])
    assert score_arrangement(L(arrangement="onsite"), all_ok) is None

    assert score_location(L(arrangement="remote", location=""), PROFILE) == 1.0
    assert score_location(L(location="Austin, TX"), PROFILE) == 1.0
    # "US" in profile accepts any location our US-filtered sources return
    assert score_location(L(location="Denver, Colorado"), PROFILE) == 1.0
    only_austin = Profile(locations=["Austin"], arrangements=["onsite"])
    assert score_location(L(location="Boston, MA"), only_austin) == 0.0
    assert score_location(L(location="anywhere"), Profile()) is None
    print("arrangement/location OK")


def test_keywords():
    p = Profile(keyword_weights={"kubernetes": 0.3, "php": -0.4})
    assert score_keywords(L(description="lots of kubernetes"), p) == 0.8
    assert abs(score_keywords(L(description="php shop"), p) - 0.1) < 1e-9
    assert score_keywords(L(description="neither"), p) == 0.5
    assert score_keywords(L(), Profile()) is None
    print("keywords OK")


def test_dealbreakers():
    assert dealbreaker_hit(
        L(description=DESC + " Requires active security clearance."),
        PROFILE) == "security clearance"
    assert dealbreaker_hit(L(), PROFILE) == ""
    p = Profile(industries_excluded=["gambling"])
    assert dealbreaker_hit(L(description="online gambling platform"), p) == "gambling"
    print("dealbreakers OK")


def test_clearance_detection():
    """Clearance dealbreakers use a real detector: postings demanding an
    ACTIVE clearance hit; 'ability to obtain' or 'no clearance required'
    don't — those are open to an uncleared candidate."""
    from jobscout.scoring import clearance_required
    hit = [
        "Must hold an active TS/SCI clearance.",
        "Requires a current Secret security clearance.",
        "Active DoD clearance required for this role.",
        "Security clearance is required.",
        "You have a Top Secret clearance.",
    ]
    miss = [
        "Ability to obtain a security clearance is a plus.",
        "Must be eligible to obtain a Secret clearance.",
        "No security clearance required.",
        "Security clearance is not required for this position.",
        "We build clear and simple APIs.",
    ]
    for text in hit:
        assert clearance_required(text), f"should hit: {text}"
    for text in miss:
        assert not clearance_required(text), f"should miss: {text}"
    # dealbreaker_hit routes clearance terms through the detector
    assert dealbreaker_hit(
        L(description="Ability to obtain a security clearance a plus."),
        PROFILE) == ""
    assert dealbreaker_hit(
        L(description="Must hold an active Top Secret clearance."),
        PROFILE) == "security clearance"
    print("clearance detection OK")


def test_skills_saturation():
    """A long skill list must not crush the component: matching several of
    the strongest skills counts as full coverage even when the profile
    lists dozens the posting never would."""
    from jobscout.models import SkillEntry
    many = Profile(skills=[SkillEntry(f"skill{i}", 5) for i in range(20)]
                   + [SkillEntry("python", 5), SkillEntry("django", 5),
                      SkillEntry("docker", 5), SkillEntry("linux", 5),
                      SkillEntry("git", 5)])
    s = score_skills(
        L(description="python django docker linux git shop"), many)
    assert s == 1.0, f"five top-weight matches should saturate, got {s}"
    s2 = score_skills(L(description="python only here"), many)
    assert abs(s2 - 0.2) < 1e-6   # 5 of top-5 weight 25
    print("skills saturation OK")


def test_combine():
    # full components
    c = {"title": 1.0, "skills": 0.5, "salary": 1.0, "arrangement": 1.0,
         "location": 1.0, "keywords": 0.5, "semantic": 0.8}
    v = combine(c)
    assert 0.75 < v < 0.95
    # None components drop out and weights renormalize
    assert combine({"title": 1.0, "skills": None, "salary": None,
                    "arrangement": None, "location": None,
                    "keywords": None}) == 1.0
    assert combine({}) == 0.5
    # unknown keys ignored
    assert combine({"nonsense": 1.0}) == 0.5
    print("combine OK")


class FakeEmbedder:
    """Semantic component stand-in: cosine 1.0 for anything mentioning
    'pipelines', low otherwise. Exercises the same code path."""
    def _embed(self, text):
        return text

    @staticmethod
    def profile_text(profile):
        return profile.narrative

    def similarity(self, profile_vec, listing, window=None):
        return 0.95 if "pipelines" in listing.description else 0.2


def test_pipeline():
    fd, path = tempfile.mkstemp(suffix=".db"); os.close(fd); os.unlink(path)
    with Database(path) as db:
        db.save_profile(PROFILE)
        good = L(url="https://x.example/good", salary_max=180000,
                 arrangement="remote")
        bad = L(title="Junior PHP Developer", url="https://x.example/bad",
                description="WordPress sites. Requires security clearance.",
                arrangement="unknown", salary_max=60000)
        onsite = L(url="https://x.example/onsite", arrangement="onsite")
        db.upsert_listing(good)
        db.upsert_listing(bad)
        db.upsert_listing(onsite)

        report = score_listings(db, db.load_profile(),
                                embedder=FakeEmbedder())
        assert report.scored == 2
        assert report.semantic
        assert report.dealbreakers == 1
        # onsite listing hard-filtered (profile accepts remote/hybrid only)
        assert report.filtered == 1
        hidden = [l for l in db.all_listings() if l.status == "hidden"]
        assert len(hidden) == 1
        assert hidden[0].rationale == "filtered: onsite, not remote/hybrid"

        rows = db.all_listings()
        by_url = {r.url: r for r in rows}
        g, b = by_url["https://x.example/good"], by_url["https://x.example/bad"]
        assert g.score > 0.8, f"good listing scored {g.score}"
        assert b.score <= DEALBREAKER_CAP
        assert b.rationale.startswith("dealbreaker")
        assert "title" in g.score_breakdown and "semantic" in g.score_breakdown
        # top of report is the good listing
        assert report.top[0].url == g.url

        # already-scored listings skipped unless rescore
        assert score_listings(db, db.load_profile()).scored == 0
        assert score_listings(db, db.load_profile(), rescore=True).scored == 2

        # rejected listings never rescored
        db.add_feedback(g.listing_id, "rejected", "nope")
        assert score_listings(db, db.load_profile(), rescore=True).scored == 1
    os.unlink(path)
    print("pipeline OK")


def test_embedding_cache():
    fd, path = tempfile.mkstemp(suffix=".db"); os.close(fd); os.unlink(path)
    with Database(path) as db:
        lid, _ = db.upsert_listing(L(url="https://x.example/c"))
        assert db.get_embedding(lid, "m") is None
        db.save_embedding(lid, "m", b"\x00\x01\x02")
        assert db.get_embedding(lid, "m") == b"\x00\x01\x02"
        db.save_embedding(lid, "m", b"\x03")   # replace
        assert db.get_embedding(lid, "m") == b"\x03"
        assert db.get_embedding(lid, "other-model") is None
    os.unlink(path)
    print("embedding cache OK")


test_title()
test_skills()
test_salary()
test_arrangement_location()
test_keywords()
def test_rescore_preserves_judge():
    """--rescore refreshes the mechanical components but must not revert
    a judged listing to mechanical-only: the LLM fit re-blends against
    the new mech score and the judge's rationale survives."""
    from jobscout.judge import JUDGE_BLEND
    fd, path = tempfile.mkstemp(suffix=".db"); os.close(fd); os.unlink(path)
    with Database(path) as db:
        db.save_profile(PROFILE)
        lid, _ = db.upsert_listing(L(url="https://x.example/judged",
                                     arrangement="remote"))
        db.update_score(lid, 0.62, {"title": 1.0, "mech": 0.7, "llm": 0.9},
                        "Apply today.", pros=["good stack"], cons=[])
        report = score_listings(db, db.load_profile(), rescore=True)
        assert report.scored == 1
        got = db.get_listing(lid)
        assert got.score_breakdown["llm"] == 0.9
        mech = got.score_breakdown["mech"]
        assert got.score == round((1 - JUDGE_BLEND) * mech
                                  + JUDGE_BLEND * 0.9, 4)
        assert got.rationale == "Apply today."
        assert got.pros == ["good stack"]
    os.unlink(path)
    print("rescore preserves judge OK")


test_dealbreakers()
test_clearance_detection()
test_skills_saturation()
test_rescore_preserves_judge()
test_combine()
test_pipeline()
test_embedding_cache()
print("ALL PHASE 4 TESTS PASSED")
