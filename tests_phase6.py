"""Non-interactive tests for phase 6: judge blending/skip logic and the
feedback learner — all against a fake LLM client, no Ollama required."""
import os
import tempfile

from jobscout.db import Database
from jobscout.judge import JUDGE_BLEND, build_prompt, judge_listings
from jobscout.learn import extract_terms, learn
from jobscout.llm import OllamaError
from jobscout.models import Listing, Profile, SkillEntry

PROFILE = Profile(
    name="Test", narrative="Senior data engineer.",
    target_titles=["Senior Data Engineer"], seniority="senior",
    skills=[SkillEntry("python", 5), SkillEntry("php", 2, enjoys=False)],
    min_salary=150000, arrangements=["remote"], locations=["US"],
    dealbreakers=["security clearance"],
    learned_notes=["prefers small teams"])


def L(**kw):
    base = dict(company="Acme", title="Senior Data Engineer",
                description="Pipelines.", url="https://x.example/1",
                source="greenhouse")
    base.update(kw)
    return Listing(**base)


class FakeClient:
    """Returns canned verdicts; records prompts for assertions."""
    def __init__(self, verdicts=None, learn_out=None, fail=False):
        self.verdicts = list(verdicts or [])
        self.learn_out = learn_out
        self.fail = fail
        self.prompts = []

    def chat_json(self, prompt, schema, temperature=0.2):
        self.prompts.append(prompt)
        if self.fail:
            raise OllamaError("boom")
        if "properties" in schema and "fit_score" in schema["properties"]:
            return self.verdicts.pop(0)
        return self.learn_out


def _tmp_db():
    fd, path = tempfile.mkstemp(suffix=".db"); os.close(fd); os.unlink(path)
    return path


def test_prompt():
    p = build_prompt(PROFILE, L(salary_raw="$170k-$200k",
                                location="Remote - US"))
    assert "Senior Data Engineer" in p and "$170k-$200k" in p
    assert "security clearance" in p            # dealbreakers included
    assert "prefers small teams" in p           # learned notes included
    assert "rather not: php" in p               # tolerated skills separated
    print("prompt OK")


def test_judge():
    path = _tmp_db()
    with Database(path) as db:
        ids = {}
        for key, listing, score, rationale in [
            ("best", L(url="https://x.example/a"), 0.80, ""),
            ("mid", L(url="https://x.example/b", title="Data Engineer"), 0.60, ""),
            ("deal", L(url="https://x.example/c"), 0.90, "dealbreaker: clearance"),
            ("unscored", L(url="https://x.example/d"), None, ""),
        ]:
            lid, _ = db.upsert_listing(listing)
            ids[key] = lid
            if score is not None:
                db.update_score(lid, score, {"title": 1.0}, rationale)

        client = FakeClient(verdicts=[
            {"fit_score": 1.0, "seniority_match": "match",
             "strengths": ["perfect stack", "remote"], "concerns": [],
             "rationale": "Apply today."},
            {"fit_score": 0.2, "seniority_match": "below",
             "strengths": ["known company"],
             "concerns": ["junior scope", "salary risk"],
             "rationale": "Scope reads junior."},
        ])
        report = judge_listings(db, PROFILE, client, top=5)
        assert report.judged == 2
        assert report.skipped_dealbreaker == 1     # capped listing never sent
        # unscored listing wasn't judged at all
        assert len(client.prompts) == 2

        # auto-cull: mid landed at 0.55*0.60 + 0.45*0.2 = 0.42 < 0.50
        assert report.culled == 1
        mid_row = db.get_listing(ids["mid"])
        assert mid_row.status == "rejected"
        assert mid_row.rationale.startswith("auto-culled")
        assert "Scope reads junior" in mid_row.rationale  # verdict retained
        # dealbreaker-capped listing untouched (never judged, never culled)
        assert db.get_listing(ids["deal"]).status == "new"

        best = db.get_listing(ids["best"])
        expected = round(0.55 * 0.80 + JUDGE_BLEND * 1.0, 4)
        assert best.score == expected
        assert best.score_breakdown["llm"] == 1.0
        assert best.score_breakdown["mech"] == 0.80
        assert best.rationale == "Apply today."
        assert best.pros == ["perfect stack", "remote"]
        assert best.cons == []

        mid = db.get_listing(ids["mid"])
        assert mid.score == round(0.55 * 0.60 + JUDGE_BLEND * 0.2, 4)
        assert mid.pros == ["known company"]
        # seniority mismatch lands at the top of the cons
        assert mid.cons == ["seniority: below the candidate's level",
                            "junior scope", "salary risk"]

        # second run skips already-judged listings (mid was culled away)
        report2 = judge_listings(db, PROFILE, FakeClient(verdicts=[]), top=5)
        assert report2.judged == 0 and report2.skipped_judged == 1

        # top=None judges everything eligible, with progress callbacks
        seen_progress = []
        client_all = FakeClient(verdicts=[
            {"fit_score": 0.5, "seniority_match": "match", "strengths": [],
             "concerns": [], "rationale": "Meh."}] * 2)
        report_all = judge_listings(
            db, PROFILE, client_all, top=None, rejudge=True,
            on_result=lambda new, old, l, done, total:
                seen_progress.append((done, total)))
        assert report_all.judged == 1        # only 'best' is still inbox
        assert seen_progress == [(1, 1)]
        # a small top still limits when --all isn't used
        assert judge_listings(db, PROFILE, FakeClient(verdicts=[
            {"fit_score": 0.5, "seniority_match": "match", "strengths": [],
             "concerns": [], "rationale": "x"}]), top=1,
            rejudge=True).judged == 1

        # …but --rejudge re-blends against the stored mechanical score
        client3 = FakeClient(verdicts=[
            {"fit_score": 0.5, "seniority_match": "match", "strengths": [],
             "concerns": [], "rationale": "Meh."}] * 2)
        judge_listings(db, PROFILE, client3, top=5, rejudge=True)
        best = db.get_listing(ids["best"])
        assert best.score == round(0.55 * 0.80 + JUDGE_BLEND * 0.5, 4)
    os.unlink(path)
    print("judge OK")


def test_remote_con_filter():
    """Structured arrangement data outranks the model: a source-confirmed
    remote listing can't accumulate onsite/relocation concerns."""
    path = _tmp_db()
    with Database(path) as db:
        lid, _ = db.upsert_listing(L(
            url="https://x.example/rem", arrangement="remote",
            location="Austin, TX", tags=["Remote"]))
        db.update_score(lid, 0.80, {"title": 1.0}, "")
        client = FakeClient(verdicts=[
            {"fit_score": 0.9, "seniority_match": "match",
             "strengths": ["good stack"],
             "concerns": ["position appears to be on-site in Austin",
                          "may require relocation",
                          "salary not listed"],
             "rationale": "Solid fit."}])
        judge_listings(db, PROFILE, client, top=5)
        got = db.get_listing(lid)
        assert got.cons == ["salary not listed"]
        # …and the prompt asserted the arrangement + showed the pills
        assert "REMOTE" in client.prompts[0]
        assert "authoritative" in client.prompts[0]
        assert "Tags: Remote" in client.prompts[0]
    os.unlink(path)
    print("remote con filter OK")


def test_extract_terms():
    terms = extract_terms("Senior Data Engineer, Streaming Platform")
    assert "data" in terms and "streaming" in terms and "platform" in terms
    assert "senior" not in terms                 # title boilerplate dropped
    assert "streaming platform" in terms         # bigram kept
    assert extract_terms("the and of") == []
    print("extract_terms OK")


def test_learn_deterministic():
    path = _tmp_db()
    with Database(path) as db:
        profile = Profile(name="T", keyword_weights={"stale": 0.011})
        db.save_profile(profile)
        id_a, _ = db.upsert_listing(L(url="https://x.example/a",
                                      title="Streaming Data Platform"))
        id_b, _ = db.upsert_listing(L(url="https://x.example/b",
                                      title="Ad-Tech Analytics"))
        db.add_feedback(id_a, "interested", "love kafka and streaming")
        db.add_feedback(id_b, "rejected", "hate adtech")

        report = learn(db, profile, client=None)
        assert report.processed == 2 and not report.llm_used
        w = profile.keyword_weights
        assert w["streaming"] > 0        # title term + reason term
        assert w["kafka"] == 0.10        # reason-only term
        assert w["adtech"] == -0.10
        assert w["analytics"] < 0
        # decayed stale weight pruned (0.011 * 0.95 < 0.01... actually 0.01045)
        assert "stale" in w and abs(w["stale"] - 0.011 * 0.95) < 1e-9

        # feedback consumed: second run is a no-op
        assert learn(db, profile, client=None).processed == 0

        # profile version was saved
        assert db.load_profile().keyword_weights["kafka"] == 0.10

        # clamping: hammer the same term many times
        for i in range(10):
            lid, _ = db.upsert_listing(L(url=f"https://x.example/k{i}",
                                         title="Kafka Kafka"))
            db.add_feedback(lid, "interested", "kafka kafka kafka")
        learn(db, profile, client=None)
        assert profile.keyword_weights["kafka"] <= 0.30
    os.unlink(path)
    print("learn deterministic OK")


def test_learn_with_llm():
    path = _tmp_db()
    with Database(path) as db:
        profile = Profile(name="T", learned_notes=["prefers small teams"])
        db.save_profile(profile)
        lid, _ = db.upsert_listing(L(url="https://x.example/a"))
        db.add_feedback(lid, "interested", "great infra role")

        client = FakeClient(learn_out={
            "liked_terms": ["infrastructure", "kubernetes"],
            "disliked_terms": ["crypto"],
            "notes": ["prefers small teams", "leans infrastructure-heavy"],
        })
        report = learn(db, profile, client)
        assert report.llm_used
        assert profile.keyword_weights["kubernetes"] == 0.08
        assert profile.keyword_weights["crypto"] == -0.08
        # duplicate note not re-added; new note appended
        assert profile.learned_notes == ["prefers small teams",
                                         "leans infrastructure-heavy"]
        assert report.notes_added == ["leans infrastructure-heavy"]
        # the batch prompt contained the verdict and reason
        assert "INTERESTED" in client.prompts[0]
        assert "great infra role" in client.prompts[0]

        # LLM failure: deterministic layer still lands, feedback consumed
        lid2, _ = db.upsert_listing(L(url="https://x.example/b",
                                      title="Rust Systems"))
        db.add_feedback(lid2, "interested", "rust!")
        report2 = learn(db, profile, FakeClient(fail=True))
        assert report2.processed == 1 and report2.llm_error
        assert profile.keyword_weights["rust"] > 0
        assert not db.unprocessed_feedback()
    os.unlink(path)
    print("learn with llm OK")


def test_learn_heals_noise_terms():
    """Polluted keyword weights from before the stopword expansion (apply-
    flow boilerplate like 'via jobscout', arrangement words learned with
    the wrong sign) are dropped on the next learn run, not just decayed."""
    path = _tmp_db()
    with Database(path) as db:
        profile = Profile(name="T", keyword_weights={
            "via jobscout": 0.3, "more": -0.3, "remote": -0.3,
            "kafka": 0.2})
        db.save_profile(profile)
        lid, _ = db.upsert_listing(L(url="https://x.example/a"))
        db.add_feedback(lid, "interested", "")
        learn(db, profile, client=None)
        w = profile.keyword_weights
        assert "via jobscout" not in w and "more" not in w
        assert "remote" not in w          # arrangement scoring owns this
        assert abs(w["kafka"] - 0.2 * 0.95) < 1e-9   # real term just decays
    os.unlink(path)
    print("learn heals noise terms OK")


def test_learn_notes_consolidation():
    """The LLM sees the notes on file and returns the consolidated set,
    which replaces the old list — paraphrase pile-up stops growing."""
    path = _tmp_db()
    with Database(path) as db:
        profile = Profile(name="T", learned_notes=[
            "prefers remote work arrangements",
            "prefers remote or flexible work arrangements",
            "dislikes on-site or hybrid work models"])
        db.save_profile(profile)
        lid, _ = db.upsert_listing(L(url="https://x.example/a"))
        db.add_feedback(lid, "interested", "nice infra role")
        client = FakeClient(learn_out={
            "liked_terms": [], "disliked_terms": [],
            "notes": ["remote-only; rejects onsite and hybrid",
                      "leans infrastructure-heavy"]})
        report = learn(db, profile, client)
        assert profile.learned_notes == [
            "remote-only; rejects onsite and hybrid",
            "leans infrastructure-heavy"]
        assert report.notes_added == profile.learned_notes
        # the existing notes were shown to the model for consolidation
        assert "notes already on file" in client.prompts[0].lower()
        assert "prefers remote work arrangements" in client.prompts[0]
    os.unlink(path)
    print("learn notes consolidation OK")


def test_profile_roundtrip_notes():
    p = Profile(name="T", learned_notes=["a note"],
                keyword_weights={"kafka": 0.1})
    p2 = Profile.from_json(p.to_json())
    assert p2.learned_notes == ["a note"]
    assert p2.keyword_weights == {"kafka": 0.1}
    print("profile notes roundtrip OK")


test_prompt()
test_judge()
test_remote_con_filter()
test_extract_terms()
test_learn_deterministic()
test_learn_with_llm()
test_learn_heals_noise_terms()
test_learn_notes_consolidation()
test_profile_roundtrip_notes()
print("ALL PHASE 6 TESTS PASSED")
