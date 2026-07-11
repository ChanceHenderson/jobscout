"""Non-interactive smoke tests for phase 1: models, db, profile round-trip."""
import json, tempfile, os
from jobscout.models import Profile, SkillEntry, ExperienceEntry, Listing
from jobscout.db import Database

def test_profile_roundtrip():
    p = Profile(name="Test User", narrative="Senior data engineer, 10y.",
                skills=[SkillEntry("python", 5), SkillEntry("sql", 4, enjoys=False)],
                experiences=[ExperienceEntry("Data Engineer", "Acme", 4.0, "built pipelines")],
                target_titles=["Senior Data Engineer"], min_salary=150000,
                arrangements=["remote"], search_terms=["data engineer"])
    p2 = Profile.from_json(p.to_json())
    assert p2.name == "Test User"
    assert p2.skills[0].name == "python" and p2.skills[0].proficiency == 5
    assert p2.experiences[0].company == "Acme"
    print("profile roundtrip OK")

def test_db():
    fd, path = tempfile.mkstemp(suffix=".db"); os.close(fd); os.unlink(path)
    with Database(path) as db:
        assert db.load_profile() is None
        p = Profile(name="Test", target_titles=["SWE"], min_salary=120000)
        db.save_profile(p)
        loaded = db.load_profile()
        assert loaded.name == "Test" and loaded.min_salary == 120000

        # versioning: second save creates new version, latest wins
        loaded.min_salary = 130000
        db.save_profile(loaded)
        assert db.load_profile().min_salary == 130000

        # listings
        l1 = Listing(company="Acme", title="SWE", description="Build things.",
                     url="https://boards.example/acme/1", source="greenhouse",
                     salary_min=140000, salary_max=170000)
        id1, new = db.upsert_listing(l1)
        assert new
        # same URL upsert refreshes, doesn't duplicate
        id1b, new2 = db.upsert_listing(l1)
        assert id1b == id1 and not new2

        # duplicate from another source folds in
        l2 = Listing(company="Acme Inc", title="Software Engineer",
                     description="Build things.", url="https://agg.example/j/99",
                     source="adzuna")
        db.merge_duplicate(id1, l2)
        got = db.get_listing(id1)
        assert "https://agg.example/j/99" in got.alt_urls
        assert got.salary_min == 140000  # canonical salary kept

        # scoring + feedback
        db.update_score(id1, 0.87, {"skills": 0.9, "salary": 1.0}, "Strong match")
        db.add_feedback(id1, "interested", "love the stack")
        fb = db.unprocessed_feedback()
        assert len(fb) == 1 and fb[0]["verdict"] == "interested"
        db.mark_feedback_processed([fb[0]["id"]])
        assert not db.unprocessed_feedback()
        assert db.get_listing(id1).status == "interested"

        # runs bookkeeping
        rid = db.start_run("greenhouse")
        db.finish_run(rid, fetched=10, inserted=8, merged=2)
    os.unlink(path)
    print("db OK")

def test_seen_urls():
    fd, path = tempfile.mkstemp(suffix=".db"); os.close(fd); os.unlink(path)
    with Database(path) as db:
        assert not db.is_seen("https://x.example/1")
        db.mark_seen("https://x.example/1", "https://x.example/2", "")
        assert db.is_seen("https://x.example/1")
        assert db.is_seen("https://x.example/2")
        db.mark_seen("https://x.example/1")  # idempotent
        assert not db.is_seen("")
    os.unlink(path)
    print("seen urls OK")


def test_seen_backfill():
    """DBs from before the cache existed learn their stored URLs on open."""
    import sqlite3
    fd, path = tempfile.mkstemp(suffix=".db"); os.close(fd); os.unlink(path)
    with Database(path) as db:
        l = Listing(company="A", title="T", description="d",
                    url="https://x.example/main", source="s",
                    alt_urls=["https://x.example/mirror"])
        db.upsert_listing(l)
    conn = sqlite3.connect(path)
    conn.execute("DROP TABLE seen_urls")
    conn.commit(); conn.close()
    with Database(path) as db:
        assert db.is_seen("https://x.example/main")
        assert db.is_seen("https://x.example/mirror")
    os.unlink(path)
    print("seen backfill OK")


def test_concurrent_connections():
    """WAL mode: a second process-like connection can write while the
    first holds the file open (background judge + foreground collect)."""
    fd, path = tempfile.mkstemp(suffix=".db"); os.close(fd); os.unlink(path)
    db1 = Database(path)
    db2 = Database(path)
    try:
        mode = db1.conn.execute("PRAGMA journal_mode").fetchone()[0]
        assert mode == "wal"
        id1, _ = db1.upsert_listing(Listing(
            company="A", title="T", description="d",
            url="https://x.example/1", source="s"))
        db2.update_score(id1, 0.5, {}, "from second connection")
        db2.upsert_listing(Listing(company="B", title="T2", description="d",
                                   url="https://x.example/2", source="s"))
        assert db1.get_listing(id1).score == 0.5
        assert len(db1.all_listings()) == 2
    finally:
        db1.close(); db2.close()
        for suffix in ("", "-wal", "-shm"):
            try:
                os.unlink(path + suffix)
            except OSError:
                pass
    print("concurrent connections OK")


def test_migration():
    """Opening a DB created before tags/pros/cons existed adds the columns."""
    import sqlite3
    fd, path = tempfile.mkstemp(suffix=".db"); os.close(fd); os.unlink(path)
    with Database(path) as db:
        db.upsert_listing(Listing(company="A", title="T", description="d",
                                  url="https://x.example/1", source="s",
                                  tags=["Full-Time"]))
    conn = sqlite3.connect(path)
    for col in ("tags", "pros", "cons"):
        conn.execute(f"ALTER TABLE listings DROP COLUMN {col}")
    conn.commit(); conn.close()
    with Database(path) as db:   # migration restores the columns
        got = db.all_listings()[0]
        assert got.tags == [] and got.pros == [] and got.cons == []
        db.update_score(got.listing_id, 0.5, {}, "r",
                        pros=["good"], cons=["bad"])
        got = db.get_listing(got.listing_id)
        assert got.pros == ["good"] and got.cons == ["bad"]
    os.unlink(path)
    print("migration OK")

test_profile_roundtrip()
test_db()
test_concurrent_connections()
test_seen_urls()
test_seen_backfill()
test_migration()
print("ALL PHASE 1 TESTS PASSED")
