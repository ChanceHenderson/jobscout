"""Tests for the collection funnel report (jobscout stats)."""
import os
import tempfile

from jobscout.db import Database
from jobscout.models import Listing
from jobscout.stats import _drop_bucket, build_report


def _tmp_db():
    fd, path = tempfile.mkstemp(suffix=".db"); os.close(fd); os.unlink(path)
    return path


def test_drop_bucket():
    assert _drop_bucket("filtered: stale: posted 9d ago (limit 1d)") == \
        "filter: stale (past date window)"
    assert _drop_bucket("filtered: onsite, not remote") == \
        "filter: onsite, not remote"
    assert _drop_bucket("filtered: outside the US (Brazil)") == \
        "filter: outside the US"
    assert _drop_bucket("filtered: contract/temp role") == \
        "filter: contract/temp"
    assert _drop_bucket("filtered: closed: no longer on the company board") \
        == "filter: posting closed"
    assert _drop_bucket("auto-culled (< 0.50): weak fit") == \
        "auto-culled (judge < threshold)"
    assert _drop_bucket("dealbreaker: security clearance") == "dealbreaker"
    assert _drop_bucket("") == "(no reason recorded)"
    assert _drop_bucket("loved the stack") == "user/LLM verdict"
    print("drop_bucket OK")


def test_report_math():
    path = _tmp_db()
    with Database(path) as db:
        # 3 adzuna: 1 live scored, 2 filtered; 1 greenhouse live scored
        specs = [
            ("adzuna", "presented", 0.72, ""),
            ("adzuna", "hidden", 0.60, "filtered: onsite, not remote"),
            ("adzuna", "hidden", None, "filtered: stale: posted 9d ago"),
            ("greenhouse", "presented", 0.81, ""),
        ]
        for i, (src, status, score, rat) in enumerate(specs):
            lid, _ = db.upsert_listing(Listing(
                company=f"Co{i}", title="Data Engineer", description="d",
                url=f"https://x.example/{i}", source=src))
            if score is not None:
                db.update_score(lid, score, {"title": 1.0}, rat)
            db.set_status(lid, status)
            if status == "hidden" and rat:
                db.mark_filtered(lid, rat.split(":", 1)[1].strip())
        # a completed run with the new funnel columns
        rid = db.start_run("adzuna")
        db.finish_run(rid, fetched=1432, inserted=1, merged=23,
                      filtered=305, seen=1100)

        report = build_report(db)
        assert "adzuna" in report and "greenhouse" in report
        assert "filter: onsite, not remote" in report
        assert "filter: stale (past date window)" in report
        # latest-run funnel row surfaces the persisted filtered/seen counts
        assert "1432" in report and "305" in report
        # single-aggregator dependence verdict fires (3 adzuna vs 1 gh)
        assert "single-aggregator dependence" in report
    os.unlink(path)
    print("report math OK")


def test_run_columns_migrate():
    """Old DBs without filtered/seen columns get them on open."""
    import sqlite3
    path = _tmp_db()
    with Database(path) as db:
        rid = db.start_run("adzuna")
        db.finish_run(rid, 10, 5, 2, filtered=3, seen=0)
    conn = sqlite3.connect(path)
    for col in ("filtered", "seen"):
        conn.execute(f"ALTER TABLE runs DROP COLUMN {col}")
    conn.commit(); conn.close()
    with Database(path) as db:   # migration restores them
        runs = db.recent_runs()
        assert runs and "filtered" in runs[0]
        # build_report must not crash on rows missing the new data
        build_report(db)
    os.unlink(path)
    print("run columns migrate OK")


test_drop_bucket()
test_report_math()
test_run_columns_migrate()
print("ALL STATS TESTS PASSED")
