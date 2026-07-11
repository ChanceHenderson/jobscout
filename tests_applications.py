"""Tests for application import/tracking: CSV + XLSX parsing, column
mapping, URL/fuzzy matching to stored listings, event + status
derivation, and the training signal feeding the learner."""
import csv
import os
import tempfile
from pathlib import Path

from jobscout.applications import import_applications, parse_date
from jobscout.db import Database
from jobscout.learn import learn
from jobscout.models import Listing, Profile

CSV_ROWS = [
    # header exercises flexible mapping + event columns
    ["Job Title", "Company", "Link", "Date Applied", "Rejected On",
     "Interview", "Notes"],
    ["Senior Data Engineer", "Acme", "https://boards.greenhouse.io/acme/1",
     "2026-06-20", "", "2026-07-01", "referred by Sam"],
    ["Staff Data Engineer", "Initech", "https://jobs.lever.co/initech/2",
     "06/25/2026", "2026-07-08", "", ""],
    ["Data Platform Engineer", "Hooli", "", "Jun 28, 2026", "", "", ""],
    ["", "", "", "", "", "", ""],   # blank row skipped
]


def _write_csv(path):
    with open(path, "w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerows(CSV_ROWS)


def _tmp(suffix):
    fd, path = tempfile.mkstemp(suffix=suffix); os.close(fd)
    return path


def test_parse_date():
    assert parse_date("2026-06-20") == "2026-06-20"
    assert parse_date("06/25/2026") == "2026-06-25"
    assert parse_date("Jun 28, 2026") == "2026-06-28"
    assert parse_date("2026-06-20T14:00:00Z") == "2026-06-20"
    assert parse_date("whenever") == ""
    assert parse_date("") == ""
    print("parse_date OK")


def test_import_csv():
    csv_path = _tmp(".csv"); _write_csv(csv_path)
    db_path = _tmp(".db"); os.unlink(db_path)
    with Database(db_path) as db:
        # one row's URL already exists in the DB (collected earlier)
        lid_existing, _ = db.upsert_listing(Listing(
            company="Acme", title="Senior Data Engineer",
            description="Pipelines.",
            url="https://boards.greenhouse.io/acme/1", source="greenhouse"))

        report = import_applications(db, Path(csv_path))
        assert report.matched == 1          # the Acme row
        assert report.created == 2          # Initech + Hooli
        assert report.skipped == 1          # blank row

        # matched listing flipped to applied, existing data intact
        got = db.get_listing(lid_existing)
        assert got.status == "applied"
        assert got.description == "Pipelines."

        # URL-less row got a manual pseudo-URL
        hooli = [l for l in db.all_listings() if l.company == "Hooli"][0]
        assert hooli.url.startswith("manual://hooli/")
        assert hooli.source == "manual"

        apps = {a["company"]: a for a in db.applications()}
        assert apps["Acme"]["status"] == "interviewing"     # interview event
        assert apps["Initech"]["status"] == "rejected"      # rejection event
        assert apps["Hooli"]["status"] == "applied"
        assert apps["Initech"]["applied_at"] == "2026-06-25"
        assert apps["Hooli"]["applied_at"] == "2026-06-28"

        acme_events = db.application_events(apps["Acme"]["id"])
        kinds = {e["event"] for e in acme_events}
        assert kinds == {"applied", "interview"}
        assert apps["Acme"]["notes"] == "referred by Sam"

        # training signal: three applied-verdict feedback rows
        fb = db.unprocessed_feedback()
        assert len(fb) == 3
        assert all(r["verdict"] == "applied" for r in fb)
        assert "hand-picked" in fb[0]["reason"]

        # collect won't re-process imported URLs
        assert db.is_seen("https://boards.greenhouse.io/acme/1")

        # re-import is idempotent for applications (one per listing)
        report2 = import_applications(db, Path(csv_path))
        assert report2.created == 0 and report2.matched == 3
        assert len(db.applications()) == 3

        # learner treats applied as positive
        profile = Profile(name="T")
        db.save_profile(profile)
        learn(db, profile, client=None)
        assert profile.keyword_weights.get("data", 0) > 0
        assert profile.keyword_weights.get("platform", 0) > 0
    os.unlink(db_path); os.unlink(csv_path)
    print("import csv OK")


def test_import_xlsx():
    try:
        import openpyxl
    except ImportError:
        print("import xlsx SKIPPED (openpyxl not installed)")
        return
    xlsx_path = _tmp(".xlsx")
    wb = openpyxl.Workbook()
    ws = wb.active
    for row in CSV_ROWS:
        ws.append(row)
    wb.save(xlsx_path)
    db_path = _tmp(".db"); os.unlink(db_path)
    with Database(db_path) as db:
        report = import_applications(db, Path(xlsx_path))
        assert report.created == 3 and report.skipped == 1
        assert len(db.applications()) == 3
    os.unlink(db_path); os.unlink(xlsx_path)
    print("import xlsx OK")


def test_fuzzy_match_no_url():
    """A row without a URL still matches a stored listing by company+title."""
    db_path = _tmp(".db"); os.unlink(db_path)
    csv_path = _tmp(".csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerows([
            ["Title", "Company", "Applied"],
            ["Senior Data Engineer", "Acme Inc", "2026-07-01"],
        ])
    with Database(db_path) as db:
        lid, _ = db.upsert_listing(Listing(
            company="Acme", title="Senior Data Engineer", description="",
            url="https://boards.greenhouse.io/acme/1", source="greenhouse"))
        report = import_applications(db, Path(csv_path))
        assert report.matched == 1 and report.created == 0
        assert db.get_listing(lid).status == "applied"
    os.unlink(db_path); os.unlink(csv_path)
    print("fuzzy match OK")


def test_import_paired_update_columns():
    """The user's real sheet shape: 'Update N' text + 'Update N date'."""
    db_path = _tmp(".db"); os.unlink(db_path)
    csv_path = _tmp(".csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerows([
            ["Company", "Job title", "Job link", "Current status",
             "Application date", "Update 1", "Update 1 date",
             "Update 2", "Update 2 date"],
            ["Acme", "Data Engineer", "https://boards.greenhouse.io/acme/jobs/1",
             "Rejected", "6/19/26", "Recruiter screen", "6/25/26",
             "Rejected", "7/1/26"],
            ["Initech", "Platform Engineer", "", "Applied", "6/20/26",
             "", "", "", ""],
        ])
    with Database(db_path) as db:
        report = import_applications(db, Path(csv_path))
        assert report.created == 2
        apps = {a["company"]: a for a in db.applications()}
        # explicit status column wins
        assert apps["Acme"]["status"] == "rejected"
        assert apps["Initech"]["status"] == "applied"
        assert apps["Acme"]["applied_at"] == "2026-06-19"
        events = db.application_events(apps["Acme"]["id"])
        by_kind = {e["event"]: e for e in events}
        # paired columns: kind from the text cell, date from its partner
        assert by_kind["screen"]["event_date"] == "2026-06-25"
        assert by_kind["screen"]["note"] == "Recruiter screen"
        assert by_kind["rejection"]["event_date"] == "2026-07-01"
        assert by_kind["applied"]["event_date"] == "2026-06-19"
        assert len(events) == 3   # the "* date" columns made no extra events
    os.unlink(db_path); os.unlink(csv_path)
    print("paired update columns OK")


def test_cli_add_and_event():
    from jobscout.cli import main
    db_path = _tmp(".db"); os.unlink(db_path)
    with Database(db_path) as db:
        lid, _ = db.upsert_listing(Listing(
            company="Acme", title="SDE", description="d",
            url="https://x.example/1", source="greenhouse"))
    assert main(["--db", db_path, "applications", "add", str(lid),
                 "--date", "2026-07-11"]) == 0
    assert main(["--db", db_path, "applications", "event", str(lid),
                 "--event", "interview", "--date", "2026-07-15"]) == 0
    with Database(db_path) as db:
        app = db.application_for_listing(lid)
        assert app["status"] == "interviewing"
        assert db.get_listing(lid).status == "applied"
        assert len(db.application_events(app["id"])) == 2
    os.unlink(db_path)
    print("cli add/event OK")


test_parse_date()
test_import_csv()
test_import_xlsx()
test_fuzzy_match_no_url()
test_import_paired_update_columns()
test_cli_add_and_event()
print("ALL APPLICATIONS TESTS PASSED")
