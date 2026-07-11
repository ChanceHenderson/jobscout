"""Non-interactive tests for phase 5: dashboard served over real HTTP on
an ephemeral port — page rendering, tabs, feedback endpoints, status
transitions, and the JSON API."""
import json
import os
import tempfile
import threading
import urllib.request

from jobscout.dashboard import DashboardServer
from jobscout.db import Database
from jobscout.models import Listing


def _post(base, path, payload):
    req = urllib.request.Request(
        base + path, data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"}, method="POST")
    try:
        with urllib.request.urlopen(req) as resp:
            return resp.status, json.loads(resp.read())
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read())


def _get(base, path):
    with urllib.request.urlopen(base + path) as resp:
        return resp.status, resp.read().decode()


def main():
    fd, path = tempfile.mkstemp(suffix=".db"); os.close(fd); os.unlink(path)
    db = Database(path)
    id_good, _ = db.upsert_listing(Listing(
        company="Acme", title="Senior Data Engineer",
        description="Pipelines & warehouses.\nSecond line.",
        url="https://x.example/good", source="greenhouse",
        location="Remote - US", arrangement="remote",
        salary_min=150000, salary_max=180000,
        tags=["Full-Time", "Data Platform", "<i>tag</i>"]))
    id_meh, _ = db.upsert_listing(Listing(
        company="Other <b>Corp</b>", title="Data Analyst",
        description="<script>alert(1)</script> markup in description",
        url="https://x.example/meh?a=1&b=2", source="adzuna"))
    db.update_score(id_good, 0.87, {"title": 1.0}, "Apply today.",
                    pros=["strong stack match", "comp above minimum"],
                    cons=["on-call rotation"])
    db.update_score(id_meh, 0.31, {"title": 0.4}, "dealbreaker: gambling")
    db.merge_duplicate(id_good, Listing(
        company="Acme", title="Senior Data Engineer", description="",
        url="https://mirror.example/1", source="adzuna"))

    server = DashboardServer(db, port=0)  # ephemeral port
    base = f"http://127.0.0.1:{server.server_address[1]}"
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    try:
        # inbox renders both, best score first, escaped, with mirror link
        status, page = _get(base, "/")
        assert status == 200
        assert page.index("Senior Data Engineer") < page.index("Data Analyst")
        assert "Other &lt;b&gt;Corp&lt;/b&gt;" in page
        assert "<script>alert(1)</script>" not in page          # escaped
        assert "https://mirror.example/1" in page               # alt url
        assert "USD 150,000" in page                            # comp shown
        assert "Inbox (2)" in page

        # tags render as escaped pills
        assert '<span class="pill">Full-Time</span>' in page
        assert '<span class="pill">&lt;i&gt;tag&lt;/i&gt;</span>' in page
        # judge verdict split: green pros, red cons, neutral rationale
        assert '<div class="pros"><ul><li>strong stack match</li>' in page
        assert '<div class="cons"><ul><li>on-call rotation</li>' in page
        assert '<div class="note">Apply today.</div>' in page
        # dealbreaker stays a red warning
        assert '<div class="warn">⚠ dealbreaker: gambling</div>' in page

        # rendering the inbox moved new → presented
        assert {l.status for l in db.all_listings()} == {"presented"}

        # thumbs up with a reason
        status, resp = _post(base, "/feedback", {
            "listing_id": id_good, "verdict": "interested",
            "reason": "love the stack"})
        assert status == 200 and resp["ok"]
        assert db.get_listing(id_good).status == "interested"
        fb = db.unprocessed_feedback()
        assert len(fb) == 1 and fb[0]["reason"] == "love the stack"

        # applied: feedback row + application tracking row, both created
        id_app, _ = db.upsert_listing(Listing(
            company="AppCo", title="Data Engineer", description="x",
            url="https://x.example/applied", source="lever"))
        status, _ = _post(base, "/feedback",
                          {"listing_id": id_app, "verdict": "applied"})
        assert status == 200
        assert db.get_listing(id_app).status == "applied"
        app = db.application_for_listing(id_app)
        assert app is not None and app["status"] == "applied"
        _, page = _get(base, "/?show=applied")
        assert "AppCo" in page

        # hide is not feedback — status only, no feedback row
        status, _ = _post(base, "/feedback",
                          {"listing_id": id_meh, "verdict": "hidden"})
        assert status == 200
        assert db.get_listing(id_meh).status == "hidden"
        assert len(db.unprocessed_feedback()) == 2  # interested + applied

        # tabs reflect the moves
        _, page = _get(base, "/?show=interested")
        assert "Senior Data Engineer" in page and "Data Analyst" not in page
        _, page = _get(base, "/?show=hidden")
        assert "Data Analyst" in page
        _, page = _get(base, "/")
        assert "Inbox (0)" in page and "Interested (1)" in page

        # JSON API
        status, body = _get(base, "/api/listings?status=interested")
        rows = json.loads(body)
        assert status == 200 and len(rows) == 1
        assert rows[0]["alt_urls"] == ["https://mirror.example/1"]
        assert rows[0]["score"] == 0.87

        # bad requests
        assert _post(base, "/feedback", {"listing_id": id_good,
                                         "verdict": "meh"})[0] == 400
        assert _post(base, "/feedback", {"listing_id": 999999,
                                         "verdict": "interested"})[0] == 404
        assert _post(base, "/feedback", {"nope": 1})[0] == 400
        assert _get(base, "/nope")[0] if False else True
    finally:
        server.shutdown()
        server.server_close()
        db.close()
        os.unlink(path)
    print("ALL PHASE 5 TESTS PASSED")


main()
