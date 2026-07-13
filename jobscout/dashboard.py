"""Local review dashboard: stdlib HTTP server, no extra dependencies.

`jobscout serve` opens a single-user page on localhost showing scored
listings best-first — company, title, compensation, arrangement, link,
expandable description — with Interested / Reject / Hide actions and an
optional free-text reason. Interested/rejected verdicts land in the
feedback table (phase 6 learns from them, reasons included); hide just
tucks a listing away without teaching anything.

Single-threaded on purpose: one user, one SQLite connection, requests
handled sequentially.
"""
from __future__ import annotations

import html
import json
import re
from http.server import BaseHTTPRequestHandler, HTTPServer
from urllib.parse import parse_qs, urlparse

from .db import Database
from .models import Listing

DEFAULT_PORT = 8765
PAGE_SIZE = 30

TABS = {
    "inbox": ("Inbox", ("new", "presented")),
    "interested": ("Interested", ("interested",)),
    "submitted": ("Submitted", ("submitted",)),
    "applied": ("Applied", ("applied",)),
    "rejected": ("Rejected", ("rejected",)),
    "hidden": ("Hidden", ("hidden",)),
}

_STYLE = """
:root { color-scheme: light dark; font-family: system-ui, sans-serif; }
body { margin: 0 auto; max-width: 74rem; padding: 1rem; }
.controls { display: flex; gap: .5rem; flex-wrap: wrap; margin: 0 0 1rem;
            align-items: center; }
.controls input[type=search] { flex: 1; min-width: 14rem; padding: .4rem .6rem;
            border: 1px solid #8884; border-radius: .4rem;
            background: transparent; color: inherit; }
.controls select { padding: .35rem .4rem; border: 1px solid #8884;
            border-radius: .4rem; background: transparent; color: inherit; }
.pager { display: flex; gap: 1rem; justify-content: center; margin: 1rem 0;
         align-items: center; }
.breakdown { font-size: .8rem; opacity: .75; font-variant-numeric:
             tabular-nums; margin: .2rem 0; }
.desc-preview { font-size: .9rem; margin: .4rem 0; opacity: .9;
                line-height: 1.35; }
.comp-est { font-style: italic; opacity: .85; }
h1 { font-size: 1.2rem; } h1 small { font-weight: normal; opacity: .6; }
nav { display: flex; gap: .4rem; margin-bottom: 1rem; flex-wrap: wrap; }
nav a { padding: .3rem .8rem; border-radius: 1rem; text-decoration: none;
        border: 1px solid #8884; color: inherit; }
nav a.active { background: #4a7dff; color: #fff; border-color: #4a7dff; }
.card { border: 1px solid #8884; border-radius: .5rem; padding: .8rem 1rem;
        margin-bottom: .8rem; transition: opacity .3s; }
.card.done { opacity: 0; }
.head { display: flex; align-items: baseline; gap: .6rem; flex-wrap: wrap; }
.score { font-weight: bold; font-variant-numeric: tabular-nums;
         padding: .1rem .45rem; border-radius: .4rem; background: #8882; }
.score.hi { background: #2e7d3222; color: #43a047; }
.score.lo { background: #8882; opacity: .7; }
.badge { font-size: .75rem; padding: .1rem .5rem; border-radius: .8rem;
         background: #8882; text-transform: uppercase; letter-spacing: .03em; }
.badge.remote { background: #2e7d3222; color: #43a047; }
.badge.hybrid { background: #f9a82522; color: #f9a825; }
.badge.onsite { background: #e5393522; color: #e53935; }
.meta { font-size: .85rem; opacity: .75; margin: .3rem 0; }
.pills { display: flex; gap: .3rem; flex-wrap: wrap; margin: .3rem 0; }
.pill { font-size: .72rem; padding: .08rem .5rem; border-radius: .8rem;
        border: 1px solid #8884; opacity: .85; }
.warn { font-size: .85rem; color: #e53935; margin: .3rem 0; }
.note { font-size: .88rem; margin: .35rem 0; font-style: italic; }
.pros, .cons { font-size: .85rem; margin: .15rem 0; }
.pros li { color: #43a047; } .cons li { color: #e53935; }
.pros ul, .cons ul { margin: .1rem 0; padding-left: 1.3rem; }
details { margin: .4rem 0; }
details summary { cursor: pointer; opacity: .8; font-size: .9rem; }
details pre { white-space: pre-wrap; font-family: inherit; font-size: .9rem;
              max-height: 24rem; overflow-y: auto; padding: .5rem;
              background: #8881; border-radius: .4rem; }
.actions { display: flex; gap: .5rem; align-items: center; flex-wrap: wrap;
           margin-top: .5rem; }
.actions input { flex: 1; min-width: 10rem; padding: .35rem .5rem;
                 border: 1px solid #8884; border-radius: .4rem;
                 background: transparent; color: inherit; }
button { padding: .35rem .8rem; border-radius: .4rem; border: 1px solid #8884;
         background: transparent; color: inherit; cursor: pointer; }
button:hover { background: #8882; }
button.yes { border-color: #43a047; color: #43a047; }
button.no { border-color: #e53935; color: #e53935; }
.alts { font-size: .8rem; opacity: .7; }
.empty { text-align: center; opacity: .6; padding: 3rem 0; }
"""

_SCRIPT = """
async function fb(id, verdict) {
  const reason = document.getElementById('reason-' + id).value;
  await fetch('/feedback', {
    method: 'POST',
    headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({listing_id: id, verdict: verdict, reason: reason})
  });
  const el = document.getElementById('card-' + id);
  el.classList.add('done');
  setTimeout(() => el.remove(), 300);
}
async function applyTo(id) {
  const btn = document.getElementById('apply-' + id);
  btn.disabled = true; btn.textContent = 'Opening browser…';
  const sel = document.getElementById('url-' + id);
  const body = {listing_id: id};
  if (sel) body.url = sel.value;
  const resp = await fetch('/apply', {
    method: 'POST',
    headers: {'Content-Type': 'application/json'},
    body: JSON.stringify(body)
  });
  if (resp.ok) {
    const el = document.getElementById('card-' + id);
    el.classList.add('done');
    setTimeout(() => el.remove(), 300);
  } else {
    const err = await resp.json();
    btn.disabled = false; btn.textContent = '🚀 Apply';
    alert('Apply failed: ' + (err.error || resp.status));
  }
}
"""


_SOURCE_LABELS = [
    ("boards.greenhouse.io", "Greenhouse"), ("greenhouse.io", "Greenhouse"),
    ("lever.co", "Lever"), ("ashbyhq.com", "Ashby"),
    ("smartrecruiters.com", "SmartRecruiters"), ("indeed.", "Indeed"),
    ("linkedin.", "LinkedIn"), ("adzuna.", "Adzuna"),
    ("ziprecruiter.", "ZipRecruiter"), ("glassdoor.", "Glassdoor"),
    ("dice.", "Dice"), ("remoteok.", "RemoteOK"),
    ("weworkremotely.", "WeWorkRemotely"), ("remotive.", "Remotive"),
    ("usajobs.", "USAJobs"), ("news.ycombinator.", "HackerNews"),
    ("myworkdayjobs.", "Workday"), ("icims.", "iCIMS"),
    ("paylocity.", "Paylocity"), ("google.", "Google"),
    ("bamboohr.", "BambooHR"), ("jobvite.", "Jobvite"),
]


def source_label(url: str) -> str:
    """Short human name for a listing/mirror URL (host-based)."""
    u = (url or "").lower()
    for needle, name in _SOURCE_LABELS:
        if needle in u:
            return name
    m = re.search(r"https?://(?:www\.)?([^./]+)\.", u)
    return m.group(1).capitalize() if m else "link"


def _facts_html(facts: dict | None) -> str:
    from .companyinfo import facts_line
    line = facts_line(facts)
    return f" · {html.escape(line)}" if line else ""


def _fmt_comp(l: Listing) -> str:
    est = "salary-estimated" in l.tags
    if l.salary_min and l.salary_max:
        s = f"{l.salary_currency} {l.salary_min:,} – {l.salary_max:,}"
    elif l.salary_max or l.salary_min:
        s = f"{l.salary_currency} {(l.salary_max or l.salary_min):,}"
    elif l.salary_raw:
        s = l.salary_raw
    else:
        return "comp not listed"
    return f"~{s} (estimated)" if est else s


_BREAKDOWN_LABELS = {"title": "title", "semantic": "sem", "history": "hist",
                     "skills": "skills", "salary": "sal",
                     "arrangement": "arr", "location": "loc",
                     "keywords": "kw", "llm": "llm", "mech": "mech"}


def _fmt_breakdown(bd: dict) -> str:
    parts = [f"{_BREAKDOWN_LABELS.get(k, k)} {v:.2f}"
             for k, v in bd.items() if k in _BREAKDOWN_LABELS]
    return " · ".join(parts)


def _render_card(l: Listing, app_note: str = "",
                 facts: dict | None = None) -> str:
    e = html.escape
    score = f"{l.score:.2f}" if l.score is not None else "—"
    score_cls = "hi" if (l.score or 0) >= 0.7 else ("lo" if (l.score or 0) < 0.4 else "")
    desc = e(l.description or "(no description)")
    # decision-relevant facts without clicking: a real preview block plus
    # the score breakdown; <details> still holds the full text
    preview = e(" ".join((l.description or "").split())[:420])
    if len(l.description or "") > 420:
        preview += "…"
    breakdown = ""
    if l.score_breakdown:
        breakdown = f'<div class="breakdown">{e(_fmt_breakdown(l.score_breakdown))}</div>'
    alts = ""
    if l.alt_urls:
        links = " · ".join(f'<a href="{e(u)}" target="_blank">mirror {i+1}</a>'
                           for i, u in enumerate(l.alt_urls))
        alts = f'<div class="alts">also posted at: {links}</div>'

    # company reputation notes (unverified) show as a warning line
    facts_note = ""
    if facts and facts.get("notes"):
        facts_note = f'<div class="warn">⚠ {e(facts["notes"])}</div>'

    # dealbreaker/filter flags stay red; the LLM's overall take is neutral
    rationale = ""
    if l.rationale:
        cls = "warn" if l.rationale.startswith(("dealbreaker", "filtered")) \
            else "note"
        prefix = "⚠ " if cls == "warn" else ""
        rationale = f'<div class="{cls}">{prefix}{e(l.rationale)}</div>'
    verdict = ""
    if l.pros:
        items = "".join(f"<li>{e(p)}</li>" for p in l.pros)
        verdict += f'<div class="pros"><ul>{items}</ul></div>'
    if l.cons:
        items = "".join(f"<li>{e(c)}</li>" for c in l.cons)
        verdict += f'<div class="cons"><ul>{items}</ul></div>'
    pills = ""
    pill_items = list(l.tags[:10])
    if l.resume:
        pill_items.insert(0, f"resume: {l.resume}")
    if pill_items:
        pills = '<div class="pills">' + "".join(
            f'<span class="pill">{e(t)}</span>' for t in pill_items) + "</div>"

    # autofill outcome (Submitted tab): what was filled, what needs the user
    note_html = ""
    if app_note:
        cls = "warn" if "NEEDS YOU" in app_note else "note"
        note_html = f'<div class="{cls}">{e(app_note)}</div>'

    apply_btn = ""
    if l.status == "interested":
        picker = ""
        if l.alt_urls:
            # canonical first, then each mirror, labeled by source
            opts = [(l.url, source_label(l.url) + " (primary)")]
            opts += [(u, source_label(u)) for u in l.alt_urls]
            picker = (f'<select id="url-{l.listing_id}">' + "".join(
                f'<option value="{e(u)}">{e(lbl)}</option>'
                for u, lbl in opts) + "</select>")
        apply_btn = (picker +
                     f'<button class="yes" id="apply-{l.listing_id}" '
                     f'onclick="applyTo({l.listing_id})">🚀 Apply</button>')
    return f"""
<div class="card" id="card-{l.listing_id}">
  <div class="head">
    <span class="score {score_cls}">{score}</span>
    <b>{e(l.company)}</b> — {e(l.title)}
    <span class="badge {e(l.arrangement)}">{e(l.arrangement)}</span>
  </div>
  <div class="meta">{e(l.location or "location unknown")} · {e(_fmt_comp(l))}
    · via {e(l.source)}{" · posted " + e(l.posted_at[:10]) if l.posted_at else ""}{_facts_html(facts)}</div>
  {breakdown}
  {pills}
  {facts_note}
  {rationale}
  {note_html}
  {verdict}
  <div class="desc-preview">{preview}</div>
  <details><summary>full description</summary><pre>{desc}</pre></details>
  <div class="actions">
    <a href="{e(l.url)}" target="_blank"><button>View posting ↗</button></a>
    <input id="reason-{l.listing_id}" placeholder="reason (optional — the learner reads it)">
    {apply_btn}
    <button class="yes" onclick="fb({l.listing_id}, 'interested')">👍 Interested</button>
    <button class="yes" onclick="fb({l.listing_id}, 'applied')">✅ Applied</button>
    <button class="no" onclick="fb({l.listing_id}, 'rejected')">👎 Reject</button>
    <button onclick="fb({l.listing_id}, 'hidden')">Hide</button>
  </div>
  {alts}
</div>"""


def _apply_filters(rows: list[Listing], params: dict) -> list[Listing]:
    q = (params.get("q") or "").lower().strip()
    if q:
        rows = [l for l in rows
                if q in l.company.lower() or q in l.title.lower()
                or q in l.description.lower()
                or any(q in t.lower() for t in l.tags)]
    arr = params.get("arr") or ""
    if arr:
        rows = [l for l in rows if l.arrangement == arr]
    src = params.get("src") or ""
    if src:
        rows = [l for l in rows if l.source == src
                or l.source.startswith(src + ":")]
    try:
        min_score = float(params.get("min_score") or 0)
    except ValueError:
        min_score = 0.0
    if min_score > 0:
        rows = [l for l in rows if (l.score or 0) >= min_score]
    return rows


def _render_page(db: Database, params: dict) -> str:
    tab = params.get("show") or "inbox"
    tab = tab if tab in TABS else "inbox"
    statuses = TABS[tab][1]
    all_rows = db.all_listings()
    tab_rows = [l for l in all_rows if l.status in statuses]
    rows = _apply_filters(tab_rows, params)

    counts = {key: sum(1 for l in all_rows if l.status in stats)
              for key, (_, stats) in TABS.items()}
    nav = "".join(
        f'<a href="/?show={key}" class="{"active" if key == tab else ""}">'
        f'{label} ({counts[key]})</a>'
        for key, (label, _) in TABS.items())

    # controls: search + filters, preserved across tab clicks via GET
    e = html.escape
    sources = sorted({l.source.split(":")[0] for l in tab_rows})
    src_opts = "".join(
        f'<option value="{e(s)}" '
        f'{"selected" if params.get("src") == s else ""}>{e(s)}</option>'
        for s in sources)
    arr_opts = "".join(
        f'<option value="{a}" '
        f'{"selected" if params.get("arr") == a else ""}>{a}</option>'
        for a in ("remote", "hybrid", "onsite", "unknown"))
    score_opts = "".join(
        f'<option value="{v}" '
        f'{"selected" if params.get("min_score") == v else ""}>&ge; {v}</option>'
        for v in ("0.5", "0.6", "0.7", "0.8"))
    controls = f"""
<form class="controls" method="get" action="/">
  <input type="hidden" name="show" value="{tab}">
  <input type="search" name="q" placeholder="search company, title, text, tags…"
         value="{e(params.get('q') or '')}">
  <select name="arr"><option value="">any arrangement</option>{arr_opts}</select>
  <select name="src"><option value="">any source</option>{src_opts}</select>
  <select name="min_score"><option value="">any score</option>{score_opts}</select>
  <button type="submit">Filter</button>
  <a href="/?show={tab}"><button type="button">Clear</button></a>
</form>"""

    # pagination
    try:
        page_no = max(1, int(params.get("page") or 1))
    except ValueError:
        page_no = 1
    pages = max(1, (len(rows) + PAGE_SIZE - 1) // PAGE_SIZE)
    page_no = min(page_no, pages)
    start = (page_no - 1) * PAGE_SIZE
    page_rows = rows[start:start + PAGE_SIZE]

    def _link(n: int, text: str) -> str:
        keep = {k: v for k, v in params.items() if v and k != "page"}
        keep["show"], keep["page"] = tab, str(n)
        qs = "&".join(f"{k}={html.escape(str(v))}" for k, v in keep.items())
        return f'<a href="/?{qs}">{text}</a>'

    pager = ""
    if pages > 1:
        prev_link = _link(page_no - 1, "&larr; prev") if page_no > 1 else ""
        next_link = _link(page_no + 1, "next &rarr;") if page_no < pages else ""
        pager = (f'<div class="pager">{prev_link}'
                 f'<span>page {page_no} / {pages}</span>{next_link}</div>')

    notes: dict[int, str] = {}
    if tab == "submitted":
        notes = {a["listing_id"]: a["notes"] or ""
                 for a in db.applications()}
    from .normalize import normalize_company
    all_facts = db.all_company_facts()
    cards = "\n".join(
        _render_card(l, notes.get(l.listing_id, ""),
                     all_facts.get(normalize_company(l.company)))
        for l in page_rows) if page_rows else \
        '<div class="empty">Nothing here. Run <code>jobscout collect</code>' \
        ' and <code>jobscout score</code>.</div>'

    # everything the inbox page has shown is no longer "new"
    if tab == "inbox":
        for l in page_rows:
            if l.status == "new":
                db.set_status(l.listing_id, "presented")

    filtered_note = f" · {len(rows)} match filters" \
        if len(rows) != len(tab_rows) else ""
    return f"""<!doctype html><html><head><meta charset="utf-8">
<title>JobScout</title><style>{_STYLE}</style></head><body>
<h1>JobScout <small>{len(tab_rows)} listings{filtered_note} · best fit
first</small></h1>
<nav>{nav}</nav>
{controls}
{cards}
{pager}
<script>{_SCRIPT}</script>
</body></html>"""


def _launch_apply(db_path: str, listing_id: int, url: str = "") -> None:
    """Spawn `jobscout apply` detached so filling (browser + LLM, tens of
    seconds) never blocks the single-threaded dashboard. The subprocess
    owns the browser window and updates the application notes when done."""
    import subprocess
    import sys
    flags = 0
    if sys.platform == "win32":
        flags = subprocess.CREATE_NEW_CONSOLE  # visible progress + report
    cmd = [sys.executable, "-m", "jobscout.cli", "--db", db_path,
           "apply", str(listing_id)]
    if url:
        cmd += ["--url", url]
    subprocess.Popen(cmd, creationflags=flags)


class DashboardHandler(BaseHTTPRequestHandler):
    server: "DashboardServer"

    def log_message(self, *args):  # quiet
        pass

    def _send(self, code: int, body: str, ctype: str = "text/html") -> None:
        data = body.encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", f"{ctype}; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        url = urlparse(self.path)
        if url.path == "/":
            params = {k: v[0] for k, v in parse_qs(url.query).items()}
            self._send(200, _render_page(self.server.db, params))
        elif url.path == "/api/listings":
            status = parse_qs(url.query).get("status", [None])[0]
            rows = self.server.db.all_listings(status=status)
            payload = [{
                "id": l.listing_id, "company": l.company, "title": l.title,
                "location": l.location, "arrangement": l.arrangement,
                "salary_min": l.salary_min, "salary_max": l.salary_max,
                "salary_raw": l.salary_raw, "url": l.url,
                "alt_urls": l.alt_urls, "tags": l.tags, "score": l.score,
                "score_breakdown": l.score_breakdown, "status": l.status,
                "rationale": l.rationale, "pros": l.pros, "cons": l.cons,
                "source": l.source, "posted_at": l.posted_at,
            } for l in rows]
            self._send(200, json.dumps(payload), "application/json")
        else:
            self._send(404, "not found", "text/plain")

    def do_POST(self):
        path = urlparse(self.path).path
        if path == "/apply":
            self._handle_apply()
            return
        if path != "/feedback":
            self._send(404, "not found", "text/plain")
            return
        length = int(self.headers.get("Content-Length", 0))
        try:
            body = json.loads(self.rfile.read(length) or b"{}")
            listing_id = int(body["listing_id"])
            verdict = body["verdict"]
            reason = str(body.get("reason", ""))[:2000]
        except (ValueError, KeyError, json.JSONDecodeError):
            self._send(400, '{"error": "bad request"}', "application/json")
            return
        if verdict not in ("interested", "applied", "rejected", "hidden"):
            self._send(400, '{"error": "bad verdict"}', "application/json")
            return
        db = self.server.db
        if db.get_listing(listing_id) is None:
            self._send(404, '{"error": "no such listing"}', "application/json")
            return
        if verdict == "hidden":
            db.set_status(listing_id, "hidden")  # not a training signal
        else:
            db.add_feedback(listing_id, verdict, reason)
            if verdict == "applied":  # start tracking the application too
                from datetime import date
                app_id = db.add_application(listing_id, date.today().isoformat())
                db.add_application_event(app_id, "applied",
                                         date.today().isoformat())
        self._send(200, '{"ok": true}', "application/json")


    def _handle_apply(self):
        length = int(self.headers.get("Content-Length", 0))
        try:
            body = json.loads(self.rfile.read(length) or b"{}")
            listing_id = int(body["listing_id"])
            chosen = body.get("url") or ""
        except (ValueError, KeyError, json.JSONDecodeError):
            self._send(400, '{"error": "bad request"}', "application/json")
            return
        db = self.server.db
        listing = db.get_listing(listing_id)
        if listing is None:
            self._send(404, '{"error": "no such listing"}', "application/json")
            return
        # only honor a URL that actually belongs to this listing
        if chosen and chosen not in (listing.url, *listing.alt_urls):
            chosen = ""
        profile = db.load_profile()
        if profile is None or not profile.applicant:
            self._send(409, '{"error": "no application details on file - '
                            'run: jobscout profile applicant"}',
                       "application/json")
            return
        # the subprocess records status/feedback/tracking itself; here we
        # only launch it and answer fast
        self.server.launch_apply(str(db.path), listing_id, chosen)
        self._send(200, '{"ok": true}', "application/json")


class DashboardServer(HTTPServer):
    def __init__(self, db: Database, port: int = DEFAULT_PORT):
        super().__init__(("127.0.0.1", port), DashboardHandler)
        self.db = db
        self.launch_apply = _launch_apply  # swappable in tests


def serve(db: Database, port: int = DEFAULT_PORT,
          open_browser: bool = True) -> None:
    server = DashboardServer(db, port)
    url = f"http://127.0.0.1:{server.server_address[1]}/"
    print(f"JobScout dashboard: {url}  (Ctrl+C to stop)")
    if open_browser:
        import webbrowser
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopped.")
    finally:
        server.server_close()
