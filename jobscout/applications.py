"""Application tracking import: bring a spreadsheet of hand-tracked job
applications into JobScout.

Each row becomes (1) a listing (matched to an existing one by canonical
URL, then fuzzy company+title; created as source="manual" otherwise) with
status "applied", (2) an application row with its dated events (rejection,
interview, offer, …), and (3) an "applied" feedback record — these are
hand-picked jobs, the strongest positive training signal the learner
gets. Imported URLs are marked seen so collect won't re-process them.

Column mapping is by header, case-insensitive: title/role/position,
company/employer, url/link, a column containing "appli" (+optional
"date") for the application date, "status", "notes", and any column
whose header mentions reject/interview/offer/screen/response becomes a
dated event when the cell has a value.
"""
from __future__ import annotations

import csv
import re
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Optional

from .db import Database
from .dedup import DedupIndex
from .models import Listing
from .normalize import canonical_url_key, normalize_listing
from .sources.base import PoliteSession, strip_html

_DATE_FORMATS = ("%Y-%m-%d", "%m/%d/%Y", "%m/%d/%y", "%d/%m/%Y",
                 "%b %d, %Y", "%b %d %Y", "%d %b %Y", "%B %d, %Y",
                 "%Y/%m/%d", "%m-%d-%Y")

EVENT_NEEDLES = ("reject", "interview", "offer", "screen", "response",
                 "update", "follow")

# event kind → application status it implies, in escalating priority
_STATUS_RANK = {"applied": 0, "response": 1, "screen": 2, "interview": 3,
                "offer": 4, "rejection": 5}


def duplicate_application(db: Database, listing: Listing) -> Optional[dict]:
    """An existing application to the same company + near-identical title,
    so the pipeline can hard-block re-applying (mis-sent duplicates read
    badly to employers). Matches on normalized company + fuzzy title."""
    from rapidfuzz import fuzz  # noqa: PLC0415
    from .normalize import normalize_company  # noqa: PLC0415
    target_co = normalize_company(listing.company)
    target_title = listing.title.lower().strip()
    for app in db.applications():
        if app["listing_id"] == listing.listing_id:
            return app       # literally this listing already tracked
        if normalize_company(app.get("company", "")) != target_co:
            continue
        if fuzz.token_sort_ratio(
                app.get("title", "").lower(), target_title) >= 88:
            return app
    return None


def parse_date(raw: str) -> str:
    """Best-effort → ISO date string; unparseable values return ''. """
    raw = (raw or "").strip()
    if not raw:
        return ""
    try:
        return datetime.fromisoformat(raw.replace("Z", "+00:00")) \
            .date().isoformat()
    except ValueError:
        pass
    for fmt in _DATE_FORMATS:
        try:
            return datetime.strptime(raw, fmt).date().isoformat()
        except ValueError:
            continue
    return ""


def load_rows(path: Path) -> tuple[list[str], list[dict]]:
    """Read a .csv or .xlsx into (headers, rows-as-dicts)."""
    if path.suffix.lower() in (".xlsx", ".xlsm"):
        try:
            import openpyxl  # noqa: PLC0415
        except ImportError as e:
            raise RuntimeError(
                "reading Excel needs openpyxl — pip install -e .[imports] "
                "(or export the sheet as CSV)") from e
        wb = openpyxl.load_workbook(path, read_only=True, data_only=True)
        try:
            it = wb.active.iter_rows(values_only=True)
            headers = [str(h).strip() if h is not None else ""
                       for h in next(it, [])]
            rows = []
            for values in it:
                row = {headers[i]: ("" if v is None else str(v).strip())
                       for i, v in enumerate(values) if i < len(headers)}
                rows.append(row)
            return headers, rows
        finally:
            wb.close()  # read-only mode holds the file open otherwise
    with open(path, newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        headers = reader.fieldnames or []
        return list(headers), [dict(r) for r in reader]


def _find_col(headers: list[str], *needles: str) -> str:
    for h in headers:
        hl = h.lower()
        if any(n in hl for n in needles):
            return h
    return ""


def _event_kind(text: str) -> str:
    tl = text.lower()
    if "reject" in tl or "declin" in tl or "not moving" in tl:
        return "rejection"
    if "interview" in tl:
        return "interview"
    if "offer" in tl:
        return "offer"
    if "screen" in tl or "phone" in tl:
        return "screen"
    return "response"


@dataclass
class ImportReport:
    created: int = 0          # new manual listings
    matched: int = 0          # rows matched to listings already stored
    events: int = 0
    skipped: int = 0          # unusable rows (no title+company)
    errors: list[str] = field(default_factory=list)

    def summary(self) -> str:
        lines = [f"Imported {self.created + self.matched} applications "
                 f"({self.created} new listings, {self.matched} matched to "
                 f"stored listings), {self.events} events recorded, "
                 f"{self.skipped} rows skipped."]
        lines += [f"  ! {e}" for e in self.errors[:10]]
        lines.append("These count as hand-picked positives — run "
                     "`jobscout learn` to fold them into your profile.")
        return "\n".join(lines)


def _slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-") or "x"


# ---------- description backfill ----------

_GH_JOB = re.compile(
    r"(?:boards|job-boards)\.greenhouse\.io/([\w-]+)/jobs/(\d+)", re.I)
_LEVER_JOB = re.compile(
    r"jobs\.(?:eu\.)?lever\.co/([\w-]+)/([0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12})",
    re.I)
_SR_JOB = re.compile(r"jobs\.smartrecruiters\.com/([\w-]+)/(\d+)", re.I)
_ASHBY_JOB = re.compile(r"jobs\.ashbyhq\.com/([\w.%-]+)/([0-9a-f-]{36})", re.I)

_MIN_DESC = 100  # descriptions shorter than this are worth backfilling


@dataclass
class BackfillReport:
    updated: int = 0
    gone: int = 0          # posting no longer exists at the source
    unsupported: int = 0   # URL isn't a recognizable single-ATS-job link
    skipped: int = 0       # already has a real description

    def summary(self) -> str:
        return (f"Backfilled {self.updated} descriptions; {self.gone} "
                f"postings gone from their source; {self.unsupported} "
                f"URLs not fetchable; {self.skipped} already had text.\n"
                "Re-run `jobscout score --rescore` so embeddings and the "
                "history centroid use the new text.")


def _fetch_details(http: PoliteSession, url: str,
                   ashby_boards: dict) -> Optional[dict] | str:
    """→ {description, location?, salary_raw?} | 'gone' | 'unsupported'."""
    m = _GH_JOB.search(url)
    if m:
        data = http.get_json(
            f"https://boards-api.greenhouse.io/v1/boards/{m.group(1).lower()}"
            f"/jobs/{m.group(2)}")
        if not data or not data.get("content"):
            return "gone"
        return {"description": strip_html(data["content"]),
                "location": (data.get("location") or {}).get("name", "")}
    m = _LEVER_JOB.search(url)
    if m:
        data = http.get_json(
            f"https://api.lever.co/v0/postings/{m.group(1).lower()}"
            f"/{m.group(2).lower()}")
        if not data or not isinstance(data, dict):
            return "gone"
        return {"description": data.get("descriptionPlain", "") or "",
                "location": (data.get("categories") or {}).get("location", "")}
    m = _SR_JOB.search(url)
    if m:
        data = http.get_json(
            f"https://api.smartrecruiters.com/v1/companies/"
            f"{m.group(1)}/postings/{m.group(2)}")
        if not data:
            return "gone"
        sections = (data.get("jobAd") or {}).get("sections") or {}
        text = "\n\n".join(
            strip_html((sections.get(k) or {}).get("text", ""))
            for k in ("companyDescription", "jobDescription",
                      "qualifications", "additionalInformation"))
        return {"description": text.strip()}
    m = _ASHBY_JOB.search(url)
    if m:
        slug = m.group(1).lower()
        if slug not in ashby_boards:  # one board fetch per company per run
            ashby_boards[slug] = http.get_json(
                f"https://api.ashbyhq.com/posting-api/job-board/{slug}")
        board = ashby_boards[slug]
        if not board or "jobs" not in board:
            return "gone"
        want = canonical_url_key(url)
        for job in board["jobs"]:
            if canonical_url_key(job.get("jobUrl", "")) == want \
                    or m.group(2) in (job.get("jobUrl") or ""):
                return {"description": job.get("descriptionPlain")
                        or strip_html(job.get("descriptionHtml", "")),
                        "location": job.get("location", "") or ""}
        return "gone"
    return "unsupported"


def backfill_descriptions(db: Database,
                          http: Optional[PoliteSession] = None
                          ) -> BackfillReport:
    """Fetch real posting text for tracked applications whose listings
    lack a description (spreadsheet imports carry title/company only).
    Stale embeddings are dropped so the next score run re-embeds."""
    http = http or PoliteSession()
    report = BackfillReport()
    ashby_boards: dict = {}
    app_listing_ids = {a["listing_id"] for a in db.applications()}

    for lid in sorted(app_listing_ids):
        listing = db.get_listing(lid)
        if listing is None:
            continue
        if len(listing.description) >= _MIN_DESC:
            report.skipped += 1
            continue
        result = None
        for url in [listing.url, *listing.alt_urls]:
            got = _fetch_details(http, url, ashby_boards)
            if isinstance(got, dict):
                result = got
                break
            if got == "gone":
                result = "gone"
        if isinstance(result, dict) and result.get("description"):
            listing.description = result["description"]
            if result.get("location") and not listing.location:
                listing.location = result["location"]
            normalize_listing(listing)   # salary/arrangement from new text
            db.upsert_listing(listing)   # URL matches → refresh in place
            db.delete_embeddings(lid)
            report.updated += 1
        elif result == "gone":
            report.gone += 1
        else:
            report.unsupported += 1
    return report


def import_applications(db: Database, path: Path) -> ImportReport:
    report = ImportReport()
    headers, rows = load_rows(path)
    if not headers:
        report.errors.append("no header row found")
        return report

    col_title = _find_col(headers, "title", "role", "position")
    col_company = _find_col(headers, "company", "employer")
    col_url = _find_col(headers, "url", "link")
    col_applied = _find_col(headers, "appli")   # applied / application date
    col_status = _find_col(headers, "status")
    col_notes = _find_col(headers, "note")
    event_cols = [h for h in headers
                  if h not in (col_title, col_company, col_url, col_applied,
                               col_status, col_notes)
                  and any(n in h.lower() for n in EVENT_NEEDLES)]
    if not col_title or not col_company:
        report.errors.append(
            f"couldn't find title/company columns in: {headers}")
        return report

    by_key = {canonical_url_key(l.url): l for l in db.all_listings()}
    index = DedupIndex(list(by_key.values()))

    for row in rows:
        title = (row.get(col_title) or "").strip()
        company = (row.get(col_company) or "").strip()
        if not title or not company:
            report.skipped += 1
            continue
        url = (row.get(col_url) or "").strip() if col_url else ""
        applied_at = parse_date(row.get(col_applied, "")) if col_applied else ""

        # match: canonical URL first, fuzzy company+title second
        listing = by_key.get(canonical_url_key(url)) if url else None
        if listing is None:
            probe = Listing(company=company, title=title, description="",
                            url=url or f"manual://{_slug(company)}/{_slug(title)}",
                            source="manual")
            listing = index.find_duplicate(probe)
            if listing is None:
                lid, new = db.upsert_listing(probe)
                probe.listing_id = lid
                listing = probe
                index.add(probe)
                by_key[canonical_url_key(probe.url)] = probe
                if new:
                    report.created += 1
            else:
                report.matched += 1
        else:
            report.matched += 1
        if url:
            db.mark_seen(canonical_url_key(url))

        # feedback first: sets listing status to "applied" and gives the
        # learner a hand-picked positive with provenance
        db.add_feedback(listing.listing_id, "applied",
                        f"hand-picked application (imported"
                        f"{', applied ' + applied_at if applied_at else ''})")
        app_id = db.add_application(listing.listing_id, applied_at,
                                    notes=(row.get(col_notes) or "").strip()
                                    if col_notes else "")
        if applied_at:
            db.add_application_event(app_id, "applied", applied_at)
            report.events += 1

        best = "applied"
        headers_lower = {h.lower(): h for h in headers}
        for col in event_cols:
            # "Update 1 date" is consumed as its base column's date, not
            # its own event
            if col.lower().endswith(" date") \
                    and col.lower()[:-5].strip() in headers_lower:
                continue
            val = (row.get(col) or "").strip()
            if not val or val.lower() in ("n/a", "na", "none", "-", "no"):
                continue
            # paired layout: "Update 1" holds the event text, "Update 1
            # date" its date. kind comes from the text when it says
            # something ("Rejected"), else from the header ("Interview").
            paired_date = ""
            date_col = headers_lower.get(f"{col.lower()} date")
            if date_col:
                paired_date = parse_date(row.get(date_col, ""))
            own_date = parse_date(val)
            if own_date and not paired_date:
                kind, date, note = _event_kind(col), own_date, ""
            else:
                kind = _event_kind(val) if _event_kind(val) != "response" \
                    else _event_kind(col)
                date, note = paired_date, val
            db.add_application_event(app_id, kind, date, note)
            report.events += 1
            if _STATUS_RANK.get(kind, 0) > _STATUS_RANK.get(best, 0):
                best = kind
        explicit = (row.get(col_status) or "").strip().lower() \
            if col_status else ""
        status = explicit or {"rejection": "rejected",
                              "interview": "interviewing",
                              "screen": "interviewing",
                              "offer": "offer"}.get(best, "applied")
        db.set_application_status(app_id, status)

    return report
