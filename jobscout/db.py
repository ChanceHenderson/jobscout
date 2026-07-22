"""SQLite persistence for JobScout.

Design notes:
- The profile lives in a versioned table (one JSON row per revision) so the
  feedback loop can update it without losing history.
- Listings are stored normalized; duplicate postings found on other sources
  are folded into `alt_urls` on the canonical row rather than inserted again.
- Feedback rows capture thumbs up/down + free-text reasons; the learning
  step reads unprocessed feedback and adjusts profile keyword weights.
"""
from __future__ import annotations

import json
import sqlite3
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

from .models import Listing, Profile

DEFAULT_DB = Path("jobscout.db")

SCHEMA = """
CREATE TABLE IF NOT EXISTS profile_versions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at TEXT NOT NULL,
    data TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS listings (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    company TEXT NOT NULL,
    title TEXT NOT NULL,
    description TEXT NOT NULL,
    url TEXT NOT NULL UNIQUE,
    source TEXT NOT NULL,
    location TEXT DEFAULT '',
    arrangement TEXT DEFAULT 'unknown',
    salary_min INTEGER,
    salary_max INTEGER,
    salary_currency TEXT DEFAULT 'USD',
    salary_raw TEXT DEFAULT '',
    posted_at TEXT,
    first_seen TEXT NOT NULL,
    alt_urls TEXT DEFAULT '[]',
    tags TEXT DEFAULT '[]',
    score REAL,
    score_breakdown TEXT DEFAULT '{}',
    rationale TEXT DEFAULT '',
    pros TEXT DEFAULT '[]',
    cons TEXT DEFAULT '[]',
    status TEXT DEFAULT 'new'
);
CREATE INDEX IF NOT EXISTS idx_listings_company ON listings(company);
CREATE INDEX IF NOT EXISTS idx_listings_status ON listings(status);
CREATE INDEX IF NOT EXISTS idx_listings_score ON listings(score);

CREATE TABLE IF NOT EXISTS feedback (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    listing_id INTEGER NOT NULL REFERENCES listings(id),
    verdict TEXT NOT NULL,            -- interested | rejected
    reason TEXT DEFAULT '',           -- free text, optional
    created_at TEXT NOT NULL,
    processed INTEGER DEFAULT 0       -- consumed by the learning step yet?
);

CREATE TABLE IF NOT EXISTS companies (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ats TEXT NOT NULL,                -- greenhouse | lever | ashby | smartrecruiters
    slug TEXT NOT NULL,               -- board identifier used in the ATS URL
    name TEXT DEFAULT '',
    active INTEGER DEFAULT 1,         -- 0 = skip when crawling
    fail_count INTEGER DEFAULT 0,     -- consecutive failed board fetches
    discovered_via TEXT DEFAULT '',   -- aggregator | commoncrawl | probe | seed | manual
    last_crawled TEXT DEFAULT '',     -- ISO ts of the last collect that hit this board
    last_yield INTEGER DEFAULT -1,    -- matching listings the last crawl produced (-1 = never)
    added_at TEXT NOT NULL,
    UNIQUE(ats, slug)
);

-- slug guesses already checked against the public API, so probing never
-- retries a dead guess. alive=1 rows are also registered in companies.
CREATE TABLE IF NOT EXISTS probe_cache (
    ats TEXT NOT NULL,
    slug TEXT NOT NULL,
    alive INTEGER NOT NULL,
    checked_at TEXT NOT NULL,
    PRIMARY KEY (ats, slug)
) WITHOUT ROWID;

CREATE TABLE IF NOT EXISTS applications (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    listing_id INTEGER NOT NULL UNIQUE REFERENCES listings(id),
    applied_at TEXT,                  -- date the user applied
    status TEXT DEFAULT 'applied',    -- applied | interviewing | offer |
                                      -- rejected | withdrawn | …
    notes TEXT DEFAULT '',
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS application_events (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    application_id INTEGER NOT NULL REFERENCES applications(id),
    event TEXT NOT NULL,              -- applied | interview | rejection | …
    event_date TEXT,
    note TEXT DEFAULT ''
);

CREATE TABLE IF NOT EXISTS company_facts (
    company_norm TEXT PRIMARY KEY,    -- normalize_company() key
    display_name TEXT DEFAULT '',
    founded TEXT DEFAULT '',          -- year, e.g. "2012"
    employees INTEGER,                -- approximate headcount
    employees_asof TEXT DEFAULT '',   -- year the count refers to
    source TEXT DEFAULT '',           -- wikidata | llm | wikidata+llm | none
    notes TEXT DEFAULT '',            -- reputation/turnover notes (marked)
    fetched_at TEXT NOT NULL
) WITHOUT ROWID;

CREATE TABLE IF NOT EXISTS seen_urls (
    url TEXT PRIMARY KEY,
    first_seen TEXT NOT NULL
) WITHOUT ROWID;

CREATE TABLE IF NOT EXISTS embeddings (
    listing_id INTEGER NOT NULL REFERENCES listings(id),
    model TEXT NOT NULL,
    vector BLOB NOT NULL,
    PRIMARY KEY (listing_id, model)
);

CREATE TABLE IF NOT EXISTS runs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    started_at TEXT NOT NULL,
    finished_at TEXT,
    source TEXT NOT NULL,
    fetched INTEGER DEFAULT 0,
    inserted INTEGER DEFAULT 0,
    merged INTEGER DEFAULT 0,         -- folded into existing rows as dupes
    filtered INTEGER DEFAULT 0,       -- dropped by hard filters
    seen INTEGER DEFAULT 0,           -- skipped via the seen-URL cache
    errors TEXT DEFAULT ''
);
"""


class Database:
    def __init__(self, path: Path | str = DEFAULT_DB):
        self.path = Path(path)
        # check_same_thread=False: the dashboard handles requests on its
        # (single) server thread while the connection is made on the main
        # thread; access is never concurrent within a process.
        # timeout + WAL: separate processes DO run concurrently now (a
        # background judge --all while collect/score/serve run) — WAL lets
        # readers and one writer coexist instead of throwing
        # "database is locked".
        self.conn = sqlite3.connect(self.path, check_same_thread=False,
                                    timeout=30.0)
        self.conn.row_factory = sqlite3.Row
        self.conn.execute("PRAGMA journal_mode=WAL")
        self.conn.executescript(SCHEMA)
        self._migrate()
        self.conn.commit()

    def _migrate(self) -> None:
        """CREATE TABLE IF NOT EXISTS won't touch existing DBs, so columns
        added after a table shipped are patched in here."""
        cols = {r["name"] for r in
                self.conn.execute("PRAGMA table_info(listings)")}
        for col, decl in (("tags", "TEXT DEFAULT '[]'"),
                          ("pros", "TEXT DEFAULT '[]'"),
                          ("cons", "TEXT DEFAULT '[]'")):
            if col not in cols:
                self.conn.execute(
                    f"ALTER TABLE listings ADD COLUMN {col} {decl}")
        if "resume" in cols:
            # the per-listing resume hint is gone (one resume, any name,
            # in resumes/); drop the column where sqlite allows it
            try:
                self.conn.execute(
                    "ALTER TABLE listings DROP COLUMN resume")
            except sqlite3.OperationalError:
                pass  # pre-3.35 sqlite: harmless leftover column
        co_cols = {r["name"] for r in
                   self.conn.execute("PRAGMA table_info(companies)")}
        if "fail_count" not in co_cols:
            self.conn.execute(
                "ALTER TABLE companies ADD COLUMN fail_count INTEGER DEFAULT 0")
        run_cols = {r["name"] for r in
                    self.conn.execute("PRAGMA table_info(runs)")}
        for col in ("filtered", "seen"):
            if col not in run_cols:
                self.conn.execute(
                    f"ALTER TABLE runs ADD COLUMN {col} INTEGER DEFAULT 0")
        for col, decl in (("discovered_via", "TEXT DEFAULT ''"),
                          ("last_crawled", "TEXT DEFAULT ''"),
                          ("last_yield", "INTEGER DEFAULT -1")):
            if col not in co_cols:
                self.conn.execute(
                    f"ALTER TABLE companies ADD COLUMN {col} {decl}")
        # seen_urls backfill: DBs from before the cache existed know their
        # stored listings (and mirror URLs) so collect won't re-process them
        seen_empty = self.conn.execute(
            "SELECT NOT EXISTS (SELECT 1 FROM seen_urls)").fetchone()[0]
        if seen_empty:
            from .normalize import canonical_url_key
            urls = []
            for row in self.conn.execute(
                    "SELECT url, alt_urls, first_seen FROM listings"):
                urls.append((canonical_url_key(row["url"]), row["first_seen"]))
                urls += [(canonical_url_key(u), row["first_seen"])
                         for u in json.loads(row["alt_urls"] or "[]")]
            if urls:
                self.conn.executemany(
                    "INSERT OR IGNORE INTO seen_urls (url, first_seen) "
                    "VALUES (?, ?)", urls)

    def close(self) -> None:
        self.conn.close()

    def __enter__(self) -> "Database":
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    # ---------- profile ----------

    def save_profile(self, profile: Profile) -> int:
        profile.updated_at = datetime.now(timezone.utc).isoformat()
        cur = self.conn.execute(
            "INSERT INTO profile_versions (created_at, data) VALUES (?, ?)",
            (profile.updated_at, profile.to_json()),
        )
        self.conn.commit()
        return cur.lastrowid

    def load_profile(self) -> Optional[Profile]:
        row = self.conn.execute(
            "SELECT data FROM profile_versions ORDER BY id DESC LIMIT 1"
        ).fetchone()
        return Profile.from_json(row["data"]) if row else None

    # ---------- listings ----------

    def upsert_listing(self, listing: Listing) -> tuple[int, bool]:
        """Insert a listing; if the exact URL already exists, refresh mutable
        fields. Returns (row_id, inserted_new)."""
        existing = self.conn.execute(
            "SELECT id FROM listings WHERE url = ?", (listing.url,)
        ).fetchone()
        if existing:
            self.conn.execute(
                "UPDATE listings SET description=?, salary_min=?, salary_max=?, "
                "salary_raw=?, arrangement=?, location=?, tags=? WHERE id=?",
                (listing.description, listing.salary_min, listing.salary_max,
                 listing.salary_raw, listing.arrangement, listing.location,
                 json.dumps(listing.tags), existing["id"]),
            )
            self.conn.commit()
            return existing["id"], False
        d = asdict(listing)
        d.pop("listing_id")
        for key in ("alt_urls", "tags", "pros", "cons"):
            d[key] = json.dumps(d[key])
        d["score_breakdown"] = json.dumps(d["score_breakdown"])
        cols = ", ".join(d)
        marks = ", ".join("?" for _ in d)
        cur = self.conn.execute(
            f"INSERT INTO listings ({cols}) VALUES ({marks})", tuple(d.values())
        )
        self.conn.commit()
        return cur.lastrowid, True

    def get_by_url(self, url: str) -> Optional[Listing]:
        row = self.conn.execute(
            "SELECT * FROM listings WHERE url=?", (url,)
        ).fetchone()
        return self._row_to_listing(row) if row else None

    def merge_duplicate(self, canonical_id: int, dup: Listing) -> None:
        """Fold a duplicate posting into an existing canonical row. The dup
        may carry data the canonical lacks (mirrors often add salary, and
        ATS rows beat truncated aggregator descriptions)."""
        row = self.conn.execute(
            "SELECT alt_urls, salary_min, url, description, location, "
            "arrangement, tags FROM listings WHERE id=?",
            (canonical_id,),
        ).fetchone()
        from .normalize import canonical_url_key
        alts = json.loads(row["alt_urls"])
        # one alt per canonical identity — Adzuna-style session-token URLs
        # must not pile up a new "mirror" every refresh run
        keys = {canonical_url_key(row["url"])} | \
               {canonical_url_key(u) for u in alts}
        if canonical_url_key(dup.url) not in keys:
            alts.append(dup.url)
        updates = {"alt_urls": json.dumps(sorted(alts))}
        if dup.tags:
            merged_tags = list(dict.fromkeys(
                json.loads(row["tags"] or "[]") + dup.tags))
            updates["tags"] = json.dumps(merged_tags)
        if row["salary_min"] is None and dup.salary_min is not None:
            updates["salary_min"] = dup.salary_min
            updates["salary_max"] = dup.salary_max
            updates["salary_raw"] = dup.salary_raw
        if len(dup.description) > len(row["description"] or ""):
            updates["description"] = dup.description
        if not row["location"] and dup.location:
            updates["location"] = dup.location
        if row["arrangement"] == "unknown" and dup.arrangement != "unknown":
            updates["arrangement"] = dup.arrangement
        sets = ", ".join(f"{k}=?" for k in updates)
        self.conn.execute(
            f"UPDATE listings SET {sets} WHERE id=?",
            (*updates.values(), canonical_id),
        )
        self.conn.commit()

    def promote_over(self, canonical_id: int, better: Listing) -> None:
        """A higher-priority source (e.g. Greenhouse) duplicates a stored
        lower-value row (e.g. Adzuna): make the better one canonical AND
        overwrite the row's data with its richer fields, then reset
        scoring so score/judge redo it on the new data. Status is kept
        (don't un-hide/un-apply)."""
        from .normalize import canonical_url_key
        row = self.conn.execute(
            "SELECT url, alt_urls FROM listings WHERE id=?", (canonical_id,)
        ).fetchone()
        alts = set(json.loads(row["alt_urls"]))
        alts.add(row["url"])
        alts.discard(better.url)
        upd = {
            "url": better.url, "source": better.source,
            "alt_urls": json.dumps(sorted(alts)),
            "company": better.company,
            "location": better.location, "arrangement": better.arrangement,
            "tags": json.dumps(better.tags),
            # reset scoring/judging so the pipeline reruns on new data
            "score": None, "score_breakdown": "{}", "rationale": "",
            "pros": "[]", "cons": "[]",
        }
        if better.description:
            upd["description"] = better.description
        if better.salary_min is not None or better.salary_max is not None:
            upd["salary_min"] = better.salary_min
            upd["salary_max"] = better.salary_max
            upd["salary_raw"] = better.salary_raw
            upd["salary_currency"] = better.salary_currency
        if better.posted_at:
            upd["posted_at"] = better.posted_at
        sets = ", ".join(f"{k}=?" for k in upd)
        self.conn.execute(f"UPDATE listings SET {sets} WHERE id=?",
                          (*upd.values(), canonical_id))
        self.conn.commit()

    def promote_canonical(self, canonical_id: int, new_url: str,
                          new_source: str) -> None:
        """A better source arrived for a stored job: swap in its URL/source
        as canonical, folding the old URL into alt_urls. Caller guarantees
        new_url isn't already a listing row (URLs are UNIQUE)."""
        row = self.conn.execute(
            "SELECT url, alt_urls FROM listings WHERE id=?", (canonical_id,)
        ).fetchone()
        alts = set(json.loads(row["alt_urls"]))
        alts.add(row["url"])
        alts.discard(new_url)
        self.conn.execute(
            "UPDATE listings SET url=?, source=?, alt_urls=? WHERE id=?",
            (new_url, new_source, json.dumps(sorted(alts)), canonical_id),
        )
        self.conn.commit()

    def _row_to_listing(self, row: sqlite3.Row) -> Listing:
        d = dict(row)
        d["listing_id"] = d.pop("id")
        d.pop("resume", None)  # leftover column on pre-3.35 sqlite
        for key in ("alt_urls", "tags", "pros", "cons"):
            d[key] = json.loads(d[key] or "[]")
        d["score_breakdown"] = json.loads(d["score_breakdown"] or "{}")
        return Listing(**d)

    def get_listing(self, listing_id: int) -> Optional[Listing]:
        row = self.conn.execute(
            "SELECT * FROM listings WHERE id=?", (listing_id,)
        ).fetchone()
        return self._row_to_listing(row) if row else None

    def all_listings(self, status: Optional[str] = None) -> list[Listing]:
        if status:
            rows = self.conn.execute(
                "SELECT * FROM listings WHERE status=? ORDER BY score DESC NULLS LAST",
                (status,),
            ).fetchall()
        else:
            rows = self.conn.execute(
                "SELECT * FROM listings ORDER BY score DESC NULLS LAST"
            ).fetchall()
        return [self._row_to_listing(r) for r in rows]

    def update_score(self, listing_id: int, score: float,
                     breakdown: dict, rationale: str = "",
                     pros: Optional[list[str]] = None,
                     cons: Optional[list[str]] = None) -> None:
        sets = "score=?, score_breakdown=?, rationale=?"
        params: list = [score, json.dumps(breakdown), rationale]
        if pros is not None:
            sets += ", pros=?"
            params.append(json.dumps(pros))
        if cons is not None:
            sets += ", cons=?"
            params.append(json.dumps(cons))
        params.append(listing_id)
        self.conn.execute(f"UPDATE listings SET {sets} WHERE id=?", params)
        self.conn.commit()

    def set_application_notes(self, application_id: int, notes: str) -> None:
        self.conn.execute(
            "UPDATE applications SET notes=?, updated_at=? WHERE id=?",
            (notes, datetime.now(timezone.utc).isoformat(), application_id))
        self.conn.commit()

    def mark_filtered(self, listing_id: int, reason: str) -> None:
        """Hard-filtered listing: hidden with the reason on record."""
        self.conn.execute(
            "UPDATE listings SET status='hidden', rationale=? WHERE id=?",
            (f"filtered: {reason}", listing_id),
        )
        self.conn.commit()

    def set_status(self, listing_id: int, status: str) -> None:
        self.conn.execute(
            "UPDATE listings SET status=? WHERE id=?", (status, listing_id)
        )
        self.conn.commit()

    # ---------- applications ----------

    def add_application(self, listing_id: int, applied_at: str = "",
                        status: str = "applied", notes: str = "") -> int:
        """One application per listing; re-adding returns the existing id."""
        now = datetime.now(timezone.utc).isoformat()
        existing = self.conn.execute(
            "SELECT id FROM applications WHERE listing_id=?", (listing_id,)
        ).fetchone()
        if existing:
            return existing["id"]
        cur = self.conn.execute(
            "INSERT INTO applications (listing_id, applied_at, status, "
            "notes, updated_at) VALUES (?, ?, ?, ?, ?)",
            (listing_id, applied_at, status, notes, now))
        self.conn.commit()
        return cur.lastrowid

    def add_application_event(self, application_id: int, event: str,
                              event_date: str = "", note: str = "") -> int:
        cur = self.conn.execute(
            "INSERT INTO application_events (application_id, event, "
            "event_date, note) VALUES (?, ?, ?, ?)",
            (application_id, event, event_date, note))
        self.conn.commit()
        return cur.lastrowid

    def set_application_status(self, application_id: int,
                               status: str) -> None:
        self.conn.execute(
            "UPDATE applications SET status=?, updated_at=? WHERE id=?",
            (status, datetime.now(timezone.utc).isoformat(), application_id))
        self.conn.commit()

    def applications(self, status: Optional[str] = None) -> list[dict]:
        """Applications joined with their listing, newest first."""
        sql = ("SELECT a.*, l.company, l.title, l.url FROM applications a "
               "JOIN listings l ON l.id = a.listing_id")
        params: tuple = ()
        if status:
            sql += " WHERE a.status=?"
            params = (status,)
        sql += " ORDER BY a.applied_at DESC, a.id DESC"
        return [dict(r) for r in self.conn.execute(sql, params).fetchall()]

    def application_events(self, application_id: int) -> list[dict]:
        return [dict(r) for r in self.conn.execute(
            "SELECT * FROM application_events WHERE application_id=? "
            "ORDER BY event_date, id", (application_id,)).fetchall()]

    def application_for_listing(self, listing_id: int) -> Optional[dict]:
        row = self.conn.execute(
            "SELECT * FROM applications WHERE listing_id=?", (listing_id,)
        ).fetchone()
        return dict(row) if row else None

    # ---------- company facts ----------

    def get_company_facts(self, company_norm: str) -> Optional[dict]:
        row = self.conn.execute(
            "SELECT * FROM company_facts WHERE company_norm=?",
            (company_norm,)).fetchone()
        return dict(row) if row else None

    def save_company_facts(self, company_norm: str, display_name: str = "",
                           founded: str = "", employees: Optional[int] = None,
                           employees_asof: str = "", source: str = "",
                           notes: str = "") -> None:
        self.conn.execute(
            "INSERT OR REPLACE INTO company_facts (company_norm, "
            "display_name, founded, employees, employees_asof, source, "
            "notes, fetched_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            (company_norm, display_name, founded, employees, employees_asof,
             source, notes, datetime.now(timezone.utc).isoformat()))
        self.conn.commit()

    def all_company_facts(self) -> dict[str, dict]:
        return {r["company_norm"]: dict(r) for r in
                self.conn.execute("SELECT * FROM company_facts")}

    # ---------- seen-URL cache ----------

    def is_seen(self, url: str) -> bool:
        return self.conn.execute(
            "SELECT 1 FROM seen_urls WHERE url=?", (url,)
        ).fetchone() is not None

    def mark_seen(self, *urls: str) -> None:
        now = datetime.now(timezone.utc).isoformat()
        self.conn.executemany(
            "INSERT OR IGNORE INTO seen_urls (url, first_seen) VALUES (?, ?)",
            [(u, now) for u in urls if u])
        self.conn.commit()

    # ---------- embeddings cache ----------

    def get_embedding(self, listing_id: int, model: str) -> Optional[bytes]:
        row = self.conn.execute(
            "SELECT vector FROM embeddings WHERE listing_id=? AND model=?",
            (listing_id, model),
        ).fetchone()
        return row["vector"] if row else None

    def delete_embeddings(self, listing_id: int) -> None:
        """Drop cached vectors after a listing's text changes."""
        self.conn.execute(
            "DELETE FROM embeddings WHERE listing_id=?", (listing_id,))
        self.conn.commit()

    def save_embedding(self, listing_id: int, model: str,
                       vector: bytes) -> None:
        self.conn.execute(
            "INSERT OR REPLACE INTO embeddings (listing_id, model, vector) "
            "VALUES (?, ?, ?)", (listing_id, model, vector),
        )
        self.conn.commit()

    # ---------- feedback ----------

    def add_feedback(self, listing_id: int, verdict: str, reason: str = "") -> int:
        cur = self.conn.execute(
            "INSERT INTO feedback (listing_id, verdict, reason, created_at) "
            "VALUES (?, ?, ?, ?)",
            (listing_id, verdict, reason, datetime.now(timezone.utc).isoformat()),
        )
        self.set_status(listing_id, verdict)
        self.conn.commit()
        return cur.lastrowid

    def unprocessed_feedback(self) -> list[sqlite3.Row]:
        return self.conn.execute(
            "SELECT f.*, l.title, l.company, l.description FROM feedback f "
            "JOIN listings l ON l.id = f.listing_id WHERE f.processed = 0"
        ).fetchall()

    def mark_feedback_processed(self, ids: list[int]) -> None:
        self.conn.executemany(
            "UPDATE feedback SET processed=1 WHERE id=?", [(i,) for i in ids]
        )
        self.conn.commit()

    # ---------- companies (ATS crawl registry) ----------

    def add_company(self, ats: str, slug: str, name: str = "",
                    discovered_via: str = "manual") -> bool:
        """Register a company board. Returns False if already present."""
        try:
            self.conn.execute(
                "INSERT INTO companies (ats, slug, name, discovered_via, "
                "added_at) VALUES (?, ?, ?, ?, ?)",
                (ats, slug.strip(), name, discovered_via,
                 datetime.now(timezone.utc).isoformat()),
            )
            self.conn.commit()
            return True
        except sqlite3.IntegrityError:
            return False

    def companies_for_crawl(self, ats: str, limit: int) -> list[dict]:
        """Which boards to crawl this cycle, prioritized so a huge
        registry is worked through incrementally rather than all at once:
        never-crawled boards first, then the most fruitful, then the
        stalest zero-yield ones (periodically re-checked). limit<=0 means
        no cap (crawl everything)."""
        rows = [dict(r) for r in self.conn.execute(
            "SELECT * FROM companies WHERE ats=? AND active=1 "
            # never-crawled (last_yield=-1) sort first; then by yield desc;
            # ties broken by oldest crawl so stale boards rotate back in
            "ORDER BY (last_yield >= 0) ASC, last_yield DESC, "
            "last_crawled ASC", (ats,))]
        return rows if limit <= 0 else rows[:limit]

    def record_crawl_yield(self, ats: str, slug: str, yielded: int) -> None:
        """Note how many matching listings a board produced this crawl,
        so scheduling can prioritize fruitful boards later."""
        self.conn.execute(
            "UPDATE companies SET last_crawled=?, last_yield=? "
            "WHERE ats=? AND slug=?",
            (datetime.now(timezone.utc).isoformat(), yielded, ats, slug))
        self.conn.commit()

    def probe_seen(self, ats: str, slug: str) -> Optional[bool]:
        """True/False if this slug was already probed, else None."""
        row = self.conn.execute(
            "SELECT alive FROM probe_cache WHERE ats=? AND slug=?",
            (ats, slug)).fetchone()
        return None if row is None else bool(row["alive"])

    def record_probe(self, ats: str, slug: str, alive: bool) -> None:
        self.conn.execute(
            "INSERT OR REPLACE INTO probe_cache (ats, slug, alive, "
            "checked_at) VALUES (?, ?, ?, ?)",
            (ats, slug, 1 if alive else 0,
             datetime.now(timezone.utc).isoformat()))
        self.conn.commit()

    def companies(self, ats: Optional[str] = None,
                  active_only: bool = True) -> list[dict]:
        sql = "SELECT * FROM companies"
        clauses, params = [], []
        if ats:
            clauses.append("ats=?")
            params.append(ats)
        if active_only:
            clauses.append("active=1")
        if clauses:
            sql += " WHERE " + " AND ".join(clauses)
        sql += " ORDER BY ats, slug"
        return [dict(r) for r in self.conn.execute(sql, params).fetchall()]

    def record_board_result(self, ats: str, slug: str, ok: bool,
                            disable_after: int = 3) -> bool:
        """Track consecutive board-fetch failures; auto-disable dead or
        misdiscovered boards. Returns True if this call disabled it."""
        if ok:
            self.conn.execute(
                "UPDATE companies SET fail_count=0 WHERE ats=? AND slug=?",
                (ats, slug))
            self.conn.commit()
            return False
        self.conn.execute(
            "UPDATE companies SET fail_count = fail_count + 1 "
            "WHERE ats=? AND slug=?", (ats, slug))
        row = self.conn.execute(
            "SELECT fail_count FROM companies WHERE ats=? AND slug=?",
            (ats, slug)).fetchone()
        if row and row["fail_count"] >= disable_after:
            self.conn.execute(
                "UPDATE companies SET active=0 WHERE ats=? AND slug=?",
                (ats, slug))
            self.conn.commit()
            return True
        self.conn.commit()
        return False

    def set_company_active(self, ats: str, slug: str, active: bool) -> bool:
        cur = self.conn.execute(
            "UPDATE companies SET active=? WHERE ats=? AND slug=?",
            (1 if active else 0, ats, slug),
        )
        self.conn.commit()
        return cur.rowcount > 0

    # ---------- runs ----------

    def start_run(self, source: str) -> int:
        cur = self.conn.execute(
            "INSERT INTO runs (started_at, source) VALUES (?, ?)",
            (datetime.now(timezone.utc).isoformat(), source),
        )
        self.conn.commit()
        return cur.lastrowid

    def finish_run(self, run_id: int, fetched: int, inserted: int,
                   merged: int, errors: str = "", filtered: int = 0,
                   seen: int = 0) -> None:
        self.conn.execute(
            "UPDATE runs SET finished_at=?, fetched=?, inserted=?, merged=?, "
            "filtered=?, seen=?, errors=? WHERE id=?",
            (datetime.now(timezone.utc).isoformat(), fetched, inserted,
             merged, filtered, seen, errors, run_id),
        )
        self.conn.commit()

    def recent_runs(self, per_source: int = 1) -> list[dict]:
        """Most recent run(s) per source, newest first."""
        rows = [dict(r) for r in self.conn.execute(
            "SELECT * FROM runs WHERE finished_at IS NOT NULL "
            "ORDER BY id DESC")]
        out, counts = [], {}
        for r in rows:
            n = counts.get(r["source"], 0)
            if n < per_source:
                out.append(r)
                counts[r["source"]] = n + 1
        return out
