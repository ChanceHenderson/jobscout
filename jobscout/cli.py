"""JobScout command-line interface.

Commands:
    jobscout profile interview|show|edit     manage your profile
    jobscout companies add|import|list|disable   ATS crawl registry
    jobscout collect [--source a,b] [--limit N]  fetch listings
    jobscout score [--rescore] [--no-embed]      score fit against profile
    jobscout serve [--port N] [--no-browser]     review dashboard (thumbs up/down)
    jobscout judge [--top N|--all|--new] [--rejudge]  LLM second opinion
    jobscout learn [--no-llm]                    absorb feedback into the profile
    jobscout applications import|backfill|list|add|event  track applications
    jobscout purge [--strict]                    cull the inbox by current rules
    jobscout listings [--status new] [--limit N] quick view of stored jobs
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

from .db import DEFAULT_DB, Database
from .interview import applicant_interview, run_interview, summarize
from .models import Profile


def cmd_profile(args: argparse.Namespace) -> int:
    with Database(args.db) as db:
        if args.action == "interview":
            profile = run_interview(db.load_profile())
            db.save_profile(profile)
            print(summarize(profile))
            return 0

        if args.action == "applicant":
            profile = db.load_profile() or Profile()
            applicant_interview(profile)
            db.save_profile(profile)
            answered = sum(1 for v in profile.applicant.values() if v)
            print(f"Application details saved ({answered} answers).")
            return 0

        profile = db.load_profile()
        if profile is None:
            print("No profile yet — run: jobscout profile interview")
            return 1

        if args.action == "show":
            print(summarize(profile))
            return 0

        if args.action == "edit":
            editor = os.environ.get("EDITOR", "nano")
            with tempfile.NamedTemporaryFile(
                "w+", suffix=".json", delete=False
            ) as tf:
                tf.write(profile.to_json())
                tmp = tf.name
            try:
                subprocess.call([editor, tmp])
                edited = Path(tmp).read_text()
                json.loads(edited)  # validate before saving
                db.save_profile(Profile.from_json(edited))
                print("Profile updated.")
                return 0
            except json.JSONDecodeError as e:
                print(f"Invalid JSON, profile NOT saved: {e}")
                return 1
            finally:
                os.unlink(tmp)
    return 1


def cmd_companies(args: argparse.Namespace) -> int:
    from .sources import ATS_SOURCES
    with Database(args.db) as db:
        if args.action == "add":
            if args.ats not in ATS_SOURCES:
                print(f"Unknown ATS '{args.ats}'. One of: {', '.join(ATS_SOURCES)}")
                return 1
            if not args.slug:
                print("Usage: jobscout companies add <ats> <slug> [--name NAME]")
                return 1
            if db.add_company(args.ats, args.slug, args.name or ""):
                print(f"Added {args.ats}:{args.slug}")
            else:
                print(f"{args.ats}:{args.slug} already registered")
            return 0

        if args.action == "import":
            # file of lines: ats,slug[,name]  (# comments and blanks ok)
            path = args.ats  # positionally: companies import <file>
            if not path or not Path(path).exists():
                print("Usage: jobscout companies import <file.csv>")
                return 1
            added = skipped = bad = 0
            for line in Path(path).read_text(encoding="utf-8").splitlines():
                line = line.strip()
                if not line or line.startswith("#"):
                    continue
                parts = [p.strip() for p in line.split(",")]
                if len(parts) < 2 or parts[0] not in ATS_SOURCES:
                    bad += 1
                    continue
                name = parts[2] if len(parts) > 2 else ""
                if db.add_company(parts[0], parts[1], name):
                    added += 1
                else:
                    skipped += 1
            print(f"Imported {added} companies "
                  f"({skipped} already present, {bad} bad lines)")
            return 0

        if args.action == "list":
            rows = db.companies(active_only=False)
            if not rows:
                print("No companies registered. jobscout companies add <ats> <slug>")
                return 0
            for r in rows:
                flag = "" if r["active"] else "  [disabled]"
                label = f" — {r['name']}" if r["name"] else ""
                print(f"{r['ats']:16s} {r['slug']}{label}{flag}")
            return 0

        if args.action == "discover":
            from .discovery import discover_from_stored
            found = discover_from_stored(db)
            if found:
                for ats, slug in found:
                    print(f"discovered {ats}:{slug}")
            print(f"{len(found)} new boards registered from stored listing "
                  "URLs (crawled on the next collect).")
            return 0

        if args.action in ("disable", "enable"):
            if not args.slug:
                print(f"Usage: jobscout companies {args.action} <ats> <slug>")
                return 1
            ok = db.set_company_active(args.ats, args.slug,
                                       args.action == "enable")
            print(f"{args.ats}:{args.slug} {args.action}d" if ok
                  else f"{args.ats}:{args.slug} not found")
            return 0 if ok else 1
    return 1


def cmd_collect(args: argparse.Namespace) -> int:
    from .collect import run_collect
    with Database(args.db) as db:
        profile = db.load_profile()
        if profile is None:
            print("No profile yet — run: jobscout profile interview")
            return 1
        sources = [s.strip() for s in args.source.split(",")] if args.source else None
        report = run_collect(db, profile, sources, max_results=args.limit,
                             refresh=args.refresh)
        print(report.summary())
        return 0


def cmd_purge(args: argparse.Namespace) -> int:
    """Re-apply current requirements to everything sitting in the inbox —
    catches listings collected before a filter existed. Re-normalizes each
    from its stored text/tags first, so arrangement/contract evidence
    collected as plain description text now counts."""
    from .normalize import hard_filter_reason, normalize_listing
    with Database(args.db) as db:
        profile = db.load_profile()
        if profile is None:
            print("No profile yet — run: jobscout profile interview")
            return 1
        counts: dict[str, int] = {}
        kept = 0
        for l in db.all_listings():
            if l.status not in ("new", "presented"):
                continue
            normalize_listing(l)
            db.upsert_listing(l)  # persist re-derived arrangement/salary
            reason = hard_filter_reason(l, profile)
            if not reason and args.strict \
                    and profile.arrangements == ["remote"] \
                    and l.arrangement != "remote":
                reason = "strict: not confirmed remote"
            if reason:
                db.mark_filtered(l.listing_id, reason)
                key = reason.split(":")[0].split(",")[0]
                counts[key] = counts.get(key, 0) + 1
            else:
                kept += 1
        total = sum(counts.values())
        print(f"Purged {total} listings from the inbox; {kept} kept.")
        for key, n in sorted(counts.items(), key=lambda kv: -kv[1]):
            print(f"  {n:4d}  {key}")
        if total:
            print("Purged listings are in the Hidden tab with their reason.")
        return 0


def cmd_score(args: argparse.Namespace) -> int:
    from .scoring import Embedder, score_listings
    with Database(args.db) as db:
        profile = db.load_profile()
        if profile is None:
            print("No profile yet — run: jobscout profile interview")
            return 1
        embedder = None
        if not args.no_embed:
            try:
                print("Loading embedding model…")
                embedder = Embedder(db)
            except ImportError:
                print("sentence-transformers not installed; deterministic "
                      "scoring only. For semantic matching: "
                      "pip install -e .[score]")
        report = score_listings(db, profile, rescore=args.rescore,
                                embedder=embedder)
        print(report.summary(args.top))
        return 0


def cmd_serve(args: argparse.Namespace) -> int:
    from .dashboard import serve
    with Database(args.db) as db:
        serve(db, port=args.port, open_browser=not args.no_browser)
        return 0


def cmd_applications(args: argparse.Namespace) -> int:
    with Database(args.db) as db:
        if args.action == "import":
            from .applications import import_applications
            path = Path(args.target)
            if not args.target or not path.exists():
                print("Usage: jobscout applications import <file.csv|.xlsx>")
                return 1
            report = import_applications(db, path)
            print(report.summary())
            return 0

        if args.action == "backfill":
            from .applications import backfill_descriptions
            print("Fetching posting text for tracked applications "
                  "(polite pacing, may take a few minutes)…")
            report = backfill_descriptions(db)
            print(report.summary())
            return 0

        if args.action == "list":
            rows = db.applications(status=args.status or None)
            if not rows:
                print("No applications tracked. "
                      "jobscout applications import <file>")
                return 0
            for a in rows:
                events = db.application_events(a["id"])
                last = (f" | last: {events[-1]['event']} "
                        f"{events[-1]['event_date'] or events[-1]['note']}"
                        if events else "")
                print(f"[{a['listing_id']:4d}] {a['status']:13s} "
                      f"applied {a['applied_at'] or '   ?    '}  "
                      f"{a['company']} - {a['title']}{last}")
            print(f"\n{len(rows)} applications.")
            return 0

        if args.action == "add":
            if not args.target.isdigit():
                print("Usage: jobscout applications add <listing_id> [--date D]")
                return 1
            lid = int(args.target)
            if db.get_listing(lid) is None:
                print(f"No listing {lid}")
                return 1
            from datetime import date
            when = args.date or date.today().isoformat()
            db.add_feedback(lid, "applied", "applied via CLI")
            app_id = db.add_application(lid, when)
            db.add_application_event(app_id, "applied", when)
            print(f"Tracking application for listing {lid} (applied {when})")
            return 0

        if args.action == "event":
            if not args.target.isdigit() or not args.event:
                print("Usage: jobscout applications event <listing_id> "
                      "--event interview|rejection|offer|… [--date D] [--note N]")
                return 1
            app = db.application_for_listing(int(args.target))
            if app is None:
                print(f"No application tracked for listing {args.target}")
                return 1
            db.add_application_event(app["id"], args.event, args.date,
                                     args.note)
            status = {"rejection": "rejected", "interview": "interviewing",
                      "screen": "interviewing", "offer": "offer"}.get(
                          args.event, app["status"])
            db.set_application_status(app["id"], status)
            print(f"Recorded {args.event}; application status: {status}")
            return 0
    return 1


def cmd_apply(args: argparse.Namespace) -> int:
    """Open the posting in a browser, autofill what the profile can
    answer, and leave submission to the user. Never submits, never ticks
    consent boxes, never creates accounts."""
    from .autofill import FormFiller, resume_path, suggest_resume
    from .llm import OllamaClient
    from datetime import date
    with Database(args.db) as db:
        profile = db.load_profile()
        if profile is None:
            print("No profile yet — run: jobscout profile interview")
            return 1
        if not profile.applicant:
            print("No application details on file — run: "
                  "jobscout profile applicant")
            return 1
        listing = db.get_listing(args.listing_id)
        if listing is None:
            print(f"No listing {args.listing_id}")
            return 1

        kind = args.resume or listing.resume or suggest_resume(listing)
        rpath = resume_path(kind)
        if not rpath.exists():
            print(f"Resume not found: {rpath} — run from the project root "
                  "or fix the resumes folder.")
            return 1

        client = OllamaClient()
        llm = client if client.available() else None
        if llm is None:
            print("Ollama offline — deterministic filling only; "
                  "unrecognized fields will be flagged for you.")

        print(f"Opening {listing.company} — {listing.title}")
        print(f"Resume: {rpath.name}. Filling… the browser will stay open "
              "for your review; NOTHING is submitted for you.")
        try:
            filler = FormFiller(profile, listing, rpath, llm,
                                headless=args.headless)
        except ImportError:
            print("playwright not installed — pip install -e .[apply] "
                  "&& playwright install chromium")
            return 1

        # record intent up front: feedback (positive signal) + tracking row
        db.add_feedback(listing.listing_id, "applied",
                        "applied via jobscout apply")
        db.set_status(listing.listing_id, "submitted")
        app_id = db.add_application(listing.listing_id,
                                    date.today().isoformat(),
                                    status="submitted")
        db.add_application_event(app_id, "applied", date.today().isoformat(),
                                 "autofill started")

        report = filler.run(keep_open=not args.no_wait)
        db.set_application_notes(app_id, report.notes())
        if args.headless or args.no_wait:
            print(report.summary())
        return 0


def cmd_judge(args: argparse.Namespace) -> int:
    from .judge import judge_listings
    from .llm import OllamaClient, OllamaError
    with Database(args.db) as db:
        profile = db.load_profile()
        if profile is None:
            print("No profile yet — run: jobscout profile interview")
            return 1
        client = OllamaClient(model=args.model)
        if not client.available():
            print(f"Ollama isn't reachable at {client.host}. "
                  "Start it (ollama serve) and retry.")
            return 1

        if args.new:
            # post-collect convenience: fresh listings have no mechanical
            # score yet, and judge needs one to blend against — score
            # first, then judge everything still unjudged
            from .scoring import Embedder, score_listings
            embedder = None
            try:
                embedder = Embedder(db)
            except ImportError:
                pass
            score_report = score_listings(db, profile, embedder=embedder)
            if score_report.scored or score_report.filtered:
                print(f"Scored {score_report.scored} new listings "
                      f"({score_report.filtered} hard-filtered).")

        top = None if (args.all or args.new) else args.top
        eligible = sum(1 for l in db.all_listings()
                       if l.status in ("new", "presented")
                       and l.score is not None
                       and not l.rationale.startswith("dealbreaker")
                       and (args.rejudge or "llm" not in l.score_breakdown))
        n = eligible if top is None else min(top, eligible)
        print(f"Judging {n} listings with {client.model} "
              f"(~{n * 5 // 60 or 1} min at ~5s each; Ctrl+C-safe — "
              "every verdict is saved as it lands).")

        def progress(new, old, l, done, total):
            arrow = "+" if new > old else ("-" if new < old else "=")
            print(f"  [{done}/{total}] {old:.2f} -> {new:.2f} {arrow}  "
                  f"{l.company} - {l.title}"[:100], flush=True)

        try:
            report = judge_listings(db, profile, client, top=top,
                                    rejudge=args.rejudge,
                                    on_result=progress)
        except KeyboardInterrupt:
            print("\nInterrupted — verdicts so far are saved; re-run to "
                  "continue with what's left.")
            return 0
        except OllamaError as e:
            print(f"Ollama error: {e}")
            return 1
        print(report.summary())
        return 0


def cmd_learn(args: argparse.Namespace) -> int:
    from .learn import learn
    from .llm import OllamaClient
    with Database(args.db) as db:
        profile = db.load_profile()
        if profile is None:
            print("No profile yet — run: jobscout profile interview")
            return 1
        client = None
        if not args.no_llm:
            client = OllamaClient()
            if not client.available():
                print("Ollama not reachable — learning without LLM notes.")
                client = None
        report = learn(db, profile, client)
        print(report.summary())
        return 0


def cmd_listings(args: argparse.Namespace) -> int:
    with Database(args.db) as db:
        rows = db.all_listings(status=args.status)[: args.limit]
        if not rows:
            print("No listings stored. Run: jobscout collect")
            return 0
        for l in rows:
            comp = l.salary_raw or (
                f"{l.salary_min or '?'}-{l.salary_max or '?'} {l.salary_currency}"
                if (l.salary_min or l.salary_max) else "—")
            score = f"{l.score:.2f}" if l.score is not None else " — "
            print(f"[{l.listing_id:4d}] {score}  {l.company} — {l.title}")
            print(f"       {l.arrangement:8s} {l.location or '—'}  |  {comp}")
            print(f"       {l.url}")
        print(f"\n{len(rows)} shown. Full view arrives with the phase-5 dashboard.")
        return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="jobscout",
        description="Local job-search assistant: collect, dedupe, score, review.",
    )
    parser.add_argument(
        "--db", default=str(DEFAULT_DB),
        help="path to the SQLite database (default: ./jobscout.db)",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_profile = sub.add_parser("profile", help="manage your professional profile")
    p_profile.add_argument("action",
                           choices=["interview", "applicant", "show", "edit"])
    p_profile.set_defaults(func=cmd_profile)

    p_comp = sub.add_parser("companies", help="ATS boards to crawl")
    p_comp.add_argument("action",
                        choices=["add", "import", "list", "discover",
                                 "disable", "enable"])
    p_comp.add_argument("ats", nargs="?", default="",
                        help="greenhouse | lever | ashby | smartrecruiters")
    p_comp.add_argument("slug", nargs="?", default="",
                        help="board slug (or file path for import)")
    p_comp.add_argument("--name", default="", help="display name")
    p_comp.set_defaults(func=cmd_companies)

    p_collect = sub.add_parser("collect", help="fetch listings from all sources")
    p_collect.add_argument("--source", default="",
                           help="comma-separated subset, e.g. greenhouse,adzuna")
    p_collect.add_argument("--limit", type=int, default=100,
                           help="max results per aggregator search term")
    p_collect.add_argument("--refresh", action="store_true",
                           help="re-process previously seen URLs to refresh "
                                "stored data")
    p_collect.set_defaults(func=cmd_collect)

    p_purge = sub.add_parser(
        "purge", help="re-apply current requirements to the inbox")
    p_purge.add_argument("--strict", action="store_true",
                         help="remote-only profiles: also purge listings "
                              "not explicitly confirmed remote")
    p_purge.set_defaults(func=cmd_purge)

    p_score = sub.add_parser("score", help="score stored listings against your profile")
    p_score.add_argument("--rescore", action="store_true",
                         help="re-score everything, not just unscored listings")
    p_score.add_argument("--no-embed", action="store_true",
                         help="skip the semantic component even if installed")
    p_score.add_argument("--top", type=int, default=10,
                         help="how many top matches to print")
    p_score.set_defaults(func=cmd_score)

    p_serve = sub.add_parser("serve", help="open the review dashboard")
    p_serve.add_argument("--port", type=int, default=8765)
    p_serve.add_argument("--no-browser", action="store_true",
                         help="don't auto-open the browser")
    p_serve.set_defaults(func=cmd_serve)

    p_apps = sub.add_parser("applications",
                            help="track jobs you've applied to")
    p_apps.add_argument("action",
                        choices=["import", "backfill", "list", "add", "event"])
    p_apps.add_argument("target", nargs="?", default="",
                        help="file path (import) or listing id (add/event)")
    p_apps.add_argument("--status", default="",
                        help="filter for list: applied|interviewing|…")
    p_apps.add_argument("--date", default="", help="event date (YYYY-MM-DD)")
    p_apps.add_argument("--event", default="",
                        help="event kind: interview|rejection|offer|screen|…")
    p_apps.add_argument("--note", default="", help="free-text note")
    p_apps.set_defaults(func=cmd_applications)

    p_apply = sub.add_parser(
        "apply", help="autofill a job application in a browser (you submit)")
    p_apply.add_argument("listing_id", type=int)
    p_apply.add_argument("--resume", choices=["standard", "code_editor"],
                         default="", help="override the suggested resume")
    p_apply.add_argument("--headless", action="store_true",
                         help="no visible browser (testing only)")
    p_apply.add_argument("--no-wait", action="store_true",
                         help="don't hold the process open until the "
                              "browser closes")
    p_apply.set_defaults(func=cmd_apply)

    p_judge = sub.add_parser("judge",
                             help="LLM second opinion on the top matches")
    p_judge.add_argument("--top", type=int, default=25,
                         help="how many of the best unreviewed listings to judge")
    p_judge.add_argument("--all", action="store_true",
                         help="judge every eligible inbox listing, not just "
                              "the top N (best-scored first; resumable)")
    p_judge.add_argument("--new", action="store_true",
                         help="post-collect: score anything unscored, then "
                              "judge everything not yet judged")
    p_judge.add_argument("--rejudge", action="store_true",
                         help="re-judge listings that already have an LLM verdict")
    p_judge.add_argument("--model", default="",
                         help="override the Ollama model")
    p_judge.set_defaults(func=cmd_judge)

    p_learn = sub.add_parser("learn",
                             help="absorb review feedback into the profile")
    p_learn.add_argument("--no-llm", action="store_true",
                         help="deterministic keyword learning only")
    p_learn.set_defaults(func=cmd_learn)

    p_list = sub.add_parser("listings", help="quick view of stored listings")
    p_list.add_argument("--status", default=None,
                        help="filter: new | presented | interested | rejected")
    p_list.add_argument("--limit", type=int, default=25)
    p_list.set_defaults(func=cmd_listings)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
