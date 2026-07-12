"""Collection funnel diagnostics: where do listings come from, and where
do they die between fetch and presentation?

`jobscout stats` answers the standing question — is the bottleneck
collection (sources returning little / erroring), filtering (hard
filters killing volume), or scoring (threshold too strict)? — with
numbers, per source.
"""
from __future__ import annotations

from .db import Database
from .judge import CULL_THRESHOLD

# statuses that mean "the user was shown this" vs "dropped before review"
_LIVE = ("new", "presented", "interested", "submitted", "applied")
_DROPPED = ("hidden", "rejected")


def _drop_bucket(rationale: str) -> str:
    """Collapse a listing's drop rationale into a stable bucket label."""
    r = (rationale or "").strip()
    if not r:
        return "(no reason recorded)"
    if r.startswith("filtered:"):
        sub = r.split(":", 1)[1].strip()
        if sub.startswith("stale"):
            return "filter: stale (past date window)"
        if "outside the US" in sub:
            return "filter: outside the US"
        if "contract" in sub:
            return "filter: contract/temp"
        if "closed" in sub:
            return "filter: posting closed"
        # arrangement mismatches: "onsite, not remote" etc.
        return "filter: " + sub.split("(")[0].strip()[:34]
    if r.startswith("auto-culled"):
        return "auto-culled (judge < threshold)"
    if r.startswith("dealbreaker"):
        return "dealbreaker"
    return "user/LLM verdict"


def _bar(n: int, total: int, width: int = 24) -> str:
    if total <= 0:
        return ""
    filled = round(width * n / total)
    return "#" * filled + "." * (width - filled)


def build_report(db: Database) -> str:
    lines: list[str] = []
    listings = db.all_listings()
    total = len(listings)

    # ---- inventory by source × disposition ----
    lines.append("=== Inventory by source ===")
    lines.append(f"{'source':<20}{'total':>7}{'live':>7}{'dropped':>9}"
                 f"{'scored':>8}")
    by_source: dict[str, list] = {}
    for l in listings:
        by_source.setdefault(l.source.split(":")[0], []).append(l)
    for src in sorted(by_source, key=lambda s: -len(by_source[s])):
        rows = by_source[src]
        live = sum(1 for l in rows if l.status in _LIVE)
        dropped = sum(1 for l in rows if l.status in _DROPPED)
        scored = sum(1 for l in rows if l.score is not None)
        lines.append(f"{src:<20}{len(rows):>7}{live:>7}{dropped:>9}"
                     f"{scored:>8}")
    lines.append(f"{'TOTAL':<20}{total:>7}"
                 f"{sum(1 for l in listings if l.status in _LIVE):>7}"
                 f"{sum(1 for l in listings if l.status in _DROPPED):>9}"
                 f"{sum(1 for l in listings if l.score is not None):>8}")

    # ---- drop reasons (why listings left the inbox) ----
    lines.append("\n=== Why listings were dropped (hidden/rejected) ===")
    reasons: dict[str, int] = {}
    for l in listings:
        if l.status not in _DROPPED:
            continue
        reasons[_drop_bucket(l.rationale)] = \
            reasons.get(_drop_bucket(l.rationale), 0) + 1
    for key, n in sorted(reasons.items(), key=lambda kv: -kv[1])[:15]:
        lines.append(f"  {n:>5}  {key}")

    # ---- scoring distribution ----
    scored = [l for l in listings if l.score is not None
              and l.status in _LIVE]
    lines.append("\n=== Score distribution (live listings) ===")
    if scored:
        buckets = [0] * 10
        for l in scored:
            buckets[min(9, int((l.score or 0) * 10))] += 1
        for i in range(9, -1, -1):
            lo = i / 10
            mark = " <cull" if lo < CULL_THRESHOLD else ""
            lines.append(f"  {lo:.1f}-{lo + 0.1:.1f} {buckets[i]:>5} "
                         f"{_bar(buckets[i], max(buckets))}{mark}")
        above = sum(1 for l in scored if (l.score or 0) >= CULL_THRESHOLD)
        lines.append(f"  {above}/{len(scored)} live listings at or above the "
                     f"{CULL_THRESHOLD:.2f} cull threshold")
    else:
        lines.append("  (nothing scored yet — run: jobscout score)")

    # ---- latest run per source (the collection funnel) ----
    runs = db.recent_runs(per_source=1)
    lines.append("\n=== Latest collection run per source ===")
    if runs:
        lines.append(f"{'source':<16}{'fetched':>8}{'new':>6}{'merged':>8}"
                     f"{'filtered':>9}{'seen':>6}  last error")
        for r in sorted(runs, key=lambda r: r["source"]):
            err = (r["errors"] or "")[:32]
            lines.append(f"{r['source']:<16}{r['fetched']:>8}"
                         f"{r['inserted']:>6}{r['merged']:>8}"
                         f"{r.get('filtered', 0):>9}{r.get('seen', 0):>6}"
                         f"  {err}")
    else:
        lines.append("  (no completed runs recorded yet)")

    # ---- ATS dragnet health ----
    companies = db.companies(active_only=False)
    active = [c for c in companies if c["active"]]
    lines.append("\n=== ATS crawl registry ===")
    by_ats: dict[str, int] = {}
    for c in active:
        by_ats[c["ats"]] = by_ats.get(c["ats"], 0) + 1
    reg = ", ".join(f"{k} {v}" for k, v in sorted(by_ats.items())) or "none"
    lines.append(f"  {len(active)} active boards ({reg}), "
                 f"{len(companies) - len(active)} disabled")
    # how the dragnet found them, and how many have paid off
    by_via: dict[str, int] = {}
    for c in companies:
        by_via[c.get("discovered_via") or "manual"] = \
            by_via.get(c.get("discovered_via") or "manual", 0) + 1
    if by_via:
        lines.append("  discovered via: " + ", ".join(
            f"{k} {v}" for k, v in sorted(by_via.items(), key=lambda kv: -kv[1])))
    crawled = [c for c in companies if (c.get("last_yield") or -1) >= 0]
    if crawled:
        fruitful = sum(1 for c in crawled if c["last_yield"] > 0)
        lines.append(f"  crawled at least once: {len(crawled)} "
                     f"({fruitful} produced matching listings last time)")
    facts = db.all_company_facts()
    with_data = sum(1 for f in facts.values() if f.get("source") != "none")
    lines.append(f"  company facts cached: {len(facts)} "
                 f"({with_data} with size/age data)")

    # ---- verdict ----
    lines.append("\n=== Read ===")
    lines.append(_verdict(by_source, scored, runs))
    return "\n".join(lines)


def _verdict(by_source, scored, runs) -> str:
    notes = []
    healthy = [r for r in runs if not r["errors"] and r["fetched"] > 0]
    erroring = [r for r in runs if r["errors"]]
    if erroring:
        notes.append("Sources erroring on their last run: "
                     + ", ".join(f"{r['source']}" for r in erroring)
                     + ". Collection is losing volume here.")
    if len(healthy) < 5:
        notes.append(f"Only {len(healthy)} source(s) fetched cleanly last "
                     "run — breadth depends on widening this.")
    non_adzuna = sum(len(v) for k, v in by_source.items() if k != "adzuna")
    adzuna = len(by_source.get("adzuna", []))
    if adzuna and non_adzuna < adzuna:
        notes.append(f"Adzuna is {adzuna} of "
                     f"{adzuna + non_adzuna} stored listings — heavy "
                     "single-aggregator dependence.")
    if scored:
        below = sum(1 for l in scored if (l.score or 0) < CULL_THRESHOLD)
        if below > len(scored) * 0.5:
            notes.append(f"{below}/{len(scored)} live scored listings are "
                         "below the cull threshold — either matches are "
                         "genuinely weak or scoring is strict.")
    return "\n".join(f"  - {n}" for n in notes) or "  - Nothing alarming."
