"""JobSpy adapter: Indeed, Google Jobs, ZipRecruiter, and LinkedIn guest
results via the python-jobspy library.

Best-effort by design (agreed policy): polite volume, no auth, no
countermeasure evasion. What politeness looks like here:
- each site is queried SEPARATELY, so one site's block doesn't taint
  the others and we can stop bothering a site that says no;
- an in-run circuit breaker: the first failure (or empty response) from
  a site skips it for the rest of the run instead of hammering it once
  per search term — repeated hits against a 403 is exactly what
  scraper-detection heuristics escalate on;
- a fixed pause between site calls;
- the site list is configurable (secrets.json "jobspy"."sites" or
  JOBSCOUT_JOBSPY_SITES) so a persistently hostile site — ZipRecruiter
  has been 403ing — can simply be dropped; Adzuna carries much of the
  same inventory and dedup collapses the overlap.

Imported lazily so the rest of JobScout works without the heavy
dependency — pip install -e .[collect]
"""
from __future__ import annotations

import math
import time
from typing import Iterable

from ..config import get_secret
from ..models import Listing
from .base import (SearchQuery, SourceAdapter, SourceUnavailable,
                   detect_arrangement)

DEFAULT_SITES = "indeed,google,zip_recruiter,linkedin"

DEFAULT_HOURS_OLD = 72  # when the profile doesn't set a window
RESULTS_PER_SITE = 25   # per search term — keep volume polite
PAUSE_BETWEEN_CALLS = 8.0  # seconds between site queries


def _annualize(amount, interval: str):
    if amount is None:
        return None
    mult = {"hourly": 2080, "daily": 260, "weekly": 52, "monthly": 12}.get(
        (interval or "").lower(), 1)
    return int(amount * mult)


class JobSpyAdapter(SourceAdapter):
    name = "jobspy"

    def __init__(self, http=None):
        super().__init__(http)
        raw = get_secret("jobspy", "sites", "JOBSCOUT_JOBSPY_SITES",
                         DEFAULT_SITES)
        self.sites = [s.strip() for s in raw.split(",") if s.strip()]

    def fetch(self, query: SearchQuery,
              companies: Iterable[dict] = ()) -> list[Listing]:
        try:
            from jobspy import scrape_jobs
        except ImportError as e:
            raise SourceUnavailable(
                "python-jobspy not installed — pip install -e .[collect]"
            ) from e

        location = query.locations[0] if query.locations else "USA"
        hours_old = (query.max_age_days * 24 if query.max_age_days
                     else DEFAULT_HOURS_OLD)
        out: list[Listing] = []
        seen: set[str] = set()
        benched: set[str] = set()   # sites that failed this run
        first_call = True

        for term in query.terms or [""]:
            for site in self.sites:
                if site in benched:
                    continue
                if not first_call:
                    time.sleep(PAUSE_BETWEEN_CALLS)
                first_call = False
                try:
                    df = scrape_jobs(
                        site_name=[site],
                        search_term=term,
                        google_search_term=f"{term} jobs in {location}",
                        location=location,
                        results_wanted=RESULTS_PER_SITE,
                        hours_old=hours_old,
                        is_remote=query.remote_ok and not query.locations,
                        country_indeed="USA",
                        verbose=0,
                    )
                    rows = df.to_dict("records")
                except Exception:  # noqa: BLE001 — blocked/network/parse
                    benched.add(site)
                    print(f"  jobspy: {site} failed — skipping it for the "
                          "rest of this run")
                    continue
                if not rows:
                    # empty could be legit, but repeating the same empty
                    # query per term only builds a bursty request pattern
                    benched.add(site)
                    continue
                out.extend(self._to_listings(rows, seen))
        return out

    def _to_listings(self, rows: list[dict], seen: set[str]) -> list[Listing]:
        out: list[Listing] = []
        for row in rows:
            # pandas fills missing cells with NaN floats, and NaN is
            # truthy, so `row.get("x") or ""` leaks floats into the
            # Listing and crashes normalization downstream. _str() coerces
            # every text field to a clean string first.
            url = _str(row.get("job_url"))
            if not url or url in seen:
                continue
            seen.add(url)
            interval = _str(row.get("interval"))
            salary_min = _annualize(_num(row.get("min_amount")), interval)
            salary_max = _annualize(_num(row.get("max_amount")), interval)
            salary_raw = ""
            if salary_min or salary_max:
                salary_raw = (f"{_str(row.get('min_amount'))}-"
                              f"{_str(row.get('max_amount'))} "
                              f"{_str(row.get('currency')) or 'USD'} "
                              f"{interval}").strip()
            loc = _str(row.get("location"))
            title = _str(row.get("title"))
            # NaN is truthy, so test the value explicitly, not its bool
            is_remote = row.get("is_remote") is True
            arrangement = ("remote" if is_remote
                           else detect_arrangement(loc, title))
            site = _str(row.get("site")) or self.name
            tags = []
            job_type = _str(row.get("job_type"))
            if job_type:
                tags += [t.strip().replace("fulltime", "full-time")
                                 .replace("parttime", "part-time")
                         for t in job_type.split(",") if t.strip()]
            if is_remote:
                tags.append("Remote")
            industry = _str(row.get("company_industry"))
            if industry:
                tags.append(industry)
            # the direct employer link (often an ATS URL) rides along as
            # a mirror: dedup prefers it and discovery harvests the slug
            alt_urls = []
            direct = _str(row.get("job_url_direct"))
            if direct and direct != url:
                alt_urls.append(direct)
            posted = _str(row.get("date_posted"))
            out.append(Listing(
                company=_str(row.get("company")),
                title=title,
                description=_str(row.get("description")),
                url=url,
                source=f"{self.name}:{site}",
                location=loc,
                arrangement=arrangement,
                salary_min=salary_min,
                salary_max=salary_max,
                salary_currency=_str(row.get("currency")) or "USD",
                salary_raw=salary_raw,
                posted_at=posted or None,
                tags=tags,
                alt_urls=alt_urls,
            ))
        return out


def _num(v):
    """pandas hands back NaN floats for missing amounts."""
    if v is None:
        return None
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return None if math.isnan(f) else f


def _str(v) -> str:
    """Coerce a pandas cell to a clean string. NaN floats (missing
    values) and None become "" — crucially, NaN is truthy, so the
    naive `v or ""` idiom would leak the float through."""
    if v is None:
        return ""
    if isinstance(v, float) and math.isnan(v):
        return ""
    return str(v).strip()
