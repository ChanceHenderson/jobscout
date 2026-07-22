# JobScout

A local job-search assistant that learns your professional profile, collects
listings from many sources, deduplicates them, scores fit, and learns from
your feedback. Python does the heavy lifting; a local LLM (Ollama on your
RTX 3090) handles fuzzy judgment calls; cloud LLM escalation is optional,
off by default, and budget-capped.

## Status
- [x] Phase 1 — profile interview, SQLite storage, feedback schema
- [x] Phase 2 — source adapters (ATS crawlers, Adzuna, JobSpy: Indeed/Google/ZipRecruiter/LinkedIn-guest)
- [x] Phase 3 — normalization (salary parsing, remote detection) + dedup
- [x] Phase 4 — deterministic + embedding scoring
- [x] Phase 5 — review dashboard with thumbs up/down
- [x] Phase 6 — Ollama rubric scoring + feedback learning
- [x] Phase 7 — application autofill: browser opens, form fills, you submit
- [x] Search breadth — funnel diagnostics (`stats`), ATS slug dragnet
  (Common Crawl + name probing), USAJobs + Hacker News adapters
- [x] Apply robustness — duplicate-application guard, CAPTCHA detection,
  failure diagnostics

## Install
```bash
python -m venv .venv && source .venv/bin/activate   # or .venv\Scripts\activate on Windows
pip install -e .
```

For the JobSpy sources (Indeed, Google Jobs, ZipRecruiter, LinkedIn guest):
```bash
pip install -e .[collect]
```
For semantic scoring (sentence-transformers; large download, runs fine on CPU):
```bash
pip install -e .[score]
```

## Use
```bash
jobscout profile interview   # answer questions; everything is skippable
jobscout profile show        # summary of stored profile
jobscout profile edit        # edit raw JSON in $EDITOR

# register ATS boards to crawl (slug = the company's board id in the URL)
jobscout companies add greenhouse stripe
jobscout companies import companies.csv   # lines of: ats,slug[,name]
jobscout companies discover               # harvest boards from stored URLs
jobscout companies harvest                # Common Crawl slug dragnet (thousands)
jobscout companies probe --seed           # validate known company names -> boards
jobscout companies probe --known          # probe companies already seen in listings
jobscout companies list

jobscout stats                            # collection funnel: sources, drops, scores
jobscout run                              # collect + score + judge + cull, one shot
jobscout collect                          # run every source
jobscout collect --source greenhouse,adzuna
jobscout score                            # rank everything against your profile
jobscout score --no-embed                 # skip the semantic component
jobscout serve                            # review dashboard at localhost:8765
jobscout judge                            # local-LLM second opinion, top 25
jobscout judge --all                      # judge the whole inbox (resumable)
jobscout judge --new                      # post-collect: score + judge what's new
jobscout profile expand                   # LLM-suggested extra search terms
jobscout learn                            # fold your thumbs/reasons into the profile
jobscout purge [--strict]                 # cull inbox by current rules
jobscout relabel                          # fix unknown arrangements (page pills too)
jobscout listings --status new            # quick view, best score first

# application tracking (also feeds the learner with hand-picked positives)
jobscout applications import my_apps.xlsx # or .csv; columns auto-detected
jobscout applications list
jobscout applications add 42 --date 2026-07-11
jobscout applications event 42 --event interview --date 2026-07-18
```
The importer looks for title/company/link/applied-date columns by header
(case-insensitive) and turns any rejection/interview/offer columns into
dated events. Excel needs `pip install -e .[imports]`. Every imported
row counts as an "applied" verdict — the strongest positive signal —
so run `jobscout learn` afterwards.
The database is created as `./jobscout.db` (override with `--db path`).
Profiles are versioned — every save keeps history.

### Company facts
Each company in the pipeline gets a one-time trustworthiness lookup:
founded year and approximate headcount from Wikidata, with the local
LLM filling gaps and adding stability notes (layoffs, churn
reputation) from its training data — always marked `[unverified]`.
Shown on dashboard cards, given to the judge as context, fetched
automatically during `jobscout run`, and backfillable with
`jobscout companies facts`. Honest limitation: no free structured
source for employee turnover exists; the notes are best-effort.

### Local LLM (judge + learn)
`jobscout judge` and the LLM half of `jobscout learn` use Ollama at
`http://127.0.0.1:11434` with `qwen3:14b` (override in `secrets.json`
under `ollama`, or `OLLAMA_HOST` / `JOBSCOUT_OLLAMA_MODEL`). Thinking is
disabled and context capped at 8k so the model stays fully in VRAM.
`learn` degrades gracefully to deterministic keyword learning when
Ollama is off.

### Application autofill
```bash
pip install -e .[apply] && playwright install chromium
jobscout profile applicant     # one-time: application form answers
jobscout apply 42              # or the 🚀 Apply button on the dashboard
```
Opens the posting in a real browser and fills what your profile can
answer: contact details, links, work authorization, EEO self-ID
(voluntary — skipped answers are just flagged per-form), salary, notice
period, and the resume upload (`resumes/` holds a standard and a
code-editor-themed PDF; each listing gets a suggested pick). The local
LLM interprets fields the matcher doesn't recognize and can draft
"why us?" answers when `auto_motivation` is on (always flagged for
review). Hard rules: **it never clicks submit**, never ticks consent
boxes, never touches CAPTCHAs, never creates accounts, and **never
types, stores, or reads back passwords** — account-walled ATSes
(Workday, ADP, iCIMS, Taleo…) open for manual filling. Long-form
behavioral questions are always left to you and listed on the
Submitted tab.

The apply browser keeps a persistent local profile
(`browser_profile/`, gitignored): sign into a job board yourself once
in that window and the session survives future applies. Aggregator
interstitials ("Apply for this job" → "No thanks, take me to the
job") are clicked through automatically — navigation only, never
anything inside a form — and when a listing has a direct ATS mirror,
the apply happens there instead of through the aggregator.

### Adzuna credentials
The Adzuna source uses their official free API — register at
https://developer.adzuna.com/ and put your keys in `secrets.json` in the
project root (copy `secrets.example.json`; the real file is gitignored).
`ADZUNA_APP_ID` / `ADZUNA_APP_KEY` / `ADZUNA_COUNTRY` environment
variables override the file when set. Without credentials the adapter
reports an error on the run and the other sources proceed normally.

### Hard filters
Listings that violate stated requirements never reach the list: if your
profile is remote-only, anything the source marks onsite/hybrid is
dropped at collection (and swept to Hidden on `score` if already
stored); contract/temp/freelance roles are dropped unless the profile
allows them; and with `max_age_days` set, postings older than the
window are dropped (Adzuna and JobSpy are additionally told to filter
server-side) and stored listings expire from the inbox as they age.
With a US location preference on the profile, listings whose location
shows positive foreign evidence (country names, foreign tech-hub
cities, EMEA/APAC/LATAM regions) are dropped outright; "Worldwide",
US-marked, and unrecognized locations stay.
Arrangement detection checks source metadata, tags, the description,
and the location; anything still silent is **assumed onsite** (tagged
`assumed-onsite`) — so remote-only profiles drop it. `jobscout relabel`
re-runs detection over old unknowns, including a headless visit to each
listing page to read its Remote/Hybrid/On-Site pills. Unknown posting
dates are still kept — a missing date isn't staleness.

### Seen-URL cache
Every URL that gets processed (stored, merged, or filtered) is recorded
by canonical identity (session tokens and utm params stripped), so
repeat `collect` runs skip prior work with one indexed lookup per
listing. Use `jobscout collect --refresh` to force re-processing and
refresh stored fields.

## Notes
- Sources: ATS crawlers (Greenhouse, Lever, Ashby, SmartRecruiters),
  remote boards (RemoteOK, WeWorkRemotely, Remotive), USAJobs (federal,
  needs a free key), Hacker News "Who's Hiring" (LLM-parsed), Adzuna
  API, and JobSpy (Indeed, Google Jobs, ZipRecruiter, LinkedIn guest).
  JobSpy sources are best-effort: each site runs in its own thread and
  is queried separately with pauses between its calls; an error benches
  that site for the rest of the run (repeat hits against a 403 make
  blocks worse, not better), and consecutive empty responses bench it
  too. If a site stays hostile, drop it via `jobspy.sites` in
  secrets.json — ZipRecruiter inventory largely reaches you through
  Adzuna anyway. `jobspy.results_per_site` tunes results per search
  term (default 50).
- Collection is concurrent: sources fetch in parallel (they hit
  disjoint hosts) and results are ingested in ATS-first priority order,
  so a run takes about as long as its slowest source. ATS board crawls
  use a bounded thread pool per vendor (default 8, tune via
  `{vendor: {workers: N}}` in secrets.json).
- Aggregator queries are the deduped union of your profile's
  search_terms and target_titles: word-order/word-form duplicates
  collapse, and a term strictly narrower than another is dropped
  (anything it matches, the broader term already matches). Board-crawl
  title matching uses the same union, so a plain "QA Engineer" title
  matches even when only target_titles mentions it. Remote-only
  profiles now ask JobSpy for remote results explicitly, even when a
  location is set, so the per-term result budget isn't wasted on
  onsite roles the hard filter would drop.
- The ATS registry grows itself several ways: any collected URL that
  reveals a greenhouse/lever/ashby/smartrecruiters board auto-registers
  that company (`companies discover` sweeps stored listings the same
  way); `companies harvest` mines the free Common Crawl index for
  thousands of board slugs; `companies probe --seed/--known/--file`
  validates company-name lists against the public board APIs. A large
  registry is crawled incrementally — never-crawled and highest-yield
  boards first, capped per run — and dead boards auto-disable after
  three failed fetches.
- `jobscout stats` shows the collection funnel per source (fetched →
  new → merged → filtered → seen), why listings were dropped, the score
  distribution, and dragnet health — run it to see where volume is won
  or lost.
- ATS re-crawls notice postings that vanished from a company board and
  hide them as closed, so the inbox doesn't accumulate dead jobs.
- Scoring includes a "history" component once at least 3 applied/
  interested listings have real descriptions: similarity to the
  embedding centroid of jobs you demonstrably wanted.
  `jobscout applications backfill` fetches real posting text for
  spreadsheet-imported applications with ATS links.
- Semantic and history similarities are mapped through calibrated
  cosine windows (raw MiniLM cosines cluster in a narrow band); skill
  coverage saturates at your top-5 skills so a long skill list doesn't
  crush the component. `score --rescore` refreshes mechanical
  components but keeps LLM verdicts, re-blending instead of reverting.
- A dealbreaker containing "clearance" uses a context-aware detector:
  postings demanding an ACTIVE clearance are capped; "ability to
  obtain", "clearance preferred", and clearance-holder perks pass.
- The judge prompt includes a deterministic skill-overlap line (which
  of your skills the posting actually names), so strengths/concerns are
  anchored to the text. `learn` consolidates preference notes each run —
  the LLM sees the notes on file and returns a merged set instead of
  appending paraphrases forever.
- No credentials are ever used for scraping; nothing logs into any site.
