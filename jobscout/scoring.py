"""Fit scoring: deterministic profile-vs-listing components plus an
optional semantic (embedding) component.

Every component returns a float in [0, 1] or None ("can't judge — the
profile doesn't specify this"). None components drop out and the weights
renormalize over what's left, so a sparse profile still yields sane
scores. Dealbreakers don't participate in the weighted sum; they cap the
final score outright.

The semantic component uses sentence-transformers (all-MiniLM-L6-v2) when
installed (pip install -e .[score]); listing vectors are cached in SQLite
so each listing is embedded once. Without it, scoring is deterministic
only — the pipeline never fails over a missing optional dependency.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Optional

from rapidfuzz import fuzz, utils

from .db import Database
from .models import Listing, Profile
from .normalize import hard_filter_reason

WEIGHTS = {
    "title": 0.20,
    "semantic": 0.20,
    "history": 0.15,   # similarity to jobs the user applied to / liked
    "skills": 0.15,
    "salary": 0.10,
    "arrangement": 0.10,
    "location": 0.05,
    "keywords": 0.05,
}
# positives need real text and enough examples to form a stable centroid
HISTORY_MIN_EXAMPLES = 3
HISTORY_MIN_DESC = 100
DEALBREAKER_CAP = 0.15
EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

# a listing matching this many of the profile's strongest skills counts as
# full skill coverage — postings list a handful of tools, so dividing by a
# 30-skill profile's total weight just pins the component near zero
SKILLS_SATURATION_TOP_N = 5

# raw-cosine windows mapped to [0, 1] per semantic component. MiniLM
# cosines cluster tightly (profile-vs-listing ~0.0-0.6; listing-vs-listing
# centroids higher, ~0.3-0.8); the old (cos+1)/2 mapping compressed the
# entire corpus into a ~0.04-stdev band with no ranking power. Windows
# calibrated from the observed distribution over ~1500 stored listings.
SIM_WINDOWS = {
    "semantic": (0.05, 0.60),
    "history": (0.30, 0.85),
}

_GENERIC_US = {"us", "usa", "united states", "anywhere", "nationwide"}


# ---------- deterministic components ----------

def score_title(listing: Listing, profile: Profile) -> Optional[float]:
    if not profile.target_titles:
        return None
    return max(fuzz.token_set_ratio(listing.title, t,
                                    processor=utils.default_process)
               for t in profile.target_titles) / 100.0


def _skill_present(name: str, text: str) -> bool:
    # word boundaries so "r"/"go"/"c" don't match inside other words
    return re.search(rf"(?<![\w+#]){re.escape(name.lower())}(?![\w+#])",
                     text) is not None


def score_skills(listing: Listing, profile: Profile) -> Optional[float]:
    """Weighted skill coverage, saturating at the profile's top-N skills:
    a posting that names several of the user's strongest skills is a full
    match even if the profile lists thirty. (Normalizing by every skill
    punished thorough profiles — no job posting mentions Vim AND SVN AND
    SOAP, so the component sat near zero for everything.)"""
    if not profile.skills:
        return None
    text = f"{listing.title}\n{listing.description}".lower()
    weights = sorted((s.proficiency * (1.0 if s.enjoys else 0.3)
                      for s in profile.skills), reverse=True)
    saturation = sum(weights[:SKILLS_SATURATION_TOP_N])
    if not saturation:
        return None
    matched = sum(s.proficiency * (1.0 if s.enjoys else 0.3)
                  for s in profile.skills
                  if _skill_present(s.name, text))
    return min(1.0, matched / saturation)


def score_salary(listing: Listing, profile: Profile) -> Optional[float]:
    if not profile.min_salary:
        return None
    best = listing.salary_max or listing.salary_min
    if best is None:
        return 0.5  # unlisted comp: neutral, not disqualifying
    return min(1.0, best / profile.min_salary)


def score_arrangement(listing: Listing, profile: Profile) -> Optional[float]:
    if not profile.arrangements or len(profile.arrangements) == 3:
        return None  # user accepts everything
    if listing.arrangement == "unknown":
        return 0.5
    return 1.0 if listing.arrangement in profile.arrangements else 0.0


def score_location(listing: Listing, profile: Profile) -> Optional[float]:
    if not profile.locations:
        return None
    if listing.arrangement == "remote" and "remote" in profile.arrangements:
        return 1.0
    if not listing.location:
        return 0.5
    loc = listing.location.lower()
    loc_tokens = set(re.findall(r"[a-z]+", loc))
    for want in profile.locations:
        w = want.lower().strip()
        if w in _GENERIC_US:
            return 1.0  # country-level acceptance; sources are US-filtered
        if set(re.findall(r"[a-z]+", w)) & loc_tokens:
            return 1.0
    return 0.0


def score_keywords(listing: Listing, profile: Profile) -> Optional[float]:
    """Learned term weights from the feedback loop (phase 6 writes them).
    Positive weights pull toward 1, negative toward 0, centered on 0.5."""
    if not profile.keyword_weights:
        return None
    text = f"{listing.title}\n{listing.description}".lower()
    total = sum(w for term, w in profile.keyword_weights.items()
                if term.lower() in text)
    return max(0.0, min(1.0, 0.5 + total))


# "must hold an active TS/SCI" is a hard no for someone without one;
# "ability to obtain a clearance" is not — employers sponsor those. The
# naive substring match can't tell them apart (and fires on "no clearance
# required"), so clearance-flavored dealbreakers get a real detector.
# Strong demands name an existing credential; the weak "clearance
# required" phrasing only counts when no waiver softens it.
_CLEARANCE_STRONG_RE = re.compile(
    r"(?:active|current)\s+(?:[\w/-]+\s+){0,3}clearance"
    r"|(?:must|required to)\s+(?:currently\s+)?(?:hold|possess|have)"
    r"[^.\n]{0,40}clearance"
    r"|\bts/sci\b|\btop\s+secret\b",
    re.I)
_CLEARANCE_WEAK_RE = re.compile(
    r"clearance\s+(?:is\s+)?required", re.I)
_CLEARANCE_WAIVED_RE = re.compile(
    r"(?:no|without)\s+(?:security\s+)?clearance"
    r"|clearance\s+(?:is\s+)?not\s+required"
    r"|(?:able|ability|eligible|eligibility|willing(?:ness)?)\s+to\s+obtain",
    re.I)
# context that neutralizes a strong match (windows around the match):
# "ability to obtain and maintain an Active Top Secret" is a sponsorship
# track, not a demand; "active Secret Clearance is preferred" and "those
# with an active clearance will receive a 10% differential" are perks
_CLEARANCE_OBTAIN_BEFORE_RE = re.compile(
    r"obtain|pursu|sponsor|may require", re.I)
_CLEARANCE_SOFT_AFTER_RE = re.compile(
    r"preferred|a plus|desired|nice to have|receive|differential|bonus",
    re.I)


def clearance_required(text: str) -> bool:
    """True when the posting demands an EXISTING security clearance.
    Obtain-and-maintain sponsorship tracks, 'clearance preferred', and
    clearance-holder perks don't count — an uncleared candidate can still
    apply to those. Calibrated against real defense-adjacent postings."""
    for m in _CLEARANCE_STRONG_RE.finditer(text):
        before = text[max(0, m.start() - 60):m.start()]
        after = text[m.end():m.end() + 40]
        if _CLEARANCE_OBTAIN_BEFORE_RE.search(before):
            continue
        if _CLEARANCE_SOFT_AFTER_RE.search(after):
            continue
        return True
    return bool(_CLEARANCE_WEAK_RE.search(text)
                and not _CLEARANCE_WAIVED_RE.search(text))


def dealbreaker_hit(listing: Listing, profile: Profile) -> str:
    """Return the matched dealbreaker/excluded-industry term, or ''."""
    text = f"{listing.title}\n{listing.description}".lower()
    for term in list(profile.dealbreakers) + list(profile.industries_excluded):
        t = term.lower().strip()
        if not t:
            continue
        if "clearance" in t:
            if clearance_required(text) or (
                    t in text and not _CLEARANCE_WAIVED_RE.search(text)):
                return term
            continue
        if t in text:
            return term
    return ""


def deterministic_components(listing: Listing,
                             profile: Profile) -> dict[str, Optional[float]]:
    return {
        "title": score_title(listing, profile),
        "skills": score_skills(listing, profile),
        "salary": score_salary(listing, profile),
        "arrangement": score_arrangement(listing, profile),
        "location": score_location(listing, profile),
        "keywords": score_keywords(listing, profile),
    }


def combine(components: dict[str, Optional[float]]) -> float:
    """Weighted average over the components that could be judged."""
    present = {k: v for k, v in components.items()
               if v is not None and k in WEIGHTS}
    if not present:
        return 0.5
    total_weight = sum(WEIGHTS[k] for k in present)
    return sum(WEIGHTS[k] * v for k, v in present.items()) / total_weight


# ---------- semantic component ----------

class Embedder:
    """sentence-transformers wrapper with a per-listing SQLite cache.
    Construction raises ImportError when the extra isn't installed;
    callers treat that as 'run deterministic-only'."""

    def __init__(self, db: Database, model_name: str = EMBED_MODEL):
        from sentence_transformers import SentenceTransformer  # noqa: PLC0415
        import numpy as np  # noqa: PLC0415
        self._np = np
        self.model_name = model_name
        self.model = SentenceTransformer(model_name)
        self.db = db

    @staticmethod
    def profile_text(profile: Profile) -> str:
        skills = ", ".join(s.name for s in profile.skills if s.enjoys)
        exp = "; ".join(f"{e.title} at {e.company}: {e.summary}"
                        for e in profile.experiences)
        return (f"{profile.narrative}\n"
                f"Target roles: {', '.join(profile.target_titles)}\n"
                f"Skills: {skills}\nExperience: {exp}")

    @staticmethod
    def listing_text(listing: Listing) -> str:
        return f"{listing.title}\n{listing.description[:3000]}"

    def _embed(self, text: str):
        vec = self.model.encode([text], normalize_embeddings=True)[0]
        return vec.astype(self._np.float32)

    def listing_vector(self, listing: Listing):
        cached = self.db.get_embedding(listing.listing_id, self.model_name)
        if cached is not None:
            return self._np.frombuffer(cached, dtype=self._np.float32)
        vec = self._embed(self.listing_text(listing))
        self.db.save_embedding(listing.listing_id, self.model_name,
                               vec.tobytes())
        return vec

    def warm_cache(self, listings: list[Listing], batch_size: int = 64) -> int:
        """Embed every uncached listing in batches (one encode call per
        batch instead of per listing — the difference between seconds and
        minutes on a big collect). Returns how many were embedded."""
        missing = [l for l in listings
                   if self.db.get_embedding(l.listing_id,
                                            self.model_name) is None]
        for start in range(0, len(missing), batch_size):
            batch = missing[start:start + batch_size]
            vecs = self.model.encode([self.listing_text(l) for l in batch],
                                     normalize_embeddings=True)
            for l, vec in zip(batch, vecs):
                self.db.save_embedding(
                    l.listing_id, self.model_name,
                    vec.astype(self._np.float32).tobytes())
        return len(missing)

    def similarity(self, profile_vec, listing: Listing,
                   window: tuple[float, float] = SIM_WINDOWS["semantic"]
                   ) -> float:
        """Cosine similarity mapped through a calibrated window to [0, 1].
        Raw cosines over real corpora occupy a narrow band; stretching
        that band restores ranking power (see SIM_WINDOWS)."""
        sim = float(profile_vec @ self.listing_vector(listing))
        lo, hi = window
        return max(0.0, min(1.0, (sim - lo) / (hi - lo)))

    def centroid(self, listings: list[Listing]):
        """Normalized mean vector of the given listings, or None."""
        if not listings:
            return None
        vecs = [self.listing_vector(l) for l in listings]
        mean = self._np.mean(vecs, axis=0)
        norm = self._np.linalg.norm(mean)
        return mean / norm if norm > 0 else None


# ---------- pipeline ----------

@dataclass
class ScoreReport:
    scored: int = 0
    semantic: bool = False
    dealbreakers: int = 0
    filtered: int = 0
    top: list[Listing] = field(default_factory=list)

    def summary(self, n: int = 10) -> str:
        mode = "deterministic + semantic" if self.semantic else \
            "deterministic only (pip install -e .[score] for embeddings)"
        # ASCII only: Windows consoles often run cp1252 and choke on arrows
        lines = [f"Scored {self.scored} listings ({mode}); "
                 f"{self.dealbreakers} hit a dealbreaker; "
                 f"{self.filtered} hard-filtered -> hidden.", ""]
        for l in self.top[:n]:
            lines.append(f"  {l.score:.2f}  [{l.listing_id}] "
                         f"{l.company} — {l.title}")
        return "\n".join(lines)


def score_listings(db: Database, profile: Profile,
                   rescore: bool = False,
                   embedder: Optional[Embedder] = None) -> ScoreReport:
    report = ScoreReport(semantic=embedder is not None)
    all_rows = db.all_listings()

    # "history" component: centroid of hand-picked positives with real text
    history_vec = None
    if embedder is not None:
        positives = [l for l in all_rows
                     if l.status in ("applied", "submitted", "interested")
                     and len(l.description) >= HISTORY_MIN_DESC]
        if len(positives) >= HISTORY_MIN_EXAMPLES:
            history_vec = embedder.centroid(positives)

    listings = []
    for l in all_rows:
        if l.status in ("rejected", "hidden"):
            continue
        # requirements sweep: catches rows stored before a filter existed
        # or whose arrangement only became known after a source refresh.
        # never applied to listings the user already marked interested.
        if l.status in ("new", "presented"):
            reason = hard_filter_reason(l, profile)
            if reason:
                db.mark_filtered(l.listing_id, reason)
                report.filtered += 1
                continue
        if rescore or l.score is None:
            listings.append(l)

    profile_vec = None
    if embedder is not None:
        profile_vec = embedder._embed(Embedder.profile_text(profile))
        if hasattr(embedder, "warm_cache"):
            embedder.warm_cache(listings)  # batch-embed the uncached ones

    for l in listings:
        components = deterministic_components(l, profile)
        if embedder is not None:
            components["semantic"] = embedder.similarity(
                profile_vec, l, window=SIM_WINDOWS["semantic"])
            if history_vec is not None:
                components["history"] = embedder.similarity(
                    history_vec, l, window=SIM_WINDOWS["history"])
        score = combine(components)
        rationale = ""
        hit = dealbreaker_hit(l, profile)
        if hit:
            score = min(score, DEALBREAKER_CAP)
            rationale = f"dealbreaker: {hit}"
            report.dealbreakers += 1
        breakdown = {k: round(v, 4) for k, v in components.items()
                     if v is not None}
        # a rescore must not throw away an LLM verdict: keep the judge's
        # fit score and re-blend it against the fresh mechanical score
        # (and keep its rationale) instead of silently reverting the row
        # to mechanical-only
        llm_fit = (l.score_breakdown or {}).get("llm")
        if llm_fit is not None and not hit:
            from .judge import JUDGE_BLEND
            breakdown["mech"] = round(score, 4)
            breakdown["llm"] = llm_fit
            # blend from the rounded mech — the same value a later
            # --rejudge blends against, so the two paths agree
            score = ((1 - JUDGE_BLEND) * breakdown["mech"]
                     + JUDGE_BLEND * llm_fit)
            rationale = l.rationale
        db.update_score(l.listing_id, round(score, 4), breakdown, rationale)
        if not l.resume:  # first scoring decides the resume suggestion
            from .autofill import suggest_resume
            l.resume = suggest_resume(l)
            db.set_resume_hint(l.listing_id, l.resume)
        l.score = score
        report.scored += 1

    report.top = sorted(listings, key=lambda x: x.score or 0, reverse=True)
    return report
