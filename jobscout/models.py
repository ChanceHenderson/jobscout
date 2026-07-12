"""Core data models for JobScout."""
from __future__ import annotations

import json
from dataclasses import dataclass, field, asdict
from datetime import datetime, timezone
from enum import Enum
from typing import Optional


class WorkArrangement(str, Enum):
    REMOTE = "remote"
    HYBRID = "hybrid"
    ONSITE = "onsite"
    UNKNOWN = "unknown"


@dataclass
class SkillEntry:
    name: str
    proficiency: int = 3  # 1-5 self-rating
    years: Optional[float] = None
    enjoys: bool = True   # skill user wants to keep using vs. tolerates


@dataclass
class ExperienceEntry:
    title: str
    company: str = ""
    years: Optional[float] = None
    summary: str = ""


@dataclass
class Profile:
    """The user's professional profile. Stored as a single JSON blob in SQLite,
    versioned so the feedback loop can evolve it over time."""
    name: str = ""
    narrative: str = ""                       # free-text professional summary
    experiences: list[ExperienceEntry] = field(default_factory=list)
    skills: list[SkillEntry] = field(default_factory=list)
    target_titles: list[str] = field(default_factory=list)
    seniority: str = ""                       # e.g. senior, staff, manager
    min_salary: Optional[int] = None          # annual, in salary_currency
    salary_currency: str = "USD"
    arrangements: list[str] = field(default_factory=lambda: ["remote", "hybrid", "onsite"])
    exclude_contract: bool = True             # drop contract/temp roles outright
    max_age_days: Optional[int] = None        # drop postings older than this
    locations: list[str] = field(default_factory=list)   # acceptable metros / "US"
    search_terms: list[str] = field(default_factory=list)  # queries fed to sources
    industries_preferred: list[str] = field(default_factory=list)
    industries_excluded: list[str] = field(default_factory=list)
    dealbreakers: list[str] = field(default_factory=list)  # free-text hard nos
    # learned keyword weights, mutated by the feedback loop: term -> weight
    keyword_weights: dict[str, float] = field(default_factory=dict)
    # short preference notes distilled from feedback reasons; shown to the
    # LLM judge so lessons carry into future rubric scoring
    learned_notes: list[str] = field(default_factory=list)
    # application-form data (name parts, contact, EEO self-ID, work auth,
    # links, …) captured by the interview's application section. String
    # values; keys listed in interview.APPLICANT_QUESTIONS.
    applicant: dict[str, str] = field(default_factory=dict)
    # answers harvested from questions the user filled by hand during
    # apply sessions: normalized question text -> their answer. Reused on
    # future forms via fuzzy label match.
    custom_answers: dict[str, str] = field(default_factory=dict)
    updated_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())

    def to_json(self) -> str:
        return json.dumps(asdict(self), indent=2)

    @classmethod
    def from_json(cls, raw: str) -> "Profile":
        data = json.loads(raw)
        data["experiences"] = [ExperienceEntry(**e) for e in data.get("experiences", [])]
        data["skills"] = [SkillEntry(**s) for s in data.get("skills", [])]
        known = {f for f in cls.__dataclass_fields__}
        return cls(**{k: v for k, v in data.items() if k in known})


@dataclass
class Listing:
    """A normalized job listing. `fingerprint` fields support dedup;
    a canonical listing may carry several source URLs."""
    company: str
    title: str
    description: str
    url: str
    source: str                                # adapter name, e.g. "greenhouse"
    listing_id: Optional[int] = None           # db primary key
    location: str = ""
    arrangement: str = WorkArrangement.UNKNOWN.value
    salary_min: Optional[int] = None
    salary_max: Optional[int] = None
    salary_currency: str = "USD"
    salary_raw: str = ""                       # original comp text if any
    posted_at: Optional[str] = None            # ISO date if the source provides it
    first_seen: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    alt_urls: list[str] = field(default_factory=list)  # duplicate postings elsewhere
    # source-provided pills: employment type, department, category, etc.
    tags: list[str] = field(default_factory=list)
    # which resume reads better here: "standard" | "code_editor"
    resume: str = ""
    # scoring
    score: Optional[float] = None
    score_breakdown: dict[str, float] = field(default_factory=dict)
    rationale: str = ""                        # LLM-generated fit rationale
    pros: list[str] = field(default_factory=list)   # LLM strengths (green)
    cons: list[str] = field(default_factory=list)   # LLM concerns (red)
    status: str = "new"                        # new | presented | interested | rejected | hidden
