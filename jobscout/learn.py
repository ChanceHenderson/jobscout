"""Feedback learning: turn dashboard verdicts into profile adjustments.

Two layers, both idempotent per feedback row (rows are marked processed):

1. Deterministic — terms from the listing title and, more strongly, from
   the free-text reason nudge profile.keyword_weights up (interested) or
   down (rejected). Weights decay each run and are clamped, so no single
   verdict dominates and stale preferences fade. score_keywords (phase 4)
   already consumes these weights.

2. LLM-assisted (optional) — the local model reads the batch of verdicts
   with reasons and distills durable preference notes ("prefers small
   teams", "avoid ad-tech") plus extra term suggestions. Notes go to
   profile.learned_notes, which the judge's rubric prompt includes. When
   Ollama is unavailable the deterministic layer still runs alone.

Every learn run saves a new profile version — history is never lost.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from .db import Database
from .llm import OllamaClient, OllamaError
from .models import Profile

TERM_DELTA = 0.05          # per appearance in a listing title
REASON_DELTA = 0.10        # reasons are explicit signal — count double
LLM_DELTA = 0.08           # per LLM-suggested term
WEIGHT_CLAMP = 0.30        # single term can't exceed this influence
DECAY = 0.95               # applied to existing weights each run
PRUNE_BELOW = 0.01
MAX_NOTES = 20

STOPWORDS = {
    "a", "an", "and", "at", "be", "but", "by", "for", "from", "i", "in",
    "is", "it", "my", "of", "on", "or", "our", "so", "the", "this", "to",
    "too", "very", "was", "we", "with", "you", "your", "they", "that",
    "not", "no", "yes", "job", "role", "position", "company", "work",
    "like", "love", "hate", "want", "dont", "don't", "really", "seems",
    "looks", "good", "bad", "great", "nice", "ok", "okay",
    # title boilerplate that carries no preference signal
    "senior", "junior", "staff", "lead", "principal", "engineer",
    "developer", "manager", "ii", "iii", "iv",
    # comparatives/quantifiers common in reasons ("more than a month old")
    "more", "than", "less", "over", "about", "have", "has",
    # staleness vocabulary — max_age_days handles freshness structurally;
    # these words appearing in a description say nothing about fit
    "old", "older", "ago", "month", "months", "week", "weeks", "day",
    "days", "posted", "posting", "listed", "listing", "indication",
    # arrangement vocabulary — the arrangement component owns this signal.
    # naive sign-learning gets it exactly backwards: "on-site, not remote"
    # on a rejection pushed "remote" NEGATIVE for a remote-only candidate
    "remote", "onsite", "on-site", "hybrid", "site", "office",
    # apply-flow boilerplate that leaked in via auto-recorded reasons
    "via", "apply", "applied", "application", "jobscout",
    "presently", "currently", "hold", "requires", "required", "experience",
}


def _noise_term(term: str) -> bool:
    """A learned term is noise when every word in it is a stopword —
    catches polluted bigrams like 'via jobscout' already in stored
    profiles, which decay alone would take many runs to purge."""
    return all(w in STOPWORDS for w in term.split())

_WORD_RE = re.compile(r"[a-z][a-z0-9+#.]*")

LEARN_SCHEMA = {
    "type": "object",
    "properties": {
        "liked_terms": {"type": "array", "items": {"type": "string"},
                        "maxItems": 8},
        "disliked_terms": {"type": "array", "items": {"type": "string"},
                           "maxItems": 8},
        "notes": {"type": "array", "items": {"type": "string"},
                  "maxItems": 12},
    },
    "required": ["liked_terms", "disliked_terms", "notes"],
}


def extract_terms(text: str, max_terms: int = 12) -> list[str]:
    """Meaningful unigrams + adjacent bigrams, stopwords removed."""
    words = _WORD_RE.findall(text.lower())
    kept = [w for w in words if w not in STOPWORDS and len(w) > 1]
    terms: list[str] = []
    for w in kept:
        if w not in terms:
            terms.append(w)
    for a, b in zip(words, words[1:]):
        if a not in STOPWORDS and b not in STOPWORDS \
                and len(a) > 1 and len(b) > 1:
            bigram = f"{a} {b}"
            if bigram not in terms:
                terms.append(bigram)
    return terms[:max_terms]


def _llm_prompt(rows, existing_notes: list[str]) -> str:
    lines = []
    for r in rows:
        reason = f' Reason: "{r["reason"]}"' if r["reason"] else ""
        lines.append(f'- {r["verdict"].upper()}: "{r["title"]}" '
                     f'at {r["company"]}.{reason}')
    notes_block = ""
    if existing_notes:
        notes_block = ("\nNotes already on file from earlier feedback:\n"
                       + "\n".join(f"- {n}" for n in existing_notes) + "\n")
    return f"""A job seeker reviewed listings and gave these verdicts:

{chr(10).join(lines)}
{notes_block}
Distill what this reveals about their durable preferences.
- liked_terms / disliked_terms: lowercase technology, domain, or job-trait
  keywords likely to appear in future job descriptions (max 8 each; only
  what the verdicts actually support).
- notes: the COMPLETE updated set of preference statements for a recruiter
  to remember (max 12). Start from the notes on file: keep the ones still
  supported, merge near-duplicates into one, resolve contradictions in
  favor of the newer verdicts, and add anything new these verdicts show,
  e.g. "prefers infrastructure-heavy roles". Only well-supported notes —
  this list REPLACES the notes on file."""


@dataclass
class LearnReport:
    processed: int = 0
    terms_up: list[str] = field(default_factory=list)
    terms_down: list[str] = field(default_factory=list)
    notes_added: list[str] = field(default_factory=list)
    llm_used: bool = False
    llm_error: str = ""

    def summary(self) -> str:
        if not self.processed:
            return "No unprocessed feedback — review some listings first."
        lines = [f"Learned from {self.processed} feedback rows "
                 f"({'with' if self.llm_used else 'without'} LLM help)."]
        if self.llm_error:
            lines.append(f"  LLM skipped: {self.llm_error}")
        if self.terms_up:
            lines.append(f"  boosted: {', '.join(sorted(set(self.terms_up)))}")
        if self.terms_down:
            lines.append(f"  dampened: {', '.join(sorted(set(self.terms_down)))}")
        for n in self.notes_added:
            lines.append(f"  noted: {n}")
        return "\n".join(lines)


def _bump(weights: dict[str, float], term: str, delta: float,
          report: LearnReport) -> None:
    term = term.lower().strip()
    if not term or _noise_term(term):
        return
    weights[term] = max(-WEIGHT_CLAMP,
                        min(WEIGHT_CLAMP, weights.get(term, 0.0) + delta))
    (report.terms_up if delta > 0 else report.terms_down).append(term)


def learn(db: Database, profile: Profile,
          client: OllamaClient | None = None) -> LearnReport:
    report = LearnReport()
    rows = db.unprocessed_feedback()
    if not rows:
        return report

    weights = {t: w * DECAY for t, w in profile.keyword_weights.items()
               if not _noise_term(t)}
    weights = {t: w for t, w in weights.items() if abs(w) >= PRUNE_BELOW}

    for r in rows:
        # "applied" is the strongest positive: the user hand-picked it
        sign = 1 if r["verdict"] in ("interested", "applied") else -1
        for term in extract_terms(r["title"], max_terms=6):
            _bump(weights, term, sign * TERM_DELTA, report)
        if r["reason"]:
            for term in extract_terms(r["reason"], max_terms=8):
                _bump(weights, term, sign * REASON_DELTA, report)

    if client is not None:
        try:
            # cap the batch so a big import stays inside the 8k context
            out = client.chat_json(
                _llm_prompt(rows[:60], profile.learned_notes), LEARN_SCHEMA)
            for term in out.get("liked_terms", []):
                _bump(weights, term, LLM_DELTA, report)
            for term in out.get("disliked_terms", []):
                _bump(weights, term, -LLM_DELTA, report)
            # the model returns the consolidated full set (it saw the
            # existing notes): near-duplicates merged, contradictions
            # resolved — REPLACE rather than append, so the list stops
            # accumulating five paraphrases of "prefers remote"
            new_notes = [n.strip() for n in out.get("notes", [])
                         if n.strip()]
            if new_notes:
                report.notes_added = [n for n in new_notes
                                      if n not in profile.learned_notes]
                profile.learned_notes = new_notes[-MAX_NOTES:]
            report.llm_used = True
        except OllamaError as e:
            report.llm_error = str(e)  # deterministic layer already applied

    profile.keyword_weights = weights
    db.save_profile(profile)
    db.mark_feedback_processed([r["id"] for r in rows])
    report.processed = len(rows)
    return report
