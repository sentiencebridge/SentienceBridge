"""Deterministic, dependency-free curiosity and reflection utilities.

These functions do not make network calls or modify persistent memory. Integrate
only after reviewing the worker's actual state schema and tests.
"""
from __future__ import annotations
import re
from collections import Counter
from dataclasses import dataclass, asdict
from typing import Iterable

STOP = {"about","after","again","their","there","which","would","could","should","these","those","where","while","through","because","being","have","with","from","that","this","what","when","then","into","your","they","them","were","been","also","more","some","than","each","over","under"}

def terms(text: str) -> list[str]:
    return [w for w in re.findall(r"[a-z]{4,}", text.lower()) if w not in STOP]

@dataclass
class CuriosityQuestion:
    question: str
    topic: str
    reason: str
    priority: float

def generate_questions(research_notes: Iterable[str], known_topics: Iterable[str] = (), limit: int = 3) -> list[dict]:
    """Propose bounded follow-up questions; never assert that gaps imply awareness."""
    notes = list(research_notes)
    if not 0 <= limit <= 20:
        raise ValueError("limit must be between 0 and 20")
    counts = Counter(w for note in notes for w in terms(note))
    known = {t.lower().strip() for t in known_topics}
    candidates = []
    for topic, count in counts.most_common():
        if topic in known:
            continue
        candidates.append(asdict(CuriosityQuestion(
            question=f"What evidence would help explain {topic}, and what remains uncertain?",
            topic=topic,
            reason="Repeated in recent research notes but not in the known-topic list",
            priority=round(min(count / max(len(notes), 1), 1.0), 3),
        )))
        if len(candidates) >= limit:
            break
    return candidates

def reflect(previous_claims: Iterable[str], new_evidence: Iterable[str]) -> dict:
    """Produce a review queue, not an invented judgment of truth or comprehension."""
    claims, evidence = list(previous_claims), list(new_evidence)
    reviews = []
    for claim in claims:
        a = set(terms(claim))
        matches = [i for i, item in enumerate(evidence) if a & set(terms(item))]
        reviews.append({
            "claim": claim,
            "related_evidence_indices": matches,
            "status": "needs_evaluation" if matches else "no_related_evidence_found",
            "reflection_question": "Does the new evidence support, contradict, or leave this claim unresolved?",
        })
    return {
        "claims_reviewed": len(claims),
        "new_evidence_count": len(evidence),
        "reviews": reviews,
        "limitations": "Keyword overlap is not verification. Human or validated automated evaluation is required before updating beliefs.",
    }
