"""Decision-level fusion: a weighted log-linear pool over calibrated evidence.

Works for any combination of modalities and any vocabulary, and needs no paired
training data. Rules that keep it honest:

* An unavailable modality is left out entirely. It is never a flat vote.
* Each modality spreads its *doubt* over everything it did not predict, so a
  low-confidence prediction is nearly uninformative.
* A modality cannot rule out words outside its own vocabulary.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class Evidence:
    """``scores`` are probabilities over words; their sum is the modality's confidence mass."""

    modality: str
    scores: dict[str, float]
    vocabulary: frozenset[str] | None = None  # None means open vocabulary
    confidence: float = 0.0
    reliable: bool = True


@dataclass
class Pooled:
    ranking: list[tuple[str, float]]
    contributions: dict[str, float] = field(default_factory=dict)
    conflict: bool = False


FLOOR = 1e-4


def _distribution(evidence: Evidence, words: list[str]) -> np.ndarray:
    known = np.array([evidence.scores.get(w, 0.0) for w in words])
    known = np.clip(known, 0, 1)
    if known.sum() > 1:
        known = known / known.sum()
    doubt = 1 - known.sum()
    return known + max(doubt, FLOOR) / len(words)


def pool(items: list[Evidence], weights: dict[str, float], floor: float = 0.15) -> Pooled:
    """Combine evidence. Items with confidence under ``floor`` do not vote."""
    voting = [e for e in items if e.scores and e.confidence >= floor]
    if not voting:
        return Pooled([])
    words = sorted({w for e in voting for w in e.scores})
    if len(words) == 1:
        words.append("\0other")  # one candidate must still compete with "something else"
    total = np.zeros(len(words))
    parts = {}
    for evidence in voting:
        logs = np.log(np.maximum(_distribution(evidence, words), FLOOR))
        if evidence.vocabulary is not None:
            outside = np.array([w not in evidence.vocabulary for w in words])
            if outside.any() and not outside.all():
                logs[outside] = np.maximum(logs[outside], logs[~outside].mean())
        parts[evidence.modality] = weights.get(evidence.modality, 1.0) * logs
        total += parts[evidence.modality]
    probs = np.exp(total - total.max())
    probs /= probs.sum()
    order = np.argsort(-probs)
    best = order[0]
    # A modality's share is how far it lifts the winner above its own average.
    lift = {m: max(0.0, float(v[best] - v.mean())) for m, v in parts.items()}
    scale = sum(lift.values()) or 1.0
    tops = {max(e.scores, key=e.scores.get) for e in voting if e.reliable and e.confidence >= 0.4}
    return Pooled(
        [(words[i], float(probs[i])) for i in order if words[i] != "\0other"],
        {m: round(v / scale, 4) for m, v in lift.items()},
        conflict=len(tops) > 1,
    )
