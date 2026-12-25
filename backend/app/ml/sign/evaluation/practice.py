"""Compare a learner's sign with a reference using dynamic time warping.

Four things are measured separately so feedback can say what to change:
where the hands are, their shape, their orientation, and the path they take.
Each distance is turned into a score using the spread seen between *real
signers performing the same sign*, so 100 means "as close as signers are to
each other", not "identical to the reference".
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from app.ml.sign.preprocessing.features import (
    LEFT_HAND,
    RIGHT_HAND,
    UnusableLandmarks,
    active_span,
    mirror,
    normalise,
    resample_pose,
)

STEPS = 32
COMPONENTS = ("position", "handshape", "orientation", "movement")
WEIGHTS = {"position": 0.3, "handshape": 0.3, "orientation": 0.2, "movement": 0.2}


def prepare(points: np.ndarray, aspect: float) -> tuple[np.ndarray, np.ndarray]:
    """Normalise, trim to the active part and resample to ``STEPS`` frames."""
    xy, present = normalise(points, aspect)
    span = active_span(present)
    return resample_pose(xy[span], present[span], STEPS)


def dtw_path(cost: np.ndarray, band: int = 8) -> list[tuple[int, int]]:
    """Cheapest monotonic alignment inside a Sakoe-Chiba band."""
    n, m = cost.shape
    total = np.full((n + 1, m + 1), np.inf)
    total[0, 0] = 0
    for i in range(1, n + 1):
        centre = i * m / n
        for j in range(max(1, int(centre - band)), min(m, int(centre + band)) + 1):
            total[i, j] = cost[i - 1, j - 1] + min(
                total[i - 1, j - 1], total[i - 1, j], total[i, j - 1]
            )
    path, i, j = [], n, m
    while i > 0 and j > 0:
        path.append((i - 1, j - 1))
        i, j = min(
            ((i - 1, j - 1), (i - 1, j), (i, j - 1)), key=lambda step: total[step[0], step[1]]
        )
    return path[::-1]


def _shape(hand: np.ndarray) -> np.ndarray:
    """Hand points with position, size and in-plane rotation removed."""
    local = hand - hand[:, :1]
    size = np.maximum(np.linalg.norm(local[:, [5, 9, 17]], axis=2).mean(1), 0.05)
    local = local / size[:, None, None]
    angle = -_direction(hand) + np.pi / 2
    cos, sin = np.cos(angle), np.sin(angle)
    turn = np.stack([np.stack([cos, -sin], 1), np.stack([sin, cos], 1)], 1)
    return np.einsum("tij,tkj->tki", turn, local)


def _direction(hand: np.ndarray) -> np.ndarray:
    """In-plane angle from the wrist to the middle knuckle."""
    axis = hand[:, 9] - hand[:, 0]
    return np.arctan2(axis[:, 1], axis[:, 0])


def distances(user, reference) -> tuple[dict[str, float], dict]:
    """Component distances, plus details used to word the feedback."""
    (a, a_seen), (b, b_seen) = user, reference
    hands = (LEFT_HAND, RIGHT_HAND)
    cost = np.zeros((len(a), len(b)))
    for column, hand in enumerate(hands):
        both = a_seen[:, None, column] & b_seen[None, :, column]
        one = a_seen[:, None, column] ^ b_seen[None, :, column]
        gap = np.linalg.norm(a[:, None, hand].mean(2) - b[None, :, hand].mean(2), axis=-1)
        cost += np.where(both, gap, 0) + np.where(one, 1.0, 0)
    path = np.array(dtw_path(cost))
    i, j = path[:, 0], path[:, 1]

    collected: dict[str, list[np.ndarray]] = {name: [] for name in COMPONENTS}
    offset = {}
    for column, hand in enumerate(hands):
        both = a_seen[i, column] & b_seen[j, column]
        if both.sum() < 4:
            continue
        ua, ub = a[i[both]][:, hand], b[j[both]][:, hand]
        centre_a, centre_b = ua.mean(1), ub.mean(1)
        collected["position"].append(np.linalg.norm(centre_a - centre_b, axis=1))
        offset[column] = (centre_a - centre_b).mean(0)
        collected["handshape"].append(np.linalg.norm(_shape(ua) - _shape(ub), axis=2).mean(1))
        turn = _direction(ua) - _direction(ub)
        collected["orientation"].append(np.abs(np.arctan2(np.sin(turn), np.cos(turn))))
        # Movement ignores where the sign is made and compares only the path.
        track_a, track_b = centre_a - centre_a.mean(0), centre_b - centre_b.mean(0)
        collected["movement"].append(np.linalg.norm(track_a - track_b, axis=1))
    if not collected["position"]:
        return {}, {"missing": True}
    values = {k: float(np.concatenate(v).mean()) for k, v in collected.items()}
    usage = np.abs(a_seen.mean(0) - b_seen.mean(0))
    return values, {"offset": offset, "hand_usage_gap": usage, "missing": False}


@dataclass
class PracticeResult:
    score: float
    components: dict[str, float]
    feedback: list[str]
    mirrored: bool
    path_length: int = 0
    details: dict = field(default_factory=dict)


def to_score(distance: float, typical: float, loose: float) -> float:
    """100 at or below the typical signer-to-signer distance, 50 at the loose end."""
    if distance <= typical:
        return 100.0
    return float(100 * 0.5 ** ((distance - typical) / max(loose - typical, 1e-3)))


def evaluate(
    user: tuple[np.ndarray, np.ndarray],
    reference: tuple[np.ndarray, np.ndarray],
    tolerance: dict[str, tuple[float, float]],
    duration: float,
    reference_duration: float,
) -> PracticeResult:
    """Score one attempt. Left-handed signing is accepted by also trying a mirror."""
    best: tuple[float, bool, dict, dict, dict] | None = None
    for flipped in (False, True):
        attempt = mirror(*user) if flipped else user
        values, details = distances(attempt, reference)
        if not values:
            continue
        scores = {k: to_score(values[k], *tolerance[k]) for k in COMPONENTS}
        total = sum(WEIGHTS[k] * scores[k] for k in COMPONENTS)
        total -= 30 * float(details["hand_usage_gap"].max() > 0.5)
        # A mirrored match must be clearly better before it is preferred.
        if best is None or total > best[0] + 5:
            best = (total, flipped, scores, details, values)
    if best is None:
        raise UnusableLandmarks("The hands this sign needs were not visible.")
    total, flipped, scores, details, values = best
    return PracticeResult(
        score=round(max(0.0, total), 1),
        components={k: round(v, 1) for k, v in scores.items()},
        feedback=_feedback(scores, details, duration, reference_duration, reference[1]),
        mirrored=flipped,
        details={k: round(v, 4) for k, v in values.items()},
    )


def _feedback(scores, details, duration, reference_duration, reference_seen) -> list[str]:
    notes = []
    if details["hand_usage_gap"].max() > 0.5:
        count = int((reference_seen.mean(0) > 0.4).sum())
        notes.append(
            "This sign uses both hands. Keep both in frame."
            if count == 2
            else "This sign uses one hand. Keep the other one down."
        )
    if scores["position"] < 60:
        offset = max(details["offset"].values(), key=lambda v: float(np.abs(v).max()))
        vertical = abs(offset[1]) >= abs(offset[0])
        if vertical:
            where = "lower" if offset[1] < 0 else "higher"
        else:
            where = "closer to the reference position, sideways"
        notes.append(f"Hand position differs from the reference. Try signing {where}.")
    if scores["handshape"] < 60:
        notes.append("Handshape differs. Check which fingers are extended or bent.")
    if scores["orientation"] < 60:
        notes.append("Hand orientation differs. Check which way your palm and fingers point.")
    if scores["movement"] < 60:
        notes.append("The movement path differs. Watch how the hands travel in the reference.")
    ratio = duration / max(reference_duration, 0.1)
    if ratio > 1.8:
        notes.append("Your sign was much slower than the reference.")
    elif ratio < 0.55:
        notes.append("Your sign was much faster than the reference.")
    return notes or ["Close match with the reference in position, shape and movement."]
