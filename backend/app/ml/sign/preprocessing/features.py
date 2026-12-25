"""Landmarks to model features.

A frame is 75 MediaPipe Holistic points (33 pose, 21 left hand, 21 right hand)
in image-relative coordinates. We keep x and y only; MediaPipe depth is a weak
estimate that differs between its Python and browser builds.

Features per frame (196):
  * 13 upper-body points, relative to the shoulders
  * both hands in the same body frame (where the hands are)
  * both hands relative to their own wrist and size (what shape they make)
  * one presence flag per hand
"""

from __future__ import annotations

import numpy as np

NUM_POINTS = 75
LEFT_HAND = slice(33, 54)
RIGHT_HAND = slice(54, 75)
BODY = np.array([0, 2, 5, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16])
MIRROR_BODY = np.array(
    [0, 5, 2, 8, 7, 10, 9, 12, 11, 14, 13, 16, 15]
)  # BODY with left and right swapped
LEFT_SHOULDER, RIGHT_SHOULDER = 11, 12
FEATURES = len(BODY) * 2 + 21 * 2 * 2 * 2 + 2
MAX_GAP = 5
REFERENCE_FPS = 25.0
# Hands lower than this many shoulder widths below the shoulders are at rest.
# INCLUDE shows signers head to knee, so idle hands stay visible there; at a
# webcam they are out of frame. Treating both as "absent" makes them agree.
REST_LINE = 2.2


class UnusableLandmarks(ValueError):
    """The sequence has no visible person or hands."""


def _fill_gaps(points: np.ndarray, present: np.ndarray, max_gap: int) -> np.ndarray:
    """Interpolate short tracking dropouts in place; returns the updated mask."""
    index = np.flatnonzero(present)
    filled = present.copy()
    for a, b in zip(index[:-1], index[1:], strict=True):
        if 1 < b - a <= max_gap + 1:
            t = (np.arange(a + 1, b) - a)[:, None, None] / (b - a)
            points[a + 1 : b] = points[a] * (1 - t) + points[b] * t
            filled[a + 1 : b] = True
    return filled


def normalise(points: np.ndarray, aspect: float) -> tuple[np.ndarray, np.ndarray]:
    """Map ``(T, 75, >=2)`` landmarks into a shoulder-centred, shoulder-width frame.

    Returns coordinates ``(T, 75, 2)`` and hand presence ``(T, 2)``. Absent points
    are zero in the input, which is how both extractors mark them.
    """
    xy = np.asarray(points, dtype=np.float32)[:, :, :2].copy()
    if xy.ndim != 3 or xy.shape[1] != NUM_POINTS:
        raise ValueError(f"expected (T, {NUM_POINTS}, >=2) landmarks, got {points.shape}")
    if not np.isfinite(xy).all():
        raise ValueError("landmarks contain non-finite values")
    body_seen = np.abs(xy[:, LEFT_SHOULDER]).sum(1) > 0
    if not body_seen.any():
        raise UnusableLandmarks("No person is visible.")
    xy[..., 0] *= aspect

    present = np.stack(
        [np.abs(xy[:, hand]).sum((1, 2)) > 0 for hand in (LEFT_HAND, RIGHT_HAND)], axis=1
    )
    seen_index = np.flatnonzero(body_seen)
    nearest = seen_index[np.abs(np.arange(len(xy))[:, None] - seen_index[None]).argmin(1)]
    xy[:, :33] = xy[nearest, :33]
    for column, hand in enumerate((LEFT_HAND, RIGHT_HAND)):
        block = xy[:, hand]
        present[:, column] = _fill_gaps(block, present[:, column], MAX_GAP)
        xy[:, hand] = block

    left, right = xy[:, LEFT_SHOULDER], xy[:, RIGHT_SHOULDER]
    # A clip-level scale keeps signs with torso rotation from pulsing in size.
    width = float(np.median(np.linalg.norm(left - right, axis=1)))
    if width < 1e-3:
        raise UnusableLandmarks("The shoulders are not visible.")
    centre = np.median((left + right) / 2, axis=0)
    xy = (xy - centre) / width
    return hide_below(np.clip(xy, -6, 6), present, REST_LINE)


def hide_below(xy: np.ndarray, present: np.ndarray, line: float) -> tuple[np.ndarray, np.ndarray]:
    """What a camera whose picture ends ``line`` below the shoulders would show."""
    xy, present = xy.copy(), present.copy()
    xy[:, :33, 1] = np.minimum(xy[:, :33, 1], line)
    for column, hand in enumerate((LEFT_HAND, RIGHT_HAND)):
        present[:, column] &= xy[:, hand, 1].mean(1) <= line
        xy[~present[:, column], hand] = 0
    return xy, present


def hands_raised(frame: np.ndarray, aspect: float) -> bool:
    """Whether one raw frame shows a hand above the rest line."""
    left, right = frame[LEFT_SHOULDER, :2], frame[RIGHT_SHOULDER, :2]
    if not (np.any(left) and np.any(right)):
        return False
    width = float(np.hypot((left[0] - right[0]) * aspect, left[1] - right[1]))
    lowest = (left[1] + right[1]) / 2 + REST_LINE * width
    return any(
        bool(np.any(frame[hand])) and float(frame[hand, 1].mean()) <= lowest
        for hand in (LEFT_HAND, RIGHT_HAND)
    )


def resample(sequence: np.ndarray, length: int) -> np.ndarray:
    """Linear interpolation along time to a fixed number of frames."""
    if len(sequence) == length:
        return sequence.astype(np.float32)
    position = np.linspace(0, len(sequence) - 1, length)
    low = np.floor(position).astype(int)
    high = np.minimum(low + 1, len(sequence) - 1)
    weight = (position - low).reshape(-1, *[1] * (sequence.ndim - 1))
    return (sequence[low] * (1 - weight) + sequence[high] * weight).astype(np.float32)


def resample_pose(
    xy: np.ndarray, present: np.ndarray, length: int
) -> tuple[np.ndarray, np.ndarray]:
    """Resample without blending a visible hand with an absent one."""
    position = np.linspace(0, len(xy) - 1, length)
    nearest = np.rint(position).astype(int)
    out, mask = resample(xy, length), present[nearest]
    low, high = np.floor(position).astype(int), np.ceil(position).astype(int)
    for column, hand in enumerate((LEFT_HAND, RIGHT_HAND)):
        mixed = present[low, column] != present[high, column]
        out[mixed, hand] = xy[nearest[mixed], hand]
        out[~mask[:, column], hand] = 0
    return out, mask


def at_reference_rate(times: np.ndarray, points: np.ndarray) -> np.ndarray:
    """Raw landmarks at 25 frames a second, from frames taken at uneven times.

    Clean-up steps count frames, so a slow camera would otherwise stretch them.
    Hands are interpolated only between two frames that both show them.
    """
    count = max(2, round((times[-1] - times[0]) * REFERENCE_FPS) + 1)
    wanted = np.linspace(times[0], times[-1], count)
    high = np.clip(np.searchsorted(times, wanted), 1, len(times) - 1)
    low = high - 1
    weight = (wanted - times[low]) / np.maximum(times[high] - times[low], 1e-9)
    nearest = np.where(weight < 0.5, low, high)
    blend = weight[:, None, None].astype(np.float32)
    out = points[low] * (1 - blend) + points[high] * blend
    for part in (slice(0, 33), LEFT_HAND, RIGHT_HAND):
        seen = np.any(points[:, part], axis=(1, 2))
        single = ~(seen[low] & seen[high])
        out[single, part] = points[nearest[single], part]
    return out


def active_span(present: np.ndarray, pad: int = 2) -> slice:
    """The part of a clip where at least one hand is tracked."""
    index = np.flatnonzero(present.any(1))
    if len(index) == 0:
        raise UnusableLandmarks("No hands are visible.")
    return slice(max(0, index[0] - pad), min(len(present), index[-1] + pad + 1))


def mirror(xy: np.ndarray, present: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Left-handed version of a normalised clip."""
    out = xy.copy()
    out[:, BODY] = xy[:, MIRROR_BODY]
    out[:, LEFT_HAND], out[:, RIGHT_HAND] = xy[:, RIGHT_HAND], xy[:, LEFT_HAND]
    out[..., 0] *= -1
    return out, present[:, ::-1].copy()


def to_features(xy: np.ndarray, present: np.ndarray) -> np.ndarray:
    """``(T, 75, 2)`` normalised points to ``(T, FEATURES)``."""
    frames = len(xy)
    parts = [xy[:, BODY].reshape(frames, -1)]
    shapes = []
    for column, hand in enumerate((LEFT_HAND, RIGHT_HAND)):
        block = xy[:, hand]
        parts.append(block.reshape(frames, -1))
        local = block - block[:, :1]
        size = np.linalg.norm(local[:, [5, 9, 17]], axis=2).mean(1)
        local = local / np.maximum(size, 0.05)[:, None, None]
        local[~present[:, column]] = 0
        shapes.append(np.clip(local, -5, 5).reshape(frames, -1))
    return np.concatenate([*parts, *shapes, present.astype(np.float32)], axis=1).astype(np.float32)


def clip_to_features(points: np.ndarray, aspect: float, length: int) -> np.ndarray:
    """The full inference path for one trimmed clip."""
    xy, present = normalise(points, aspect)
    span = active_span(present)
    return to_features(*resample_pose(xy[span], present[span], length))
