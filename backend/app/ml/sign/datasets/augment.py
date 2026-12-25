"""Augmentation in the normalised body frame, applied to training clips only."""

from __future__ import annotations

import numpy as np

from app.ml.sign.preprocessing.features import (
    LEFT_HAND,
    REST_LINE,
    RIGHT_HAND,
    active_span,
    hide_below,
    mirror,
    resample_pose,
    to_features,
)


def augment(
    xy: np.ndarray, present: np.ndarray, length: int, rng: np.random.Generator, cfg: dict
) -> np.ndarray:
    # Webcams show less of the body than the dataset's camera did.
    if rng.random() < cfg.get("webcam_crop", 0.5):
        cropped, seen = hide_below(xy, present, float(rng.uniform(0.9, REST_LINE)))
        if seen.any(1).sum() >= 8:
            span = active_span(seen)
            xy, present = cropped[span], seen[span]
    frames = len(xy)
    # Random trims teach the model to accept imperfect live segmentation.
    trim = cfg.get("trim", 0.15)
    start = int(rng.uniform(0, trim) * frames)
    stop = frames - int(rng.uniform(0, trim) * frames)
    xy, present = xy[start:stop], present[start:stop]
    if rng.random() < cfg.get("frame_drop", 0.3) and len(xy) > 16:
        keep = np.sort(rng.choice(len(xy), int(len(xy) * rng.uniform(0.4, 0.9)), replace=False))
        xy, present = xy[keep], present[keep]
    xy, present = resample_pose(xy, present, length)

    if rng.random() < cfg.get("mirror", 0.25):
        xy, present = mirror(xy, present)
    angle = rng.normal(0, cfg.get("rotate", 0.07))
    scale = 1 + rng.normal(0, cfg.get("scale", 0.08), 2)
    cos, sin = np.cos(angle), np.sin(angle)
    transform = np.array([[cos, -sin], [sin, cos]]) * scale
    xy = (xy @ transform.T + rng.normal(0, cfg.get("shift", 0.05), 2)).astype(np.float32)
    xy += rng.normal(0, cfg.get("noise", 0.008), xy.shape).astype(np.float32)

    present = present.copy()
    if rng.random() < cfg.get("hand_dropout", 0.25):
        size = int(rng.integers(1, max(2, length // 6)))
        at = int(rng.integers(0, length - size))
        present[at : at + size, rng.integers(0, 2)] = False
    for column, hand in enumerate((LEFT_HAND, RIGHT_HAND)):
        xy[~present[:, column], hand] = 0
    return to_features(xy, present)
