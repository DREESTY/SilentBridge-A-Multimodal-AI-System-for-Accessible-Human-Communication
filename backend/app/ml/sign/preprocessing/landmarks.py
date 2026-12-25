"""Server-side landmark extraction for uploaded video and raw frames.

The webcam path normally extracts landmarks in the browser. This module covers
uploads and clients that cannot run MediaPipe, using the same Holistic topology.
"""

from __future__ import annotations

from collections.abc import Iterable

import numpy as np


class HolisticExtractor:
    """Context manager around MediaPipe Holistic. Not thread-safe; make one per job."""

    def __init__(self, complexity: int = 1) -> None:
        import mediapipe as mp

        self._holistic = mp.solutions.holistic.Holistic(
            static_image_mode=False, model_complexity=complexity
        )

    def __enter__(self) -> HolisticExtractor:
        return self

    def __exit__(self, *_: object) -> None:
        self._holistic.close()

    def frame(self, rgb: np.ndarray) -> np.ndarray:
        result = self._holistic.process(rgb)
        out = np.zeros((75, 3), dtype=np.float32)
        for start, found in (
            (0, result.pose_landmarks),
            (33, result.left_hand_landmarks),
            (54, result.right_hand_landmarks),
        ):
            if found is not None:
                points = [(p.x, p.y, p.z) for p in found.landmark]
                out[start : start + len(points)] = points
        return out


def extract_sequence(frames: Iterable[np.ndarray], complexity: int = 1) -> tuple[np.ndarray, float]:
    """All landmarks of a clip plus the frame aspect ratio (width / height)."""
    rows, aspect = [], 1.0
    with HolisticExtractor(complexity) as extractor:
        for rgb in frames:
            aspect = rgb.shape[1] / rgb.shape[0]
            rows.append(extractor.frame(rgb))
    if not rows:
        raise ValueError("the clip has no frames")
    return np.stack(rows), aspect
