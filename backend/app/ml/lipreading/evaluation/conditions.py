"""Imitations of poor video, applied to mouth crops of test clips.

They stand in for real bad recordings: the numbers show how quickly a model
degrades, not what a particular phone camera would give.
"""

from __future__ import annotations

from collections.abc import Callable

import cv2
import numpy as np


def _each(frames: np.ndarray, change: Callable[[np.ndarray], np.ndarray]) -> np.ndarray:
    return np.stack([change(frame) for frame in frames])


def dark(frames: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """A quarter of the light, with the sensor noise that comes with it."""
    noisy = frames.astype(np.float32) * 0.25 + rng.normal(0, 5, frames.shape)
    return np.clip(noisy, 0, 255).astype(np.uint8)


def far_away(frames: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """A mouth only 18 pixels wide, scaled up again."""
    height, width = frames.shape[1:]
    small = (width // 4, height // 4)
    return _each(
        frames,
        lambda f: cv2.resize(cv2.resize(f, small, interpolation=cv2.INTER_AREA), (width, height)),
    )


def blurred(frames: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    return _each(frames, lambda f: cv2.GaussianBlur(f, (0, 0), 2.2))


def low_frame_rate(frames: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """12.5 frames per second instead of 25."""
    return frames[np.arange(len(frames)) // 2 * 2]


def unsteady(frames: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """The mouth jumps by up to 4 pixels between frames."""
    height, width = frames.shape[1:]

    def shift(frame: np.ndarray) -> np.ndarray:
        dx, dy = rng.integers(-4, 5, 2)
        matrix = np.float32([[1, 0, dx], [0, 1, dy]])
        return cv2.warpAffine(frame, matrix, (width, height), borderMode=cv2.BORDER_REPLICATE)

    return _each(frames, shift)


CONDITIONS: dict[str, Callable[[np.ndarray, np.random.Generator], np.ndarray]] = {
    "clean": lambda frames, rng: frames,
    "dark": dark,
    "far_away": far_away,
    "blurred": blurred,
    "low_frame_rate": low_frame_rate,
    "unsteady": unsteady,
}
