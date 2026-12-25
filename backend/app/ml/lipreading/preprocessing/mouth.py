"""Stabilised mouth crops from RGB frames. Audio is never read."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

import cv2
import numpy as np

HEIGHT, WIDTH = 40, 72  # stored crop; training jitters a smaller window inside it
INPUT_HEIGHT, INPUT_WIDTH = 32, 64
EYES = (33, 263)  # outer corners
LIPS = (61, 291, 0, 17, 13, 14)  # corners, outer top and bottom, inner top and bottom
CROP_SCALE = 1.0  # crop width as a multiple of the outer-eye distance


class NoFace(ValueError):
    """No usable face in the clip."""


@dataclass
class MouthClip:
    frames: np.ndarray  # (T, HEIGHT, WIDTH) uint8 grayscale
    face_ratio: float  # fraction of probed frames with a detected face
    openness: np.ndarray  # (T,) inner-lip gap over mouth width


def _smooth(track: np.ndarray, radius: int = 3) -> np.ndarray:
    kernel = np.hanning(2 * radius + 3)[1:-1]
    kernel /= kernel.sum()
    padded = np.pad(track, ((radius, radius), (0, 0)), mode="edge")
    return np.stack(
        [np.convolve(padded[:, c], kernel, mode="valid") for c in range(track.shape[1])], axis=1
    )


class MouthExtractor:
    """Face mesh on every ``stride``-th frame, interpolated in between."""

    def __init__(self, stride: int = 3, min_face_ratio: float = 0.6) -> None:
        import mediapipe as mp

        self.stride, self.min_face_ratio = stride, min_face_ratio
        self._mesh = mp.solutions.face_mesh.FaceMesh(
            static_image_mode=False, max_num_faces=1, refine_landmarks=False
        )

    def __enter__(self) -> MouthExtractor:
        return self

    def __exit__(self, *_: object) -> None:
        self._mesh.close()

    def extract(self, frames: Iterable[np.ndarray]) -> MouthClip:
        gray, probes, found = [], [], []
        for i, rgb in enumerate(frames):
            gray.append(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY))
            if i % self.stride:
                continue
            probes.append(i)
            result = self._mesh.process(rgb)
            if result.multi_face_landmarks:
                marks = result.multi_face_landmarks[0].landmark
                height, width = rgb.shape[:2]
                points = [(marks[k].x * width, marks[k].y * height) for k in (*EYES, *LIPS)]
                found.append((i, np.array(points, dtype=np.float32)))
        self._mesh.reset()
        ratio = len(found) / max(len(probes), 1)
        if ratio < self.min_face_ratio:
            raise NoFace(
                "A face is not clearly visible for most of the video."
                if found
                else "No face was found in the video."
            )
        at = np.array([i for i, _ in found])
        tracks = np.stack([p for _, p in found]).reshape(len(found), -1)
        every = np.arange(len(gray))
        dense = np.stack([np.interp(every, at, tracks[:, c]) for c in range(tracks.shape[1])], 1)
        points = _smooth(dense).reshape(len(gray), -1, 2)

        crops = [self._crop(image, p) for image, p in zip(gray, points, strict=True)]
        gap = np.linalg.norm(points[:, 6] - points[:, 7], axis=1)
        mouth = np.linalg.norm(points[:, 2] - points[:, 3], axis=1)
        return MouthClip(np.stack(crops), ratio, gap / np.maximum(mouth, 1e-3))

    @staticmethod
    def _crop(image: np.ndarray, points: np.ndarray) -> np.ndarray:
        axis = points[1] - points[0]
        distance = max(float(np.hypot(*axis)), 1.0)
        centre = points[2:6].mean(0)
        scale = WIDTH / (distance * CROP_SCALE)
        angle = float(np.degrees(np.arctan2(axis[1], axis[0])))
        matrix = cv2.getRotationMatrix2D((float(centre[0]), float(centre[1])), angle, scale)
        matrix[:, 2] += np.array([WIDTH / 2, HEIGHT / 2]) - centre
        return cv2.warpAffine(
            image, matrix, (WIDTH, HEIGHT), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
        )


def resample_frames(frames: np.ndarray, fps: float, target: float = 25.0) -> np.ndarray:
    """Nearest-frame resampling to the rate the models were trained at."""
    if abs(fps - target) < 0.5:
        return frames
    count = max(1, round(len(frames) * target / fps))
    index = np.minimum(np.rint(np.arange(count) * fps / target).astype(int), len(frames) - 1)
    return frames[index]


def to_input(frames: np.ndarray, top: int | None = None, left: int | None = None) -> np.ndarray:
    """Cut the model window (centred by default) and standardise the clip.

    Per-clip standardisation removes most exposure and skin-tone offset.
    """
    top = (HEIGHT - INPUT_HEIGHT) // 2 if top is None else top
    left = (WIDTH - INPUT_WIDTH) // 2 if left is None else left
    x = frames[:, top : top + INPUT_HEIGHT, left : left + INPUT_WIDTH].astype(np.float32)
    return (x - x.mean()) / (x.std() + 1e-3)
