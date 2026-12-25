"""Turn packed INCLUDE clips into batches."""

from __future__ import annotations

import logging
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch

from app.ml.sign.datasets.augment import augment
from app.ml.sign.datasets.include import SignData
from app.ml.sign.preprocessing.features import (
    UnusableLandmarks,
    active_span,
    hide_below,
    normalise,
    resample_pose,
    to_features,
)

log = logging.getLogger("train")
WEBCAM_LINE = 1.3  # a typical laptop framing, in shoulder widths below the shoulders


class PreparedSplit:
    """Normalised, hand-active clips of one split, ready to sample."""

    def __init__(self, data: SignData, indices: np.ndarray, length: int) -> None:
        self.length = length
        self.clips, labels, kept = [], [], []
        for i in indices:
            try:
                xy, present = normalise(data.clip(i), float(data.aspects[i]))
                span = active_span(present)
            except UnusableLandmarks:
                continue
            self.clips.append((xy[span], present[span]))
            labels.append(data.labels[i])
            kept.append(i)
        self.labels, self.kept = np.array(labels, dtype=np.int64), np.array(kept)
        self.dropped = len(indices) - len(kept)
        if self.dropped:
            log.info("%d clips without usable hands", self.dropped)

    def __len__(self) -> int:
        return len(self.clips)

    def features(self, webcam: bool = False) -> np.ndarray:
        """Model input for every clip, as filmed or cropped to a webcam's view."""
        rows = []
        for xy, present in self.clips:
            if webcam:
                cropped, seen = hide_below(xy, present, WEBCAM_LINE)
                if seen.any():
                    span = active_span(seen)
                    xy, present = cropped[span], seen[span]
            rows.append(to_features(*resample_pose(xy, present, self.length)))
        return np.stack(rows)

    def both_views(self) -> tuple[np.ndarray, np.ndarray]:
        """Every clip twice, as filmed and as a webcam would frame it."""
        x = np.concatenate([self.features(), self.features(webcam=True)])
        return x, np.concatenate([self.labels, self.labels])

    def augmented_batches(self, batch_size: int, seed: int, cfg: dict):
        """One shuffled epoch. The seed fully determines order and augmentation."""
        rng = np.random.default_rng(seed)
        order = rng.permutation(len(self.clips))
        seeds = rng.integers(0, 2**63, len(order))

        def make(job: tuple[int, int]) -> np.ndarray:
            index, clip_seed = job
            clip_rng = np.random.default_rng(clip_seed)
            return augment(*self.clips[index], self.length, clip_rng, cfg)

        with ThreadPoolExecutor(2) as pool:
            for at in range(0, len(order), batch_size):
                index = order[at : at + batch_size]
                rows = list(pool.map(make, zip(index, seeds[at : at + batch_size], strict=True)))
                yield torch.from_numpy(np.stack(rows)), torch.from_numpy(self.labels[index])
