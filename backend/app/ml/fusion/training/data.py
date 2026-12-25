"""Class-matched pairs for the fusion experiment.

No public dataset records Indian Sign Language together with lip video. INCLUDE
and GRID do share four words, so a sample here is a real sign clip and a real
lip segment of the *same word* from different people. Given the word, the two
are independent, which is also what the fusion rules assume. Results therefore
describe combining two imperfect recognisers, not natural sign-with-mouthing.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
import torch

from app.ml.lipreading.datasets.grid import GridData
from app.ml.lipreading.inference.ctc import word_log_likelihoods
from app.ml.lipreading.inference.reader import LipReader
from app.ml.sign.datasets.include import SignData
from app.ml.sign.inference.recognizer import SignRecognizer
from app.ml.sign.preprocessing.features import LEFT_HAND, RIGHT_HAND, UnusableLandmarks

WORDS = ["blue", "green", "red", "white"]
STILL = 25  # still frames on each side of a spoken word


@dataclass
class Bank:
    """Encoder outputs of one modality."""

    embeddings: np.ndarray
    scores: np.ndarray  # log-probabilities over WORDS
    labels: np.ndarray
    groups: np.ndarray  # source clip, for clustered confidence intervals


def degrade_sign(points: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Tracking loss, jitter and cut-off starts: what bad webcams do to landmarks."""
    out = points.copy()
    seen = np.abs(out).sum(-1) > 0
    out[seen] += rng.normal(0, 0.02, (int(seen.sum()), out.shape[-1])).astype(np.float32)
    frames = len(out)
    for hand in (LEFT_HAND, RIGHT_HAND):
        out[rng.random(frames) < 0.45, hand] = 0
    start = int(frames * rng.uniform(0, 0.45))
    return out[start : start + max(12, int(frames * 0.5))]


def degrade_lip(crops: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Low resolution, low light, sensor noise."""
    factor = rng.uniform(0.15, 0.35)
    height, width = crops.shape[1:]
    small = (max(4, int(width * factor)), max(3, int(height * factor)))
    out = np.stack([cv2.resize(cv2.resize(c, small), (width, height)) for c in crops])
    out = out.astype(np.float32) * rng.uniform(0.25, 0.6) + rng.normal(0, 12, out.shape)
    return np.clip(out, 0, 255).astype(np.uint8)


def sign_evidence(model: SignRecognizer, points: np.ndarray, aspect: float):
    result = model.predict(points, aspect)
    index = [[n["id"] for n in model.names].index(w) for w in WORDS]
    logits = torch.from_numpy(result.logits[index] / model.temperature)
    return result.embedding, logits.log_softmax(0).numpy()


def lip_evidence(reader: LipReader, crops: np.ndarray):
    """Embedding and word scores for a short clip of one spoken word.

    The lip model learned from sentences with silence around them, so the word is
    placed between still frames, and only the part around the word is scored.
    """
    still = np.concatenate([np.repeat(crops[:1], STILL, 0), crops, np.repeat(crops[-1:], STILL, 0)])
    log_probs, states = reader.encode(still)
    inner = slice(STILL - 2, len(still) - STILL + 2)
    log_probs, states = log_probs[inner], states[inner]
    scores = torch.from_numpy(word_log_likelihoods(log_probs, WORDS))
    return states.mean(0), scores.log_softmax(0).numpy()


def build_sign_bank(
    model: SignRecognizer,
    data: SignData,
    indices: np.ndarray,
    copies: int,
    degraded: bool,
    seed: int,
) -> Bank:
    rng = np.random.default_rng(seed)
    ids = [n["id"] for n in data.names]
    rows = []
    for word_index, word in enumerate(WORDS):
        for i in indices[data.labels[indices] == ids.index(word)]:
            for copy in range(copies):
                points = data.clip(i).copy()
                if degraded:
                    points = degrade_sign(points, rng)
                elif copy:
                    cut = rng.integers(0, max(1, len(points) // 6), 2)
                    points = points[cut[0] : len(points) - cut[1]]
                try:
                    rows.append(
                        (*sign_evidence(model, points, float(data.aspects[i])), word_index, i)
                    )
                except UnusableLandmarks:
                    continue
    return Bank(*(np.array(c) for c in zip(*rows, strict=True)))


def build_lip_bank(
    reader: LipReader, data: GridData, indices: np.ndarray, limit: int, degraded: bool, seed: int
) -> Bank:
    """Each word is cut out with a small margin and encoded on its own."""
    rng = np.random.default_rng(seed)
    rows = []
    for i in rng.permutation(indices)[:limit]:
        found = next((w for w in data.meta[i]["words"] if w[2] in WORDS), None)
        if found is None:
            continue
        start, stop, word = found
        crops = data.clip(i)[max(0, start - 3) : stop + 3]
        if len(crops) < 8:
            continue
        if degraded:
            crops = degrade_lip(crops, rng)
        rows.append((*lip_evidence(reader, crops), WORDS.index(word), i))
    return Bank(*(np.array(c) for c in zip(*rows, strict=True)))


def pair(sign: Bank, lip: Bank, count: int, rng: np.random.Generator, conflict: bool = False):
    """Indices of ``count`` balanced pairs; mismatched words when ``conflict``."""
    labels = np.arange(count) % len(WORDS)
    other = (labels + rng.integers(1, len(WORDS), count)) % len(WORDS) if conflict else labels
    first = np.array([rng.choice(np.flatnonzero(sign.labels == k)) for k in labels])
    second = np.array([rng.choice(np.flatnonzero(lip.labels == k)) for k in other])
    return first, second, labels
