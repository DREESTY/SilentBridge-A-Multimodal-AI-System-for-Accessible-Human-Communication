"""Post-hoc calibration, always fitted on validation data."""

from __future__ import annotations

import numpy as np


def softmax(logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    z = logits / temperature
    z = z - z.max(-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(-1, keepdims=True)


def fit_temperature(logits: np.ndarray, labels: np.ndarray) -> float:
    """Temperature with the lowest validation negative log-likelihood."""
    grid = np.geomspace(0.25, 5.0, 120)
    rows = np.arange(len(labels))
    losses = [-np.log(softmax(logits, t)[rows, labels] + 1e-12).mean() for t in grid]
    return float(grid[int(np.argmin(losses))])


def pick_threshold(
    probs: np.ndarray, labels: np.ndarray, target_precision: float = 0.95
) -> tuple[float, float, float]:
    """Lowest confidence whose accepted predictions reach the target precision.

    Returns ``(threshold, precision, coverage)`` on the given data.
    """
    confidence, correct = probs.max(1), probs.argmax(1) == labels
    order = np.argsort(-confidence)
    precision = np.cumsum(correct[order]) / np.arange(1, len(order) + 1)
    reached = np.flatnonzero(precision >= target_precision)
    last = int(reached[-1]) if len(reached) else 0
    return float(confidence[order][last]), float(precision[last]), (last + 1) / len(order)
