"""Evaluation metrics shared by every task."""

from __future__ import annotations

import time
from collections.abc import Callable, Sequence

import numpy as np
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support


def classification_metrics(
    y_true: np.ndarray, probs: np.ndarray, num_classes: int
) -> dict[str, float]:
    y_pred = probs.argmax(1)
    labels = np.unique(y_true)
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, average="macro", zero_division=0
    )
    top5 = np.argsort(-probs, axis=1)[:, : min(5, num_classes)]
    return {
        "accuracy": float((y_true == y_pred).mean()),
        "top5_accuracy": float((top5 == y_true[:, None]).any(1).mean()),
        "macro_precision": float(precision),
        "macro_recall": float(recall),
        "macro_f1": float(f1),
        "ece": expected_calibration_error(y_true, probs),
        "samples": int(len(y_true)),
    }


def expected_calibration_error(y_true: np.ndarray, probs: np.ndarray, bins: int = 15) -> float:
    confidence, correct = probs.max(1), probs.argmax(1) == y_true
    index = np.minimum((confidence * bins).astype(int), bins - 1)
    error = 0.0
    for b in range(bins):
        mask = index == b
        if mask.any():
            error += mask.mean() * abs(correct[mask].mean() - confidence[mask].mean())
    return float(error)


def bootstrap_ci(
    values: np.ndarray, rounds: int = 2000, seed: int = 0, groups: np.ndarray | None = None
) -> tuple[float, float]:
    """95% percentile interval of the mean, resampling whole groups when given."""
    rng = np.random.default_rng(seed)
    values = np.asarray(values, dtype=float)
    if groups is None:
        draws = rng.integers(0, len(values), (rounds, len(values)))
        means = values[draws].mean(1)
    else:
        _, inverse = np.unique(groups, return_inverse=True)
        sums, counts = np.bincount(inverse, values), np.bincount(inverse)
        draws = rng.integers(0, len(sums), (rounds, len(sums)))
        means = sums[draws].sum(1) / counts[draws].sum(1)
    low, high = np.percentile(means, [2.5, 97.5])
    return float(low), float(high)


def confusion(y_true: np.ndarray, y_pred: np.ndarray, num_classes: int) -> list[list[int]]:
    return confusion_matrix(y_true, y_pred, labels=range(num_classes)).tolist()


def edit_distance(ref: Sequence, hyp: Sequence) -> int:
    row = list(range(len(hyp) + 1))
    for i, r in enumerate(ref, 1):
        previous, row[0] = row[0], i
        for j, h in enumerate(hyp, 1):
            previous, row[j] = row[j], min(row[j] + 1, row[j - 1] + 1, previous + (r != h))
    return row[-1]


def error_rate(refs: Sequence[Sequence], hyps: Sequence[Sequence]) -> float:
    """Corpus-level edit distance over reference length."""
    if len(refs) != len(hyps):
        raise ValueError("refs and hyps differ in length")
    total = sum(len(r) for r in refs)
    if total == 0:
        raise ValueError("the references are empty")
    return sum(edit_distance(r, h) for r, h in zip(refs, hyps, strict=True)) / total


def word_error_rate(refs: Sequence[str], hyps: Sequence[str]) -> float:
    return error_rate([r.split() for r in refs], [h.split() for h in hyps])


def char_error_rate(refs: Sequence[str], hyps: Sequence[str]) -> float:
    return error_rate(refs, hyps)


def measure_latency(run: Callable[[], object], rounds: int = 30, warmup: int = 5) -> dict:
    for _ in range(warmup):
        run()
    samples = []
    for _ in range(rounds):
        start = time.perf_counter()
        run()
        samples.append((time.perf_counter() - start) * 1000)
    return {
        "latency_ms_p50": float(np.percentile(samples, 50)),
        "latency_ms_p95": float(np.percentile(samples, 95)),
    }
