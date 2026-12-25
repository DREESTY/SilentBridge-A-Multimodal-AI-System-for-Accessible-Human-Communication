"""Measure live recognition: whole clips through the streaming decoder.

    python -m app.ml.sign.evaluation.streaming --model sign-bilstm --split val --settle 0 2 3

Clips from one split are played one after another, with a second of rest between
them, at a webcam-like frame rate and framing. Each should give one commit of the
right sign. Tune on ``val``; run ``test`` once with the chosen setting.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from app.core.config import get_settings
from app.ml.common.model_registry import ModelRegistry
from app.ml.sign.datasets.include import SignData
from app.ml.sign.inference.recognizer import SignRecognizer, StreamConfig, StreamDecoder
from app.ml.sign.preprocessing.features import (
    LEFT_HAND,
    LEFT_SHOULDER,
    REFERENCE_FPS,
    RIGHT_HAND,
    RIGHT_SHOULDER,
)
from app.ml.sign.training.data import WEBCAM_LINE


def webcam_view(points: np.ndarray, aspect: float) -> np.ndarray:
    """Drop the hands a laptop camera would not see, frame by frame."""
    out = points[:, :, :2].copy()
    left, right = out[:, LEFT_SHOULDER], out[:, RIGHT_SHOULDER]
    width = np.median(np.hypot((left[:, 0] - right[:, 0]) * aspect, left[:, 1] - right[:, 1]))
    line = (left[:, 1] + right[:, 1]) / 2 + WEBCAM_LINE * width
    for hand in (LEFT_HAND, RIGHT_HAND):
        out[out[:, hand, 1].mean(1) > line, hand] = 0
    return out


def play(
    recognizer: SignRecognizer,
    data: SignData,
    index: np.ndarray,
    config: StreamConfig,
    fps: float,
) -> dict:
    decoder = StreamDecoder(recognizer, config)
    clock, right, wrong, silent, clean, waits = 0.0, 0, 0, 0, 0, []
    for i in index:
        clip, aspect = data.clip(i), float(data.aspects[i])
        clip = webcam_view(clip, aspect)
        at = np.arange(0, len(clip), REFERENCE_FPS / fps).astype(int)
        rest = np.repeat(clip[-1:], int(fps), axis=0)
        rest[:, 33:] = 0
        shown = np.concatenate([clip[at], rest])
        raised = np.flatnonzero(np.any(shown[:, 33:], axis=(1, 2)))
        commits = []
        for k, frame in enumerate(shown):
            clock += 1 / fps
            update = decoder.push([clock], frame[None], aspect)
            if update.committed:
                commits.append(update.committed["id"])
                if len(raised):
                    waits.append((k - raised[-1]) / fps)
        truth = recognizer.names[int(data.labels[i])]["id"]
        hits = commits.count(truth)
        right += hits > 0
        wrong += len(commits) - hits
        silent += not commits
        clean += commits == [truth]
    total = len(index)
    return {
        "clips": total,
        "recognised": round(right / total, 4),
        "recognised_and_nothing_else": round(clean / total, 4),
        "no_answer": round(silent / total, 4),
        "wrong_words_per_clip": round(wrong / total, 4),
        "seconds_after_last_hand_median": round(float(np.median(waits)), 2) if waits else None,
        "fps": fps,
    }


def main() -> None:
    settings = get_settings()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="auto")
    parser.add_argument("--split", choices=["val", "test"], default="val")
    parser.add_argument("--clips", type=int, default=150)
    parser.add_argument("--fps", type=float, nargs="+", default=[12.0])
    parser.add_argument("--settle", type=float, nargs="+", default=[StreamConfig().settle_seconds])
    parser.add_argument("--data-dir", type=Path, default=settings.data_dir)
    parser.add_argument("--models-dir", type=Path, default=settings.models_dir)
    parser.add_argument("--save", action="store_true", help="store the results in the registry")
    args = parser.parse_args()

    registry = ModelRegistry(args.models_dir)
    entry = registry.select("sign", args.model)
    if entry is None:
        raise SystemExit("That model isn't available.")
    recognizer = SignRecognizer(registry.resolve(entry))
    data = SignData.load(args.data_dir / "processed/include.npz")
    index = data.partition("take_disjoint", 7)[args.split]
    index = np.random.default_rng(7).permutation(index)[: args.clips]
    results = []
    for settle in args.settle:
        for fps in args.fps:
            results.append(play(recognizer, data, index, StreamConfig(settle_seconds=settle), fps))
            print(f"settle {settle}: {json.dumps(results[-1])}", flush=True)
    if args.save:
        entry.metrics["streaming"] = {"split": args.split, "by_fps": results}
        registry.register(entry)


if __name__ == "__main__":
    main()
