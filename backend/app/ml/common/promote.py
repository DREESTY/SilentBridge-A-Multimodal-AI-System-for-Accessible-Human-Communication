"""Serve the model with the best validation score.

    python -m app.ml.common.promote sign lip

Test figures are never looked at. Models trained on INCLUDE's published split are
skipped, because its validation clips share recording sessions with training.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from app.core.config import get_settings
from app.ml.common.model_registry import ModelEntry, ModelRegistry


def score(entry: ModelEntry) -> float:
    if entry.task == "sign":
        return entry.metrics["validation"]["macro_f1"]
    # People may say a sentence or a single word, so both errors count equally.
    val = entry.metrics["val"]
    return -(val["wer"] + 1 - val["single_word_accuracy"]) / 2


def promote(registry: ModelRegistry, task: str) -> str:
    entries = [e for e in registry.for_task(task) if not e.name.endswith("-official")]
    if not entries:
        raise SystemExit(f"No {task} model is registered.")
    best = max(entries, key=score)
    registry.set_serving(task, best.name)
    return best.name


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tasks", nargs="+", choices=["sign", "lip"])
    parser.add_argument("--models-dir", type=Path, default=get_settings().models_dir)
    args = parser.parse_args()
    for task in args.tasks:
        print(f"{task}: serving {promote(ModelRegistry(args.models_dir), task)}")


if __name__ == "__main__":
    main()
