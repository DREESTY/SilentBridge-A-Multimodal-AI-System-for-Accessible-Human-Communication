"""Change how sure a trained sign model must be before it commits to a word.

    python -m app.ml.sign.evaluation.threshold --model sign-bilstm --precision 0.9

The threshold is the lowest confidence that reaches the wanted precision on the
saved *validation* predictions. Test figures are then recomputed at it. Weights
don't change.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from app.core.config import get_settings
from app.ml.common.calibration import pick_threshold
from app.ml.common.checkpoint_manager import load_checkpoint, save_checkpoint
from app.ml.common.model_registry import ModelRegistry, sha256_file
from app.ml.sign.training.train import final_report


def retune(models_dir: Path, name: str, precision: float) -> dict[str, dict]:
    registry = ModelRegistry(models_dir)
    entry = registry.get(name)
    if entry is None or entry.task != "sign":
        raise SystemExit(f"{name} is not a registered sign model.")
    with np.load(models_dir / "predictions" / f"{name}.npz") as saved:
        probs = {
            "test": (saved["test_probs"], saved["test_labels"]),
            "webcam": (saved["webcam_probs"], saved["test_labels"]),
            "validation": (saved["val_probs"], saved["val_labels"]),
        }
    threshold, _, _ = pick_threshold(*probs["validation"], precision)
    file = registry.resolve(entry)
    if file.suffix == ".pt":
        save_checkpoint(file, load_checkpoint(file) | {"threshold": threshold})
        entry.sha256 = sha256_file(file)
    for split, (scores, labels) in probs.items():
        report = final_report(scores, labels, scores.shape[1], threshold)
        entry.metrics[split] |= {k: report[k] for k in ("accepted_coverage", "accepted_precision")}
    entry.metrics["test"]["threshold"] = threshold
    registry.register(entry)
    return entry.metrics


def main() -> None:
    settings = get_settings()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--precision", type=float, default=0.9)
    parser.add_argument("--models-dir", type=Path, default=settings.models_dir)
    args = parser.parse_args()
    for split, scores in retune(args.models_dir, args.model, args.precision).items():
        print(
            f"{split}: accepts {scores['accepted_coverage']:.1%}, "
            f"of which {scores['accepted_precision']:.1%} are right"
        )


if __name__ == "__main__":
    main()
