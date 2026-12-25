"""Write the full evaluation report of a trained sign model.

    python -m app.ml.sign.evaluation.report --model sign-transformer --publish

Produces a per-sign classification report (CSV) and a confusion plot in the
models directory. ``--publish`` also writes the category-level confusion matrix
that the Insights page shows.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from app.core.config import BACKEND_DIR, get_settings
from app.ml.sign.datasets.include import SignData


def main() -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import pandas as pd
    from sklearn.metrics import classification_report

    settings = get_settings()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--data-dir", type=Path, default=settings.data_dir)
    parser.add_argument("--models-dir", type=Path, default=settings.models_dir)
    parser.add_argument("--publish", action="store_true")
    args = parser.parse_args()

    names = SignData.load(args.data_dir / "processed/include.npz").names
    folder = args.models_dir / "predictions"
    with np.load(folder / f"{args.model}.npz") as saved:
        truth, guess = saved["test_labels"], saved["test_probs"].argmax(1)

    present = np.unique(truth)
    table = classification_report(
        truth,
        guess,
        labels=present,
        target_names=[names[i]["label"] for i in present],
        output_dict=True,
        zero_division=0,
    )
    pd.DataFrame(table).T.to_csv(folder / f"{args.model}-per-sign.csv")

    categories = sorted({n["category"] for n in names})
    lookup = np.array([categories.index(n["category"]) for n in names])
    matrix = np.zeros((len(categories), len(categories)), dtype=int)
    np.add.at(matrix, (lookup[truth], lookup[guess]), 1)

    pairs: dict[tuple[int, int], int] = {}
    for a, b in zip(truth, guess, strict=True):
        if a != b:
            pairs[(int(a), int(b))] = pairs.get((int(a), int(b)), 0) + 1
    worst = sorted(pairs.items(), key=lambda kv: -kv[1])[:12]
    confused = [
        {
            "actual": names[a]["label"],
            "predicted": names[b]["label"],
            "count": count,
            "of": int((truth == a).sum()),
        }
        for (a, b), count in worst
    ]

    share = matrix / np.maximum(matrix.sum(1, keepdims=True), 1)
    figure, axis = plt.subplots(figsize=(8, 7))
    axis.imshow(share, cmap="Blues", vmin=0, vmax=1)
    axis.set_xticks(range(len(categories)), categories, rotation=60, ha="right")
    axis.set_yticks(range(len(categories)), categories)
    axis.set_xlabel("Predicted category")
    axis.set_ylabel("Actual category")
    axis.set_title(f"{args.model}: test confusion by category")
    figure.tight_layout()
    figure.savefig(folder / f"{args.model}-confusion.png", dpi=140)

    if args.publish:
        payload = {
            "model": args.model,
            "labels": categories,
            "matrix": matrix.tolist(),
            "most_confused": confused,
        }
        (BACKEND_DIR / "app/assets/sign_confusion.json").write_text(
            json.dumps(payload) + "\n", encoding="utf-8", newline="\n"
        )
    print(json.dumps(confused[:6], indent=1))


if __name__ == "__main__":
    main()
