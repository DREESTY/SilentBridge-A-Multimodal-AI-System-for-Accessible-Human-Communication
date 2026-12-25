"""Write the notebooks in notebooks/ from plain source, so diffs stay readable.

python scripts/make_notebooks.py
"""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SETUP = """import os, sys
from pathlib import Path

ROOT = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p / "backend/app").exists())
sys.path.insert(0, str(ROOT / "backend"))
DATA = Path(os.environ.get("SILENTBRIDGE_DATA_DIR", ROOT / "data"))
MODELS = Path(os.environ.get("SILENTBRIDGE_MODELS_DIR", ROOT / "backend/models"))

import matplotlib.pyplot as plt
import numpy as np"""

NOTEBOOKS = {
    "sign_exploration": [
        "# INCLUDE sign landmarks\n\nNeeds `python scripts/download_data.py include-poses` and `python scripts/preprocess.py sign`.",
        SETUP,
        "## What is in the data",
        """from app.ml.sign.datasets.include import SignData

data = SignData.load(DATA / "processed/include.npz")
lengths = np.diff(data.offsets)
clips = np.bincount(data.labels)
print(f"{len(data.labels)} clips, {len(data.names)} signs, {lengths.sum()} frames")
fig, (a, b) = plt.subplots(1, 2, figsize=(11, 3.2))
a.hist(lengths / 25, bins=40); a.set(xlabel="Clip length (s)", ylabel="Clips")
b.hist(clips, bins=range(1, clips.max() + 2)); b.set(xlabel="Clips per sign", ylabel="Signs");""",
        "## The published split shares recording sittings\n\nClips with neighbouring camera file numbers are takes from one sitting. Most published test clips have one in training.",
        """takes = data.takes()
for protocol in ("official", "take_disjoint"):
    parts = data.partition(protocol)
    shared = np.isin(takes[parts["test"]], takes[parts["train"]]).mean()
    print(f"{protocol:14} train {len(parts['train'])}, val {len(parts['val'])}, test {len(parts['test'])}, shared sittings {shared:.1%}")""",
        "## Landmarks over time",
        """from app.ml.sign.preprocessing.features import LEFT_HAND, RIGHT_HAND, REST_LINE, normalise

BONES = [(11, 12), (11, 13), (13, 15), (12, 14), (14, 16)]
index = next(i for i in range(len(data.labels)) if data.names[data.labels[i]]["id"] == "thank-you")
xy, present = normalise(data.clip(index), float(data.aspects[index]))
fig, axes = plt.subplots(1, 6, figsize=(14, 3), sharex=True, sharey=True)
for ax, t in zip(axes, np.linspace(0, len(xy) - 1, 6).astype(int)):
    for i, j in BONES:
        ax.plot(*xy[t, [i, j]].T, color="0.6", lw=3)
    for hand, color, seen in ((LEFT_HAND, "#e0502b", present[t, 0]), (RIGHT_HAND, "#009490", present[t, 1])):
        if seen:
            ax.scatter(*xy[t, hand].T, s=6, color=color)
    ax.set(title=f"frame {t}", xlim=(-2, 2), ylim=(2.4, -1.8))""",
        "## Hand trajectories, and why resting hands are ignored\n\nThe dashed line is the rest line. INCLUDE shows idle hands below it; a webcam doesn't.",
        """raw = data.clip(index)[..., :2] * [float(data.aspects[index]), 1]
left, right = raw[:, 11], raw[:, 12]
width = np.median(np.linalg.norm(left - right, axis=1)); centre = np.median((left + right) / 2, axis=0)
fig, ax = plt.subplots(figsize=(8, 3))
for hand, name, color in ((LEFT_HAND, "left", "#e0502b"), (RIGHT_HAND, "right", "#009490")):
    seen = np.abs(raw[:, hand]).sum((1, 2)) > 0
    height = (raw[:, hand, 1].mean(1) - centre[1]) / width
    ax.plot(np.where(seen, height, np.nan), color=color, label=name)
ax.axhline(REST_LINE, color="0.4", ls="--"); ax.invert_yaxis(); ax.legend()
ax.set(xlabel="Frame", ylabel="Shoulder widths below shoulders");""",
    ],
    "lipreading_exploration": [
        "# GRID mouth crops\n\nNeeds `python scripts/download_data.py grid --speakers 1` and `python scripts/preprocess.py lip --speakers 1`.",
        SETUP,
        """from app.ml.lipreading.datasets.grid import GridData

folder = DATA / "processed/grid"
speakers = sorted({p.stem.split(".")[0] for p in folder.glob("s*.npy")})
data = GridData.load(folder, speakers)
texts = [data.text(i) for i in range(len(data.meta))]
print(speakers, len(texts), "videos")
print(texts[:5])""",
        "## The mouth, over one sentence\n\nEvery eighth frame. The crop is levelled by the eye line and scaled by face size.",
        """fig, axes = plt.subplots(1, 9, figsize=(14, 1.6))
for ax, t in zip(axes, range(0, 72, 8)):
    ax.imshow(data.clip(0)[t], cmap="gray"); ax.axis("off")
fig.suptitle(texts[0]);""",
        "## The vocabulary is small\n\nThis is why a low error rate on GRID says nothing about reading ordinary speech.",
        """from collections import Counter

words = Counter(w for text in texts for w in text.split())
print(len(words), "words")
top = words.most_common(30)
plt.figure(figsize=(12, 3)); plt.bar([w for w, _ in top], [n for _, n in top]); plt.xticks(rotation=60);""",
    ],
    "model_evaluation": [
        "# Results\n\nEverything here is read from `registry.json`. Nothing is typed in by hand.",
        SETUP,
        """import pandas as pd
from app.ml.common.model_registry import ModelRegistry

entries = ModelRegistry(MODELS).entries()
sign = [e for e in entries if e.task == "sign"]
pd.DataFrame(
    [{"model": e.name, "view": view, **{k: e.metrics[key][k] for k in ("accuracy", "top5_accuracy", "macro_precision", "macro_recall", "macro_f1")}}
     for e in sign for key, view in (("test", "as filmed"), ("webcam", "webcam crop")) if key in e.metrics]
).round(3)""",
        "## Training history",
        """neural = [e for e in entries if e.history and e.task != "fusion"]
fig, axes = plt.subplots(1, max(len(neural), 1), figsize=(4 * max(len(neural), 1), 3), squeeze=False)
for ax, e in zip(axes[0], neural):
    ax.plot([h["train_loss"] for h in e.history], label="training"); ax.plot([h["val_loss"] for h in e.history], label="validation")
    ax.set(title=e.name, xlabel="Epoch", ylabel="Loss"); ax.legend()
fig.tight_layout()""",
        "## Confusion matrix of the served sign model",
        """import json

confusion = json.loads((ROOT / "backend/app/assets/sign_confusion.json").read_text())
matrix = np.array(confusion["matrix"], float); matrix /= np.maximum(matrix.sum(1, keepdims=True), 1)
plt.figure(figsize=(7, 6)); plt.imshow(matrix, cmap="Greens", vmin=0, vmax=1); plt.colorbar(label="Share of clips")
plt.xticks(range(len(matrix)), confusion["labels"], rotation=90); plt.yticks(range(len(matrix)), confusion["labels"])
plt.xlabel("Predicted"); plt.ylabel("Actual");""",
        "## Lip reading and fusion",
        """display(pd.DataFrame(
    [{"model": e.name, "speakers": label, **{k: e.metrics[key].get(k) for k in ("wer", "cer")}}
     for e in entries if e.task == "lip" for key, label in (("test_seen", "known"), ("test_unseen", "new"))]))
for e in entries:
    if e.task == "fusion":
        display(pd.DataFrame({c: {m: v["accuracy"] for m, v in methods.items()} for c, methods in e.metrics["conditions"].items()}).T.round(3))""",
    ],
}


def main() -> None:
    (ROOT / "notebooks").mkdir(exist_ok=True)
    for name, sources in NOTEBOOKS.items():
        cells = []
        for number, source in enumerate(sources):
            markdown = source.startswith("#")
            cell = {
                "cell_type": "markdown" if markdown else "code",
                "id": f"cell-{number}",
                "metadata": {},
                "source": source.splitlines(keepends=True),
            }
            if not markdown:
                cell |= {"execution_count": None, "outputs": []}
            cells.append(cell)
        book = {
            "cells": cells,
            "metadata": {
                "kernelspec": {
                    "display_name": "Python 3",
                    "language": "python",
                    "name": "python3",
                }
            },
            "nbformat": 4,
            "nbformat_minor": 5,
        }
        path = ROOT / f"notebooks/{name}.ipynb"
        path.write_text(
            json.dumps(book, indent=1, ensure_ascii=False) + "\n",
            encoding="utf-8",
            newline="\n",
        )
        print(path.relative_to(ROOT))


if __name__ == "__main__":
    main()
