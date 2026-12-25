"""Build the practice references shipped with the app.

For every sign this picks the medoid clip: the real recording closest, on
average, to all other recordings of that sign. Scoring tolerances come from
distances between different takes of the same sign. The script then checks the
score itself: does the right sign score higher than a wrong one?

    python -m app.ml.sign.evaluation.build_references
"""

from __future__ import annotations

import argparse
import json
from itertools import combinations
from pathlib import Path

import numpy as np

from app.core.config import BACKEND_DIR, get_settings
from app.ml.sign.datasets.include import SignData
from app.ml.sign.evaluation.practice import COMPONENTS, distances, evaluate, prepare
from app.ml.sign.preprocessing.features import BODY, UnusableLandmarks, active_span, normalise

ASSETS = BACKEND_DIR / "app/assets"
FPS = 25.0
UNITS = 1000  # stored as int16 thousandths of a shoulder width


def main() -> None:
    from sklearn.metrics import roc_auc_score

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=get_settings().data_dir)
    parser.add_argument("--per-sign", type=int, default=9)
    args = parser.parse_args()
    data = SignData.load(args.data_dir / "processed/include.npz")
    parts = data.partition("take_disjoint")
    takes, rng = data.takes(), np.random.default_rng(7)

    references, durations = [], []
    spread: dict[str, list[float]] = {c: [] for c in COMPONENTS}
    for label in range(len(data.names)):
        own = parts["train"][data.labels[parts["train"]] == label]
        clips = []
        for i in rng.permutation(own)[: args.per_sign]:
            try:
                xy, present = normalise(data.clip(i), float(data.aspects[i]))
                span = active_span(present)
                clips.append(
                    (i, prepare(data.clip(i), float(data.aspects[i])), span.stop - span.start)
                )
            except UnusableLandmarks:
                continue
        cost = np.zeros((len(clips), len(clips)))
        for a, b in combinations(range(len(clips)), 2):
            values, _ = distances(clips[a][1], clips[b][1])
            cost[a, b] = cost[b, a] = sum(values.values()) if values else 5.0
            if values and takes[clips[a][0]] != takes[clips[b][0]]:
                for name in COMPONENTS:
                    spread[name].append(values[name])
        best = int(cost.sum(1).argmin())
        references.append(clips[best][1])
        durations.append(clips[best][2] / FPS)

    tolerance = {
        c: (float(np.percentile(v, 50)), float(np.percentile(v, 90))) for c, v in spread.items()
    }

    # Check on test takes, none of which shaped a reference or a tolerance.
    right, wrong = [], []
    own_scores: dict[int, list[float]] = {}
    tested = []
    for i in rng.permutation(parts["test"]):
        try:
            attempt = prepare(data.clip(i), float(data.aspects[i]))
        except UnusableLandmarks:
            continue
        tested.append(i)
        label = data.labels[i]
        other = int((label + rng.integers(1, len(references))) % len(references))
        for target, bucket in ((label, right), (other, wrong)):
            try:
                result = evaluate(attempt, references[target], tolerance, 1.0, 1.0)
                bucket.append(result.score)
            except UnusableLandmarks:
                bucket.append(0.0)
    # A sign whose correct performances score poorly cannot be graded fairly.
    for i, score in zip(tested, right, strict=True):
        own_scores.setdefault(int(data.labels[i]), []).append(score)
    signs = [
        {**name, "evaluable": bool(np.median(own_scores.get(k, [0.0])) >= 60)}
        for k, name in enumerate(data.names)
    ]
    auc = roc_auc_score([1] * len(right) + [0] * len(wrong), right + wrong)
    report = {
        "auc_right_vs_wrong_sign": round(float(auc), 4),
        "median_score_right_sign": round(float(np.median(right)), 1),
        "median_score_wrong_sign": round(float(np.median(wrong)), 1),
        "right_sign_scoring_60_or_more": round(float(np.mean(np.array(right) >= 60)), 4),
        "wrong_sign_scoring_60_or_more": round(float(np.mean(np.array(wrong) >= 60)), 4),
        "samples": len(right),
        "evaluable_signs": sum(sign["evaluable"] for sign in signs),
    }

    points = np.stack([r[0] for r in references])
    keep = np.r_[BODY, 33:75]
    slim = np.zeros_like(points)
    slim[:, :, keep] = points[:, :, keep]
    ASSETS.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        ASSETS / "reference_signs.npz",
        points=np.rint(slim * UNITS).astype(np.int16),
        present=np.stack([r[1] for r in references]),
        durations=np.array(durations, dtype=np.float32),
    )
    (ASSETS / "reference_signs.json").write_text(
        json.dumps(
            {
                "source": "INCLUDE (AI4Bharat), OpenHands pose release, CC BY 4.0",
                "signs": signs,
                "tolerance": tolerance,
                "evaluation": report,
            },
            indent=1,
        )
        + "\n",
        encoding="utf-8",
        newline="\n",
    )
    print(json.dumps({"tolerance": tolerance, "evaluation": report}, indent=1))


if __name__ == "__main__":
    main()
