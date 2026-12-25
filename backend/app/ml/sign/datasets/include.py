"""INCLUDE (Sridhar et al., 2020) as packed landmark arrays.

``python -m app.ml.sign.datasets.include --data-dir <dir>`` converts the official
OpenHands pose release into one compact ``include.npz`` with the official
train / validation / test assignment.
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import pickle
import re
import zipfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np

SPLITS = ("train", "test")
LABELS = {  # folder names that need tidying before people read them
    "big-large": "Big or large",
    "small-little": "Small or little",
    "ex-monsoon": "Monsoon",
}
TAKE_GAP = 5  # file numbers closer than this belong to one sitting


class _ArrayUnpickler(pickle.Unpickler):
    """Only NumPy array reconstruction is allowed; anything else is refused."""

    ALLOWED = {
        ("numpy", "dtype"),
        ("numpy", "ndarray"),
        ("numpy.core.multiarray", "_reconstruct"),
        ("numpy._core.multiarray", "_reconstruct"),
        ("numpy.core.numeric", "_frombuffer"),
        ("numpy._core.numeric", "_frombuffer"),
    }

    def find_class(self, module: str, name: str):
        if (module, name) not in self.ALLOWED:
            raise pickle.UnpicklingError(f"refused to load {module}.{name}")
        return super().find_class(module.replace("numpy.core", "numpy._core"), name)


def load_pose(raw: bytes) -> tuple[np.ndarray, float]:
    """Landmarks as ``(T, 75, 2)`` and the source aspect ratio."""
    pose = _ArrayUnpickler(io.BytesIO(raw)).load()
    height, width = pose["vid_shape"][:2]
    return np.asarray(pose["keypoints"], dtype=np.float32)[:, :, :2], float(width / height)


def slug(name: str) -> str:
    """``'12. Good Morning'`` and ``'Good Morning'`` both become ``'good-morning'``."""
    name = re.sub(r"^\d+\.\s*", "", name).lower()
    return re.sub(r"[^a-z0-9]+", "-", name).strip("-")


@dataclass
class SignData:
    points: np.ndarray  # (total frames, 75, 2), image-relative
    offsets: np.ndarray  # clip i is points[offsets[i]:offsets[i + 1]]
    labels: np.ndarray
    splits: np.ndarray  # index into SPLITS
    numbers: np.ndarray  # camera file number, a proxy for the recording session
    aspects: np.ndarray  # source width / height
    names: list[dict]  # [{"id", "label", "category"}]

    def clip(self, i: int) -> np.ndarray:
        return self.points[self.offsets[i] : self.offsets[i + 1]]

    def takes(self) -> np.ndarray:
        """Group id per clip: consecutive recordings of one sign share a group.

        INCLUDE has no signer labels, but each signer repeated a sign several
        times in a row, so clips of a sign with near-consecutive camera file
        numbers are one signer in one sitting.
        """
        groups = np.zeros(len(self.labels), dtype=int)
        order = np.lexsort((self.numbers, self.labels))
        same = (np.diff(self.labels[order]) == 0) & (np.diff(self.numbers[order]) <= TAKE_GAP)
        groups[order] = np.cumsum(np.concatenate([[0], ~same]))
        return groups

    def partition(self, protocol: str, seed: int = 7) -> dict[str, np.ndarray]:
        """Clip indices for ``train``, ``val`` and ``test``.

        ``official``: the published test list; validation is a random 10% of train.
        ``take_disjoint``: every take group lies in exactly one split, so the
        model is never tested on a near-duplicate of a training clip.
        """
        rng = np.random.default_rng(seed)
        if protocol == "official":
            train = np.flatnonzero(self.splits == 0)
            val = []
            for label in np.unique(self.labels[train]):
                own = rng.permutation(train[self.labels[train] == label])
                val += list(own[: max(1, round(len(own) * 0.1))])
            val = np.array(sorted(val))
            return {
                "train": np.setdiff1d(train, val),
                "val": val,
                "test": np.flatnonzero(self.splits == 1),
            }
        if protocol != "take_disjoint":
            raise ValueError(f"unknown protocol {protocol!r}")
        groups = self.takes()
        parts: dict[str, list[int]] = {"train": [], "val": [], "test": []}
        for label in range(len(self.names)):
            own = np.flatnonzero(self.labels == label)
            takes = [own[groups[own] == g] for g in rng.permutation(np.unique(groups[own]))]
            # One take is tested and the smallest other one validates, as long as
            # that leaves at least half of the sign's clips for training.
            budget = len(own) / 2
            for role in ("test", "val"):
                if role == "val":
                    takes.sort(key=len)
                pick = next((i for i, t in enumerate(takes) if len(t) <= budget), None)
                if pick is None or len(takes) < 2:
                    break
                budget -= len(takes[pick])
                parts[role] += list(takes.pop(pick))
            for take in takes:
                parts["train"] += list(take)
        return {k: np.array(sorted(v), dtype=int) for k, v in parts.items()}

    @classmethod
    def load(cls, path: Path) -> SignData:
        with np.load(path, allow_pickle=False) as z:
            return cls(
                z["points"],
                z["offsets"],
                z["labels"],
                z["splits"],
                z["numbers"],
                z["aspects"],
                json.loads(str(z["names"])),
            )

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(
            path,
            points=self.points.astype(np.float32),
            offsets=self.offsets,
            labels=self.labels,
            splits=self.splits,
            numbers=self.numbers,
            aspects=self.aspects,
            names=np.array(json.dumps(self.names)),
        )


def _read_splits(archive: zipfile.ZipFile) -> dict[str, str]:
    """Video path (without suffix) to split name, from the release's CSV files."""
    assignment: dict[str, str] = {}
    for name in archive.namelist():
        stem = Path(name).stem.lower()
        if not name.endswith(".csv") or not stem.endswith("_include"):
            continue
        split = next((s for s in SPLITS if s in stem), None)
        if split is None:
            continue
        for row in csv.DictReader(io.TextIOWrapper(archive.open(name), "utf-8")):
            key = row["FilePath"].rsplit(".", 1)[0]
            if assignment.setdefault(key, split) != split:
                raise ValueError(f"{key} appears in two splits")
    return assignment


def convert(source: Path, destination: Path) -> SignData:
    with zipfile.ZipFile(source) as outer:
        with zipfile.ZipFile(outer.open("INCLUDE/Train_Test_Split.zip")) as inner:
            assignment = _read_splits(inner)
        clips, labels, splits, numbers, aspects = [], [], [], [], []
        unmatched = 0
        classes: dict[str, dict] = {}
        with zipfile.ZipFile(outer.open("INCLUDE/Pose_Signs.zip")) as inner:
            # Archive order: seeking backwards in a nested archive re-reads it from the start.
            for info in sorted(inner.infolist(), key=lambda i: i.header_offset):
                if not info.filename.endswith(".pkl"):
                    continue
                category, sign, video = info.filename.removesuffix(".pkl").split("/")[-3:]
                split = assignment.get(f"{category}/{sign}/{video}")
                if split is None:
                    unmatched += 1
                    continue
                pose, aspect = load_pose(inner.read(info))
                if len(pose) < 8:
                    continue
                label = re.sub(r"^\d+\.\s*", "", sign)
                classes.setdefault(
                    slug(sign),
                    {
                        "id": slug(sign),
                        "label": LABELS.get(slug(sign), label[:1].upper() + label[1:]),
                        "category": category.replace("_", " "),
                    },
                )
                clips.append(pose)
                aspects.append(aspect)
                labels.append(slug(sign))
                splits.append(SPLITS.index(split))
                digits = re.search(r"(\d+)", video)
                numbers.append(int(digits.group(1)) if digits else -1)
    print(
        f"{len(assignment)} listed clips, {len(clips)} converted, {unmatched} poses not in a split"
    )
    order = sorted(classes)
    position = {name: i for i, name in enumerate(order)}
    data = SignData(
        np.concatenate(clips),
        np.cumsum([0, *map(len, clips)]),
        np.array([position[x] for x in labels]),
        np.array(splits),
        np.array(numbers),
        np.array(aspects, dtype=np.float32),
        [classes[name] for name in order],
    )
    data.save(destination)
    return data


def main() -> None:
    from app.core.config import get_settings

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=get_settings().data_dir)
    args = parser.parse_args()
    data = convert(
        args.data_dir / "raw/include-poses/INCLUDE.zip", args.data_dir / "processed/include.npz"
    )
    lengths = np.diff(data.offsets)
    print(f"{len(data.labels)} clips, {len(data.names)} signs, {lengths.sum()} frames")
    low, middle, high = (int(v) for v in np.percentile(lengths, [0, 50, 100]))
    print(f"frames per clip: median {middle}, range {low}-{high}")
    print("aspect ratios:", np.unique(data.aspects.round(3), return_counts=True))
    groups = data.takes()
    per_sign = [len(np.unique(groups[data.labels == k])) for k in range(len(data.names))]
    print("takes per sign:", dict(zip(*np.unique(per_sign, return_counts=True), strict=True)))
    for protocol in ("official", "take_disjoint"):
        parts = data.partition(protocol)
        shared = np.isin(groups[parts["test"]], groups[parts["train"]]).mean()
        sizes = {k: len(v) for k, v in parts.items()}
        signs = len(np.unique(data.labels[parts["test"]]))
        print(f"{protocol}: {sizes}, {signs} signs tested, {shared:.1%} of test clips share a take")


if __name__ == "__main__":
    main()
