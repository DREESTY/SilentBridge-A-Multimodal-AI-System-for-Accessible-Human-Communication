"""GRID (Cooke et al., 2006) as packed mouth crops.

``python -m app.ml.lipreading.datasets.grid --speakers 1 2 3`` reads the videos
straight out of the Zenodo archives, discards audio, and writes one uint8 array
per speaker plus transcripts and word timings.
"""

from __future__ import annotations

import argparse
import json
import os
import tempfile
import zipfile
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from app.ml.lipreading.preprocessing.mouth import HEIGHT, WIDTH, MouthExtractor, NoFace

FRAMES = 75
SKIP = {"sil", "sp"}
LEXICON = frozenset(
    [
        "bin",
        "lay",
        "place",
        "set",
        "blue",
        "green",
        "red",
        "white",
        "at",
        "by",
        "in",
        "with",
        "a",
        "b",
        "c",
        "d",
        "e",
        "f",
        "g",
        "h",
        "i",
        "j",
        "k",
        "l",
        "m",
        "n",
        "o",
        "p",
        "q",
        "r",
        "s",
        "t",
        "u",
        "v",
        "x",
        "y",
        "z",
        "zero",
        "one",
        "two",
        "three",
        "four",
        "five",
        "six",
        "seven",
        "eight",
        "nine",
        "again",
        "now",
        "please",
        "soon",
    ]
)


def parse_alignment(text: str) -> list[tuple[int, int, str]]:
    """Word timings in video frames. GRID counts 1000 units per frame."""
    words = []
    for line in text.splitlines():
        parts = line.split()
        if len(parts) == 3 and parts[2] not in SKIP:
            words.append((round(int(parts[0]) / 1000), round(int(parts[1]) / 1000), parts[2]))
    return words


def _decode(raw: bytes) -> list[np.ndarray]:
    handle, name = tempfile.mkstemp(suffix=".mpg")
    try:
        with os.fdopen(handle, "wb") as out:
            out.write(raw)
        capture = cv2.VideoCapture(name)
        frames = []
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        capture.release()
        return frames
    finally:
        os.unlink(name)


def _speaker(job: tuple[str, str, str, int, int]) -> str:
    raw_dir, out_dir, speaker, shard, shards = job
    cv2.setNumThreads(1)
    raw, out = Path(raw_dir), Path(out_dir)
    crops, meta, skipped = [], [], 0
    with zipfile.ZipFile(raw / f"{speaker}.zip") as z:
        wanted = {Path(n).stem for n in z.namelist()}
    with zipfile.ZipFile(raw / "alignments.zip") as z:
        # By file name, not folder: names are unique, and the published archive files
        # the transcripts of s5's videos under s6.
        texts = {
            Path(n).stem: n for n in z.namelist() if n.endswith(".align") and "__MACOSX" not in n
        }
        texts = {stem: z.read(n).decode() for stem, n in texts.items() if stem in wanted}
    with zipfile.ZipFile(raw / f"{speaker}.zip") as z, MouthExtractor() as extractor:
        videos = sorted(
            n for n in z.namelist() if n.lower().endswith((".mpg", ".mpeg")) and "__MACOSX" not in n
        )
        for name in videos[shard::shards]:
            stem = Path(name).stem
            words = parse_alignment(texts.get(stem, ""))
            frames = _decode(z.read(name))
            if not words or len(frames) < FRAMES - 3:
                skipped += 1
                continue
            try:
                clip = extractor.extract(frames[:FRAMES]).frames
            except NoFace:
                skipped += 1
                continue
            if len(clip) < FRAMES:
                clip = np.concatenate([clip, np.repeat(clip[-1:], FRAMES - len(clip), 0)])
            crops.append(clip)
            meta.append({"speaker": speaker, "id": stem, "words": words})
    if not crops:
        raise ValueError(f"no usable videos for {speaker}; are its transcripts in the archive?")
    np.save(out / f"{speaker}.{shard}.npy", np.stack(crops))
    (out / f"{speaker}.{shard}.json").write_text(json.dumps(meta))
    return f"{speaker}.{shard}: {len(meta)} clips, {skipped} skipped"


@dataclass
class GridData:
    clips: list[np.ndarray]  # memory-mapped shards
    where: np.ndarray  # (N, 2) shard and row
    meta: list[dict]

    @classmethod
    def load(cls, folder: Path, speakers: list[str]) -> GridData:
        clips, where, meta = [], [], []
        for path in sorted(folder.glob("s*.npy")):
            if path.stem.split(".")[0] not in speakers:
                continue
            rows = json.loads(path.with_suffix(".json").read_text())
            where += [(len(clips), i) for i in range(len(rows))]
            clips.append(np.load(path, mmap_mode="r"))
            meta += rows
        missing = set(speakers) - {m["speaker"] for m in meta}
        if missing:
            raise FileNotFoundError(f"GRID speakers not processed yet: {sorted(missing)}")
        return cls(clips, np.array(where), meta)

    def clip(self, i: int) -> np.ndarray:
        shard, row = self.where[i]
        return np.asarray(self.clips[shard][row])

    def text(self, i: int) -> str:
        return " ".join(w for _, _, w in self.meta[i]["words"])


def split_indices(data: GridData, unseen: list[str], seed: int = 7) -> dict[str, np.ndarray]:
    """Split by speaker first, then by sentence.

    Held-out speakers form ``test_unseen``, apart from a sixth of their clips used
    only to calibrate confidence. For the rest, *sentences* are split, so none in
    validation or ``test_seen`` occurs in training for any speaker.
    """
    seen_texts = sorted(
        {data.text(i) for i, m in enumerate(data.meta) if m["speaker"] not in unseen}
    )
    order = np.random.default_rng(seed).permutation(len(seen_texts))
    held = int(len(order) * 0.08)
    role = {seen_texts[k]: "val" for k in order[:held]}
    role |= {seen_texts[k]: "test_seen" for k in order[held : 2 * held]}
    names = ("train", "val", "test_seen", "test_unseen", "calibration")
    groups: dict[str, list[int]] = {name: [] for name in names}
    for i, m in enumerate(data.meta):
        if m["speaker"] in unseen:
            key = "calibration" if i % 6 == 0 else "test_unseen"
        else:
            key = role.get(data.text(i), "train")
        groups[key].append(i)
    return {k: np.array(v, dtype=int) for k, v in groups.items()}


def main() -> None:
    from app.core.config import get_settings

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=get_settings().data_dir)
    parser.add_argument("--speakers", nargs="+", type=int, required=True)
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    out = args.data_dir / "processed/grid"
    out.mkdir(parents=True, exist_ok=True)
    jobs = [
        (str(args.data_dir / "raw/grid"), str(out), f"s{n}", shard, args.workers)
        for n in args.speakers
        for shard in range(args.workers)
        if not (out / f"s{n}.{shard}.json").exists()
    ]
    with ProcessPoolExecutor(args.workers) as pool:
        for line in pool.map(_speaker, jobs):
            print(line, flush=True)
    print(f"crops are {HEIGHT}x{WIDTH}, {FRAMES} frames")


if __name__ == "__main__":
    main()
