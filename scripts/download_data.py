"""Download the openly licensed datasets SilentBridge trains on.

Resumable, parallel (HTTP range) and MD5-verified against the Zenodo record.

    python scripts/download_data.py include-poses
    python scripts/download_data.py grid --speakers 1 2 3 4
    python scripts/download_data.py --list

Files land in ``$SILENTBRIDGE_DATA_DIR/raw`` (default ``./data/raw``).
"""

from __future__ import annotations

import argparse
import hashlib
import http.client
import json
import os
import shutil
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

USER_AGENT = "dataset-downloader/1.0"
CHUNK = 4 * 1024 * 1024

DATASETS = {
    "include-poses": {
        "record": "6674324",
        "files": ["INCLUDE.zip"],
        "about": "MediaPipe Holistic poses for INCLUDE (AI4Bharat OpenHands release), CC BY 4.0",
    },
    "include-videos": {
        "record": "4010759",
        "files": None,
        "about": "INCLUDE source videos, CC BY 4.0. About 57 GB; pick archives with --files",
    },
    "grid": {
        "record": "3625687",
        "files": None,
        "about": "GRID audio-visual sentence corpus, CC BY 4.0. About 400 MB per speaker",
    },
}


def fetch_json(url: str) -> dict:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=60) as resp:
        return json.load(resp)


def fetch_range(url: str, start: int, end: int, part: Path, attempts: int = 12) -> None:
    """Fetch one byte range to ``part``, retrying with backoff."""
    expected = end - start + 1
    if part.exists() and part.stat().st_size == expected:
        return
    for attempt in range(attempts):
        try:
            req = urllib.request.Request(
                url, headers={"User-Agent": USER_AGENT, "Range": f"bytes={start}-{end}"}
            )
            with urllib.request.urlopen(req, timeout=60) as resp:
                if resp.status != 206:
                    raise OSError(
                        f"server ignored the range request (HTTP {resp.status})"
                    )
                data = resp.read()
            if len(data) != expected:
                raise OSError(f"short read: {len(data)} of {expected} bytes")
            tmp = part.with_suffix(".tmp")
            tmp.write_bytes(data)
            tmp.replace(part)
            return
        except (OSError, http.client.HTTPException) as exc:
            if attempt == attempts - 1:
                raise RuntimeError(f"giving up on bytes {start}-{end}: {exc}") from exc
            time.sleep(min(30, 2**attempt))


def md5sum(path: Path) -> str:
    digest = hashlib.md5()  # Zenodo publishes MD5 checksums
    with path.open("rb") as handle:
        while block := handle.read(1 << 20):
            digest.update(block)
    return digest.hexdigest()


def download(entry: dict, dest_dir: Path, workers: int) -> Path:
    name, size = entry["key"], entry["size"]
    checksum = entry["checksum"].removeprefix("md5:")
    dest = dest_dir / name
    if dest.exists() and dest.stat().st_size == size:
        print(f"{name}: already present", flush=True)
        return dest

    parts_dir = dest_dir / f".{name}.parts"
    parts_dir.mkdir(parents=True, exist_ok=True)
    ranges = [(i, min(i + CHUNK, size) - 1) for i in range(0, size, CHUNK)]
    parts = [parts_dir / f"{i:06d}" for i in range(len(ranges))]
    url = entry["links"]["self"]
    started, last = time.time(), 0.0
    done = 0
    with ThreadPoolExecutor(max_workers=workers) as pool:
        jobs = [
            pool.submit(fetch_range, url, start, end, part)
            for (start, end), part in zip(ranges, parts, strict=True)
        ]
        for job in as_completed(jobs):
            job.result()
            done += 1
            if time.time() - last > 15 or done == len(jobs):
                last = time.time()
                mb = done * CHUNK / 1e6
                print(
                    f"{name}: {done}/{len(jobs)} parts, "
                    f"{mb / max(time.time() - started, 1e-6):.2f} MB/s",
                    flush=True,
                )

    joined = dest.with_suffix(dest.suffix + ".joining")
    with joined.open("wb") as out:
        for part in parts:
            with part.open("rb") as handle:
                shutil.copyfileobj(handle, out)
    if md5sum(joined) != checksum:
        joined.unlink()
        shutil.rmtree(parts_dir)
        raise RuntimeError(f"{name}: checksum mismatch; run the command again")
    joined.replace(dest)
    shutil.rmtree(parts_dir)
    print(f"{name}: verified ({size / 1e6:.0f} MB)", flush=True)
    return dest


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", nargs="?", choices=sorted(DATASETS))
    parser.add_argument("--list", action="store_true", help="show datasets and exit")
    parser.add_argument("--files", nargs="+", help="specific archive names")
    parser.add_argument("--speakers", nargs="+", type=int, help="GRID speaker numbers")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path(os.getenv("SILENTBRIDGE_DATA_DIR", "data")),
    )
    args = parser.parse_args()

    if args.list or not args.dataset:
        for key, spec in DATASETS.items():
            print(f"{key:16s} {spec['about']}")
        return 0

    spec = DATASETS[args.dataset]
    wanted = args.files or spec["files"]
    if args.dataset == "grid" and not args.files:
        if not args.speakers:
            parser.error("grid needs --speakers, e.g. --speakers 1 2 3")
        wanted = ["alignments.zip", *(f"s{n}.zip" for n in args.speakers)]
    if not wanted:
        parser.error(f"{args.dataset} is very large; choose archives with --files")

    record = fetch_json(f"https://zenodo.org/api/records/{spec['record']}")
    available = {item["key"]: item for item in record["files"]}
    if missing := [name for name in wanted if name not in available]:
        parser.error(f"not in the record: {missing}. Available: {sorted(available)}")

    dest_dir = args.data_dir / "raw" / args.dataset
    dest_dir.mkdir(parents=True, exist_ok=True)
    needed = sum(available[n]["size"] for n in wanted if not (dest_dir / n).exists())
    free = shutil.disk_usage(dest_dir).free
    print(
        f"need {needed / 1e9:.2f} GB (doubled while joining), {free / 1e9:.1f} GB free",
        flush=True,
    )
    if free < needed * 2 + 2e9:
        print("Not enough free disk space.", file=sys.stderr)
        return 1
    for name in wanted:
        download(available[name], dest_dir, args.workers)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
