"""Download individual INCLUDE videos without fetching the 57 GB archive.

Zenodo allows byte-range requests, so single files can be read out of the
remote zip archives. Used for checking the app against real signing.

    python scripts/fetch_include_videos.py Greetings hello thank-you --clips 1
"""

from __future__ import annotations

import argparse
import http.client
import io
import json
import os
import re
import shutil
import time
import urllib.error
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

RECORD = "https://zenodo.org/api/records/4010759"
BLOCK = 1 << 20
AHEAD = 4  # more parallel requests than this run into Zenodo's rate limit


class RemoteFile(io.RawIOBase):
    """A read-only, seekable view of a URL, fetched in cached blocks."""

    def __init__(self, url: str, size: int) -> None:
        self.url, self.size, self.at = url, size, 0
        self.cache: dict[int, bytes] = {}

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.at

    def seek(self, offset: int, whence: int = 0) -> int:
        self.at = offset + (0, self.at, self.size)[whence]
        return self.at

    def _fetch(self, number: int) -> bytes:
        start = number * BLOCK
        stop = min(self.size, start + BLOCK) - 1
        request = urllib.request.Request(
            self.url, headers={"Range": f"bytes={start}-{stop}"}
        )
        for attempt in range(10):
            try:
                with urllib.request.urlopen(request, timeout=60) as response:
                    if response.status != 206:
                        raise SystemExit("The server ignored the byte range.")
                    return response.read()
            except (OSError, http.client.HTTPException) as error:
                if attempt == 9:
                    raise
                wait = 1.0
                if isinstance(error, urllib.error.HTTPError) and error.code == 429:
                    after = error.headers.get("Retry-After", "")
                    wait = float(after) if after.isdigit() else 15.0 * (attempt + 1)
                time.sleep(wait)
        raise AssertionError

    def _block(self, number: int) -> bytes:
        if number not in self.cache:
            # Reading forward: fetch several blocks at once to hide latency.
            ahead = AHEAD if number - 1 in self.cache else 1
            wanted = [
                n
                for n in range(number, min(number + ahead, -(-self.size // BLOCK)))
                if n not in self.cache
            ]
            with ThreadPoolExecutor(AHEAD) as workers:
                self.cache.update(
                    zip(wanted, workers.map(self._fetch, wanted), strict=True)
                )
        return self.cache[number]

    def readinto(self, buffer) -> int:
        if self.at >= self.size:
            return 0
        number, offset = divmod(self.at, BLOCK)
        data = self._block(number)[offset : offset + len(buffer)]
        buffer[: len(data)] = data
        self.at += len(data)
        return len(data)


def slug(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", re.sub(r"^\d+\.\s*", "", name).lower()).strip("-")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("category", help="for example Greetings, Colours or Animals")
    parser.add_argument(
        "signs", nargs="*", help="sign ids such as thank-you; none lists them"
    )
    parser.add_argument("--clips", type=int, default=1, help="videos per sign")
    parser.add_argument(
        "--numbers", type=int, nargs="*", help="only these camera file numbers"
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path(os.environ.get("SILENTBRIDGE_DATA_DIR", "data")),
    )
    args = parser.parse_args()
    with urllib.request.urlopen(RECORD, timeout=60) as response:
        files = json.load(response)["files"]
    target = args.data_dir / "raw/include-videos"
    target.mkdir(parents=True, exist_ok=True)
    counts: dict[str, int] = {}
    for file in sorted(files, key=lambda f: f["key"]):
        if not re.fullmatch(rf"{re.escape(args.category)}_\d+of\d+\.zip", file["key"]):
            continue
        remote = io.BufferedReader(
            RemoteFile(file["links"]["self"], file["size"]), BLOCK
        )
        with zipfile.ZipFile(remote) as archive:
            for info in archive.infolist():
                parts = info.filename.split("/")
                if (
                    info.is_dir()
                    or len(parts) < 2
                    or not parts[-1].lower().endswith(".mov")
                ):
                    continue
                sign = slug(parts[-2])
                number = int((re.search(r"\d+", parts[-1]) or [0])[0])
                if not args.signs:
                    counts[sign] = counts.get(sign, 0) + 1
                    continue
                if sign not in args.signs or counts.get(sign, 0) >= args.clips:
                    continue
                if args.numbers and number not in args.numbers:
                    continue
                path = target / f"{sign}-{number}{Path(parts[-1]).suffix.lower()}"
                partial = path.with_suffix(".part")
                with archive.open(info) as source, open(partial, "wb") as out:
                    shutil.copyfileobj(source, out)
                partial.replace(path)
                counts[sign] = counts.get(sign, 0) + 1
                print(f"{path} ({info.file_size / 1e6:.1f} MB)", flush=True)
    if not args.signs:
        print("\n".join(f"{sign}: {n}" for sign, n in sorted(counts.items())))


if __name__ == "__main__":
    main()
