"""Safe handling of uploaded media.

Uploads are streamed to a private temporary directory with a hard size cap,
checked by content signature (not just by name), probed, then always deleted.
"""

from __future__ import annotations

import tempfile
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import cv2
import numpy as np
from fastapi import UploadFile

from app.core.config import Settings
from app.core.errors import InvalidMedia

VIDEO_SUFFIXES = {".mp4", ".mov", ".webm", ".mkv", ".avi", ".mpg", ".mpeg", ".m4v"}
AUDIO_SUFFIXES = {".wav", ".mp3", ".webm", ".ogg", ".m4a", ".mp4", ".flac"}


def sniff(header: bytes) -> str | None:
    """Identify the container from its leading bytes."""
    if header[4:8] == b"ftyp" or header[4:8] in (b"moov", b"mdat", b"wide", b"free"):
        return "mp4"
    if header.startswith(b"\x1a\x45\xdf\xa3"):
        return "matroska"
    if header.startswith(b"RIFF"):
        return {b"AVI ": "avi", b"WAVE": "wav"}.get(header[8:12])
    if header.startswith((b"\x00\x00\x01\xba", b"\x00\x00\x01\xb3")):
        return "mpeg"
    if header.startswith(b"OggS"):
        return "ogg"
    if header.startswith(b"fLaC"):
        return "flac"
    if header.startswith(b"ID3") or (
        len(header) > 1 and header[0] == 0xFF and header[1] & 0xE0 == 0xE0
    ):
        return "mp3"
    return None


VIDEO_KINDS = {"mp4", "matroska", "avi", "mpeg"}
AUDIO_KINDS = {"wav", "mp3", "matroska", "ogg", "mp4", "flac"}


@contextmanager
def stored_upload(upload: UploadFile, settings: Settings, kind: str) -> Iterator[Path]:
    suffix = Path(upload.filename or "").suffix.lower()
    suffixes, kinds = (
        (VIDEO_SUFFIXES, VIDEO_KINDS) if kind == "video" else (AUDIO_SUFFIXES, AUDIO_KINDS)
    )
    if suffix not in suffixes:
        raise InvalidMedia(
            f"Unsupported {kind} type. Use one of: {', '.join(sorted(suffixes))}.",
            415,
            "unsupported_type",
        )
    with tempfile.TemporaryDirectory(prefix="silentbridge-", ignore_cleanup_errors=True) as folder:
        path = Path(folder) / f"upload{suffix}"  # the client's filename is never used
        written = 0
        with path.open("wb") as out:
            while block := upload.file.read(1 << 20):
                written += len(block)
                if written > settings.max_upload_bytes:
                    raise InvalidMedia(
                        f"The file is larger than {settings.max_upload_mb} MB.", 413, "too_large"
                    )
                out.write(block)
        if written == 0:
            raise InvalidMedia("The file is empty.")
        with path.open("rb") as handle:
            if sniff(handle.read(16)) not in kinds:
                raise InvalidMedia(
                    f"The file contents do not look like {kind}.", 415, "unsupported_type"
                )
        yield path


class VideoReader:
    """Iterate RGB frames one at a time, so memory use does not grow with length.

    Browser-recorded WebM files often carry no duration and report a bogus
    frame rate, so frames are counted while decoding and their timestamps are
    used to recover the true rate. ``fps`` is valid once iteration has finished.
    """

    def __init__(self, path: Path, settings: Settings, max_side: int = 720) -> None:
        self.path, self.settings, self.max_side = path, settings, max_side
        self.stamps: list[float] = []
        self.declared = 0.0

    def __iter__(self) -> Iterator[np.ndarray]:
        limit = self.settings.max_video_seconds
        capture = cv2.VideoCapture(str(self.path))
        try:
            if not capture.isOpened():
                raise InvalidMedia("The video could not be opened. It may be damaged.")
            self.declared = capture.get(cv2.CAP_PROP_FPS) or 0.0
            while True:
                ok, frame = capture.read()
                if not ok:
                    break
                self.stamps.append(capture.get(cv2.CAP_PROP_POS_MSEC) / 1000)
                if self.stamps[-1] > limit + 0.5 or len(self.stamps) > limit * 61:
                    raise InvalidMedia(
                        f"The video is longer than {limit:.0f} seconds.", 422, "too_long"
                    )
                scale = self.max_side / max(frame.shape[:2])
                if scale < 1:
                    frame = cv2.resize(
                        frame, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA
                    )
                yield cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        finally:
            capture.release()
        if len(self.stamps) < self.settings.min_video_frames:
            raise InvalidMedia(
                f"The video has {len(self.stamps)} readable frames; at least "
                f"{self.settings.min_video_frames} are needed.",
                422,
                "too_short",
            )

    @property
    def fps(self) -> float:
        return estimate_fps(self.stamps, self.declared)


def estimate_fps(stamps: list[float], declared: float) -> float:
    span = stamps[-1] - stamps[0]
    if span > 0:
        measured = (len(stamps) - 1) / span
        if 4 <= measured <= 121:
            return float(measured)
    return float(declared) if 4 <= declared <= 121 else 25.0
