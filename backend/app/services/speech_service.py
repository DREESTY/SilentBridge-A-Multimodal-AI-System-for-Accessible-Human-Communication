"""Speech recognition (Whisper) and optional server-side speech synthesis.

Deliberately separate from lip reading: nothing here is reachable from that path.
"""

from __future__ import annotations

import math
import shutil
import subprocess
import sys
import tempfile
import time
from functools import lru_cache
from importlib.util import find_spec
from pathlib import Path
from threading import Lock

import numpy as np

from app.core.config import get_settings
from app.core.errors import AppError, InvalidMedia, ModelUnavailable
from app.schemas.ml import SpeechResponse

_lock = Lock()
SAMPLE_RATE = 16000


def whisper_state() -> tuple[str, str, str | None]:
    settings = get_settings()
    if not settings.whisper_enabled:
        return "disabled", "Speech recognition is turned off on this server.", None
    if find_spec("faster_whisper") is None:
        return "disabled", "The faster-whisper package is not installed.", None
    name = f"whisper-{settings.whisper_model}"
    return "ready", "OpenAI Whisper weights, downloaded on first use.", name


@lru_cache(maxsize=1)
def _whisper():
    from faster_whisper import WhisperModel

    settings = get_settings()
    return WhisperModel(
        settings.whisper_model,
        device="cpu",
        compute_type="int8",
        cpu_threads=settings.torch_threads,
        download_root=str(settings.models_dir / "whisper"),
    )


def decode_audio(path: Path) -> np.ndarray:
    """Mono float samples at 16 kHz.

    faster-whisper ships its own version of this, but it breaks with recent PyAV.
    """
    import av

    resampler = av.AudioResampler(format="s16", layout="mono", rate=SAMPLE_RATE)
    parts = []
    try:
        with av.open(str(path)) as container:
            if not container.streams.audio:
                raise InvalidMedia("The recording has no readable audio.")
            for frame in container.decode(audio=0):
                frame.pts = None
                parts += [f.to_ndarray().ravel() for f in resampler.resample(frame)]
            parts += [f.to_ndarray().ravel() for f in resampler.resample(None)]
    except av.error.FFmpegError as exc:
        raise InvalidMedia("The recording has no readable audio.") from exc
    if not parts:
        raise InvalidMedia("The recording has no readable audio.")
    return np.concatenate(parts).astype(np.float32) / 32768


def transcribe(path: Path, language: str | None) -> SpeechResponse:
    state, detail, name = whisper_state()
    if state != "ready":
        raise ModelUnavailable(detail)

    began = time.perf_counter()
    audio = decode_audio(path)
    duration = len(audio) / SAMPLE_RATE
    limit = get_settings().max_audio_seconds
    if duration > limit:
        raise InvalidMedia(f"The recording is longer than {limit:.0f} seconds.", 422, "too_long")
    if duration < 0.2:
        raise InvalidMedia("The recording is too short.", 422, "too_short")
    with _lock:
        try:
            model = _whisper()
        except Exception as exc:
            raise ModelUnavailable("The speech model could not be downloaded or loaded.") from exc
        segments, info = model.transcribe(
            audio, language=language, vad_filter=True, beam_size=3, condition_on_previous_text=False
        )
        found = list(segments)
    weights = [max(s.end - s.start, 0.01) for s in found]
    score = sum(s.avg_logprob * w for s, w in zip(found, weights, strict=True))
    return SpeechResponse(
        text=" ".join(s.text.strip() for s in found),
        language=info.language,
        language_confidence=round(info.language_probability, 3),
        confidence=round(math.exp(score / sum(weights)), 3) if found else 0.0,
        duration_seconds=round(duration, 2),
        model=name or "",
        processing_ms=round((time.perf_counter() - began) * 1000, 1),
    )


@lru_cache
def synthesis_engine() -> str | None:
    if shutil.which("espeak-ng"):
        return "espeak-ng"
    if sys.platform == "win32" and find_spec("pyttsx3"):
        return "windows-sapi"
    return None


_SAPI = """
import sys, pyttsx3
engine = pyttsx3.init()
engine.setProperty("rate", int(sys.argv[2]))
engine.save_to_file(sys.stdin.buffer.read().decode("utf-8"), sys.argv[1])
engine.runAndWait()
"""


def synthesize(text: str, rate: float, language: str) -> bytes:
    """WAV bytes. Text goes through stdin, so it can never become an argument."""
    engine = synthesis_engine()
    if engine is None:
        raise ModelUnavailable("This server has no voice engine. Use your browser's voices.")
    words_per_minute = str(round(175 * rate))
    with tempfile.TemporaryDirectory(prefix="silentbridge-") as folder:
        out = Path(folder) / "speech.wav"
        command = (
            ["espeak-ng", "-v", language, "-s", words_per_minute, "-w", str(out), "--stdin"]
            if engine == "espeak-ng"
            else [sys.executable, "-c", _SAPI, str(out), words_per_minute]
        )
        try:
            subprocess.run(
                command, input=text.encode(), check=True, capture_output=True, timeout=30
            )
            return out.read_bytes()
        except (subprocess.SubprocessError, OSError) as exc:
            raise AppError(502, "synthesis_failed", "Speech could not be generated.") from exc
