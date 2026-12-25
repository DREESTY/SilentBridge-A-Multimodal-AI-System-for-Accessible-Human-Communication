from __future__ import annotations

import base64
import time
from pathlib import Path

import cv2
import numpy as np

from app.core.config import Settings
from app.core.errors import InvalidMedia
from app.ml.lipreading.inference.reader import LipPrediction
from app.ml.lipreading.preprocessing.mouth import (
    MouthClip,
    MouthExtractor,
    NoFace,
    resample_frames,
)
from app.schemas.ml import LipPredictResponse, LipQuality
from app.services import registry
from app.services.media import VideoReader

RELIABLE = 0.7
STILL_LIPS = 0.02
DOMAIN = (
    "Trained on the GRID corpus: six-word English commands from a 51-word vocabulary, such as "
    "“place blue at F nine now”. It cannot read unrestricted speech."
)


def read_mouth(path: Path, settings: Settings) -> tuple[MouthClip, np.ndarray, LipQuality]:
    """Crop the mouth from a video. Any audio track is ignored by the decoder."""
    video = VideoReader(path, settings)
    try:
        with MouthExtractor() as extractor:
            clip = extractor.extract(video)
    except NoFace as exc:
        raise InvalidMedia(str(exc), 422, "no_face") from exc
    fps = video.fps
    movement = float(np.std(clip.openness))
    warnings = []
    if clip.face_ratio < 0.9:
        warnings.append("Your face left the frame for part of the video.")
    if movement < STILL_LIPS:
        warnings.append("Very little lip movement was seen.")
    if fps < 20:
        warnings.append("The frame rate is low, which hides quick lip shapes.")
    if clip.frames.mean() < 55:
        warnings.append("The video is dark. Face a light source.")
    quality = LipQuality(
        frames=len(clip.frames),
        fps=round(fps, 1),
        duration_seconds=round(len(clip.frames) / fps, 2),
        face_visible=round(clip.face_ratio, 3),
        lip_movement=round(movement, 4),
        warnings=warnings,
    )
    return clip, resample_frames(clip.frames, fps), quality


def previews(crops: np.ndarray, count: int = 8) -> list[str]:
    out = []
    for i in np.linspace(0, len(crops) - 1, count).astype(int):
        ok, encoded = cv2.imencode(".png", crops[i])
        if ok:
            out.append("data:image/png;base64," + base64.b64encode(encoded.tobytes()).decode())
    return out


def is_reliable(prediction: LipPrediction, quality: LipQuality) -> bool:
    return (
        bool(prediction.text)
        and prediction.confidence >= RELIABLE
        and quality.lip_movement >= STILL_LIPS
    )


def predict(path: Path, settings: Settings) -> LipPredictResponse:
    began = time.perf_counter()
    entry, reader = registry.lip_model()
    _, crops, quality = read_mouth(path, settings)
    result = reader.predict(crops)
    reliable = is_reliable(result, quality)
    if not result.text:
        message = "No words could be read from this video."
    elif reliable:
        message = "Likely transcription. Check it before relying on it."
    else:
        message = "Low confidence. Treat this as a guess."
    return LipPredictResponse(
        text=result.text,
        confidence=round(result.confidence, 3),
        reliable=reliable,
        message=message,
        quality=quality,
        mouth_preview=previews(crops),
        model=entry.name,
        domain=DOMAIN,
        processing_ms=round((time.perf_counter() - began) * 1000, 1),
    )
