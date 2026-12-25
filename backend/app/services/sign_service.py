from __future__ import annotations

import time

import numpy as np

from app.core.errors import InvalidMedia
from app.ml.sign.inference.recognizer import SessionStore, StreamDecoder
from app.ml.sign.preprocessing.features import UnusableLandmarks
from app.schemas.ml import (
    SignPredictRequest,
    SignPredictResponse,
    SignStreamRequest,
    SignStreamResponse,
)
from app.services import registry

sessions = SessionStore()

MESSAGES = {
    "no_person": "Step into view so your shoulders and hands are visible.",
    "waiting": "Ready. Raise your hands and sign one word.",
    "signing": "Reading your sign...",
    "recognised": "Sign recognised.",
    "uncertain": "Not sure about that one. Try again, a little slower and fully in frame.",
}


def predict_points(points: np.ndarray, aspect: float) -> tuple[SignPredictResponse, object]:
    began = time.perf_counter()
    entry, model = registry.sign_model()
    try:
        result = model.predict(points, aspect)
    except UnusableLandmarks as exc:
        raise InvalidMedia(
            f"{exc} Keep your upper body and hands in frame.", 422, "no_hands"
        ) from exc
    candidates = model.top(result.probs)
    recognised = result.confidence >= model.threshold
    response = SignPredictResponse(
        recognised=recognised,
        text=candidates[0]["label"] if recognised else None,
        message=MESSAGES["recognised" if recognised else "uncertain"],
        confidence=candidates[0]["confidence"],
        threshold=round(model.threshold, 4),
        candidates=candidates,
        model=entry.name,
        processing_ms=round((time.perf_counter() - began) * 1000, 1),
    )
    return response, result


def predict(request: SignPredictRequest) -> SignPredictResponse:
    return predict_points(request.points(), request.aspect_ratio)[0]


def stream(request: SignStreamRequest, client: str) -> SignStreamResponse:
    entry, model = registry.sign_model()
    key = f"{client}:{request.session_id}"  # one client cannot read another's session
    if request.reset:
        sessions.drop(key)
    decoder, lock = sessions.get(key, time.monotonic(), lambda: StreamDecoder(model))
    with lock:
        update = decoder.push(request.times, request.points(), request.aspect_ratio)
    return SignStreamResponse(
        state=update.state,
        message=MESSAGES[update.state],
        live=update.live,
        committed=update.committed,
        threshold=round(model.threshold, 4),
        model=entry.name,
    )
