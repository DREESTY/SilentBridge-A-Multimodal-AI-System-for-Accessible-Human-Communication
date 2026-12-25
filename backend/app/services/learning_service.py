"""Vocabulary, reference signs and practice scoring."""

from __future__ import annotations

import json
from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from app.core.config import BACKEND_DIR
from app.core.errors import AppError, InvalidMedia, ModelUnavailable
from app.ml.sign.evaluation.practice import evaluate, prepare
from app.ml.sign.preprocessing.features import UnusableLandmarks
from app.schemas.learning import EvaluateResponse, ModelOpinion, ReferenceSign, VocabularyItem
from app.schemas.ml import EvaluateRequest
from app.services import registry

ASSETS = BACKEND_DIR / "app/assets"
PASS_SCORE = 70


@dataclass(frozen=True)
class Library:
    signs: list[dict]
    index: dict[str, int]
    points: np.ndarray
    present: np.ndarray
    durations: np.ndarray
    tolerance: dict[str, tuple[float, float]]
    evaluation: dict
    source: str


@lru_cache
def library() -> Library:
    meta = json.loads((ASSETS / "reference_signs.json").read_text(encoding="utf-8"))
    with np.load(ASSETS / "reference_signs.npz", allow_pickle=False) as z:
        return Library(
            meta["signs"],
            {s["id"]: i for i, s in enumerate(meta["signs"])},
            z["points"].astype(np.float32) / 1000,
            z["present"],
            z["durations"],
            {k: tuple(v) for k, v in meta["tolerance"].items()},
            meta["evaluation"],
            meta["source"],
        )


def _find(sign_id: str) -> int:
    index = library().index.get(sign_id)
    if index is None:
        raise AppError(404, "unknown_sign", "That sign is not in the vocabulary.")
    return index


def _item(index: int) -> VocabularyItem:
    lib, sign = library(), library().signs[index]
    hands = int((lib.present[index].mean(0) > 0.35).sum())
    return VocabularyItem(
        **sign, hands=max(hands, 1), duration_seconds=round(float(lib.durations[index]), 2)
    )


def vocabulary(search: str | None, category: str | None) -> list[VocabularyItem]:
    needle = (search or "").strip().lower()
    return [
        _item(i)
        for i, sign in enumerate(library().signs)
        if needle in sign["label"].lower() and category in (None, sign["category"])
    ]


def categories() -> list[str]:
    return sorted({s["category"] for s in library().signs})


def reference(sign_id: str) -> ReferenceSign:
    index, lib = _find(sign_id), library()
    return ReferenceSign(
        sign=_item(index),
        frames=np.round(lib.points[index], 3).reshape(len(lib.points[index]), -1).tolist(),
        hands_present=lib.present[index].tolist(),
        source=lib.source,
    )


def evaluate_attempt(request: EvaluateRequest) -> EvaluateResponse:
    index, lib = _find(request.sign_id), library()
    points = request.points()
    try:
        attempt = prepare(points, request.aspect_ratio)
        result = evaluate(
            attempt,
            (lib.points[index], lib.present[index]),
            lib.tolerance,
            request.duration_seconds,
            float(lib.durations[index]),
        )
    except UnusableLandmarks as exc:
        raise InvalidMedia(
            f"{exc} Keep your upper body and hands in frame.", 422, "no_hands"
        ) from exc

    score, feedback = result.score, result.feedback
    opinion = _model_opinion(points, request)
    # Geometry alone lets some wrong signs through, so a confident classifier
    # that reads a different sign caps the score.
    if opinion and opinion.confident and not opinion.agrees:
        score = min(score, 55.0)
        feedback = [f"This looked more like “{opinion.top_label}”.", *feedback]
    item = _item(index)
    return EvaluateResponse(
        sign_id=request.sign_id,
        score=score,
        passed=score >= PASS_SCORE,
        components=result.components,
        feedback=feedback,
        mirrored=result.mirrored,
        reliable=item.evaluable,
        model_opinion=opinion,
    )


def _model_opinion(points: np.ndarray, request: EvaluateRequest) -> ModelOpinion | None:
    try:
        _, model = registry.sign_model()
        probs = model.predict(points, request.aspect_ratio).probs
    except (ModelUnavailable, UnusableLandmarks):
        return None
    top = model.top(probs, 5)
    return ModelOpinion(
        top_label=top[0]["label"],
        confidence=top[0]["confidence"],
        agrees=request.sign_id in [t["id"] for t in top[:3]],
        confident=top[0]["confidence"] >= model.threshold,
    )
