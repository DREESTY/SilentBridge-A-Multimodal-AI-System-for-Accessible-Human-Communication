"""Run each supplied modality, then fuse. One failing modality never sinks the rest."""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from app.core.config import Settings
from app.core.errors import AppError, ModelUnavailable
from app.ml.fusion.inference.engine import FusionEngine, words_in
from app.ml.fusion.inference.pooling import Evidence
from app.ml.fusion.training.data import WORDS, lip_evidence
from app.ml.lipreading.datasets.grid import LEXICON
from app.schemas.ml import LandmarkClip
from app.schemas.multimodal import FusedCandidate, ModalityReading, MultimodalResponse
from app.services import lipreading_service, registry, sign_service, speech_service

log = logging.getLogger(__name__)
ACCEPT = 0.5
NAMES = {"sign": "sign", "lip": "lip reading", "speech": "speech"}


@dataclass
class Reading:
    view: ModalityReading
    evidence: Evidence | None = None
    shared: tuple[np.ndarray, np.ndarray] | None = None
    sha256: str = ""


def _empty(modality: str, status: str, detail: str) -> Reading:
    return Reading(ModalityReading(modality=modality, status=status, detail=detail))


def _guard(modality: str, provided: bool, run) -> Reading:
    if not provided:
        return _empty(modality, "not_provided", "Not used in this message.")
    try:
        return run()
    except ModelUnavailable as exc:
        return _empty(modality, "unavailable", exc.message)
    except AppError as exc:
        return _empty(modality, "failed", exc.message)
    except Exception:
        log.exception("%s failed", modality)
        return _empty(modality, "failed", "This input could not be processed.")


def _sign(clip: LandmarkClip) -> Reading:
    entry, model = registry.sign_model()
    response, result = sign_service.predict_points(clip.points(), clip.aspect_ratio)
    ids = [n["id"] for n in model.names]
    logits = result.logits[[ids.index(w) for w in WORDS]] / model.temperature
    scores = logits - np.logaddexp.reduce(logits)
    top = {c.id: c.confidence for c in response.candidates}
    return Reading(
        ModalityReading(
            modality="sign",
            status="used" if response.recognised else "low_confidence",
            text=response.candidates[0].label,
            confidence=response.confidence,
            detail=response.message,
        ),
        Evidence("sign", top, frozenset(ids), response.confidence, response.recognised),
        (result.embedding, scores),
        entry.sha256,
    )


def _lip(path: Path, settings: Settings, labels: dict[str, str]) -> Reading:
    entry, reader = registry.lip_model()
    _, crops, quality = lipreading_service.read_mouth(path, settings)
    result = reader.predict(crops)
    reliable = lipreading_service.is_reliable(result, quality)
    spoken = words_in(result.text, labels)
    share = result.confidence / max(len(spoken), 1)
    scores = {w: share for w in spoken} or (
        {f"text:{result.text}": result.confidence} if result.text else {}
    )
    shared = lip_evidence(reader, crops) if len(crops) <= 40 else None
    return Reading(
        ModalityReading(
            modality="lip",
            status="used" if reliable else "low_confidence",
            text=result.text or None,
            confidence=round(result.confidence, 3),
            detail=" ".join(quality.warnings) or "Read from lip movement only.",
        ),
        Evidence("lip", scores, frozenset(LEXICON), result.confidence, reliable),
        shared,
        entry.sha256,
    )


def _speech(path: Path, labels: dict[str, str]) -> Reading:
    result = speech_service.transcribe(path, "en")
    if not result.text:
        return _empty("speech", "failed", "No speech was heard.")
    spoken = words_in(result.text, labels)
    scores = (
        {w: result.confidence / len(spoken) for w in spoken}
        if spoken
        else {f"text:{result.text}": result.confidence}
    )
    reliable = result.confidence >= 0.5
    return Reading(
        ModalityReading(
            modality="speech",
            status="used" if reliable else "low_confidence",
            text=result.text,
            confidence=result.confidence,
            detail=f"Transcribed by {result.model}.",
        ),
        Evidence("speech", scores, None, result.confidence, reliable),
    )


def fuse(
    clip: LandmarkClip | None, lip_path: Path | None, audio_path: Path | None, settings: Settings
) -> MultimodalResponse:
    began = time.perf_counter()
    from app.services.learning_service import library

    labels = {s["id"]: s["label"] for s in library().signs}
    readings = {
        "sign": _guard("sign", clip is not None, lambda: _sign(clip)),
        "lip": _guard("lip", lip_path is not None, lambda: _lip(lip_path, settings, labels)),
        "speech": _guard("speech", audio_path is not None, lambda: _speech(audio_path, labels)),
    }
    try:
        engine = registry.fusion_model()[1]
    except ModelUnavailable:
        engine = FusionEngine()  # calibrated pooling needs no trained weights

    sign, lip = readings["sign"], readings["lip"]
    evidence = [r.evidence for r in readings.values() if r.evidence]
    pair_applies = (
        sign.shared is not None
        and lip.shared is not None
        and engine.supports(sign.sha256, lip.sha256)
        and max(sign.evidence.scores, key=sign.evidence.scores.get) in WORDS
    )
    if pair_applies:
        paired = engine.shared_word(sign.shared, lip.shared)
        output = paired
        if readings["speech"].evidence:
            strength = max(sign.evidence.confidence, lip.evidence.confidence)
            joint = Evidence(
                "sign", {w: p * strength for w, p in paired.ranking}, None, strength, True
            )
            output = engine.open_words([joint, readings["speech"].evidence])
            share = output.contributions.pop("sign", 0.0)
            for name, part in paired.contributions.items():
                output.contributions[name] = round(share * part, 4)
            output.conflict |= paired.conflict
    else:
        output = engine.open_words(evidence)

    for name, reading in readings.items():
        reading.view.contribution = output.contributions.get(name, 0.0)
    candidates = [
        FusedCandidate(
            id=word, label=labels.get(word, word.removeprefix("text:")), confidence=round(p, 4)
        )
        for word, p in output.ranking[:5]
    ]
    best = candidates[0] if candidates else None
    recognised = best is not None and best.confidence >= ACCEPT and _supported(best.id, evidence)
    return MultimodalResponse(
        text=best.label if recognised else None,
        confidence=best.confidence if best else 0.0,
        recognised=recognised,
        conflict=output.conflict,
        method=output.method,
        message=_message(readings, recognised, output.conflict),
        candidates=candidates,
        modalities=[r.view for r in readings.values()],
        processing_ms=round((time.perf_counter() - began) * 1000, 1),
    )


def _supported(word: str, evidence: list[Evidence]) -> bool:
    """Whether one reliable input, or two that agree, point at the winning word.

    Pooling can lift a lone weak guess over the acceptance line. That is no evidence.
    """
    backing = [e for e in evidence if e.scores and max(e.scores, key=e.scores.get) == word]
    return len(backing) >= 2 or any(e.reliable for e in backing)


def _message(readings: dict[str, Reading], recognised: bool, conflict: bool) -> str:
    used = [NAMES[k] for k, r in readings.items() if r.view.contribution > 0.02]
    if not any(r.evidence for r in readings.values()):
        return "None of the inputs could be read. See the notes under each one."
    if not recognised:
        return "The inputs are not clear enough to settle on a message."
    source = " and ".join(used) or "the available input"
    if conflict:
        return f"The inputs disagree. This is the best-supported reading, based on {source}."
    if len(used) > 1:
        return f"Supported by {source}."
    return f"Based on {source} alone."
