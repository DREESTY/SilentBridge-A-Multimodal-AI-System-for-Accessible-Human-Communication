"""Honest capability reporting: a module is ready only if its model can load."""

from __future__ import annotations

from app.ml.common.model_registry import ModelRegistry
from app.schemas.common import ModelStatus
from app.services.registry import get_registry
from app.services.speech_service import synthesis_engine, whisper_state

TRAINED = {
    "sign": "Sign recognition",
    "lip": "Lip reading",
    "fusion": "Multimodal fusion",
}


def _trained(registry: ModelRegistry, task: str) -> ModelStatus:
    entries = registry.for_task(task)
    if not entries:
        return ModelStatus(
            task=task,
            label=TRAINED[task],
            state="not_trained",
            detail="No model has been trained yet. See the training instructions.",
        )
    chosen = registry.select(task)
    if chosen is None:
        return ModelStatus(
            task=task,
            label=TRAINED[task],
            state="checkpoint_missing",
            detail="Trained, but the checkpoint file is not installed on this server.",
        )
    return ModelStatus(
        task=task,
        label=TRAINED[task],
        state="ready",
        detail=chosen.dataset,
        model=chosen.name,
        version=chosen.version,
        kind="trained_here",
    )


def model_statuses() -> list[ModelStatus]:
    registry = get_registry()
    statuses = [_trained(registry, task) for task in TRAINED]
    state, detail, name = whisper_state()
    statuses.append(
        ModelStatus(
            task="speech",
            label="Speech recognition",
            state=state,
            detail=detail,
            model=name,
            kind="pretrained",
        )
    )
    engine = synthesis_engine()
    statuses.append(
        ModelStatus(
            task="synthesis",
            label="Server speech output",
            state="ready" if engine else "disabled",
            detail=(
                f"Using {engine}. The app speaks with your browser's voices first."
                if engine
                else "No server voice engine. Your browser's voices are used instead."
            ),
            model=engine,
            kind="pretrained",
        )
    )
    statuses.append(
        ModelStatus(
            task="learning",
            label="Practice feedback",
            state="ready",
            detail="Landmark comparison against reference signs with dynamic time warping.",
            model="dtw-landmark",
            kind="rule_based",
        )
    )
    return statuses
