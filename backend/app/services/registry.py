"""Process-wide access to loaded models. Each loads once, on first use."""

from __future__ import annotations

import logging
from functools import lru_cache
from threading import Lock

import torch
from sqlalchemy.exc import SQLAlchemyError

from app.core.config import get_settings
from app.core.errors import ModelUnavailable
from app.ml.common.model_registry import ModelEntry, ModelRegistry

log = logging.getLogger(__name__)
_lock = Lock()
_loaded: dict[str, tuple[str, object]] = {}


@lru_cache
def get_registry() -> ModelRegistry:
    settings = get_settings()
    torch.set_num_threads(settings.torch_threads)
    return ModelRegistry(settings.models_dir)


def _load(task: str, preference: str, loader) -> tuple[ModelEntry, object]:
    registry = get_registry()
    entry = registry.select(task, preference)
    if entry is None:
        trained = bool(registry.for_task(task))
        raise ModelUnavailable(
            f"The {task} model checkpoint is not installed on this server."
            if trained
            else f"No {task} model has been trained yet."
        )
    with _lock:
        cached = _loaded.get(task)
        if cached is None or cached[0] != entry.sha256:
            _loaded[task] = (entry.sha256, loader(registry.resolve(entry)))
        return entry, _loaded[task][1]


def sign_model():
    from app.ml.sign.inference.recognizer import SignRecognizer

    return _load("sign", get_settings().sign_model, SignRecognizer)


def lip_model():
    from app.ml.lipreading.inference.reader import LipReader

    return _load("lip", get_settings().lip_model, LipReader)


def fusion_model():
    from app.ml.fusion.inference.engine import FusionEngine

    return _load("fusion", "auto", FusionEngine)


def reset() -> None:
    """Forget loaded models. Used by tests."""
    _loaded.clear()
    get_registry.cache_clear()


def sync_registry_to_database() -> None:
    """Best effort: the API still serves predictions when the database is down."""
    from dataclasses import asdict

    from sqlalchemy.orm import Session

    from app.db.database import get_engine
    from app.db.repositories import sync_model_versions

    try:
        with Session(get_engine()) as db:
            sync_model_versions(db, [asdict(e) for e in get_registry().entries()])
    except SQLAlchemyError:
        log.warning("model registry not mirrored; run `alembic upgrade head`")
