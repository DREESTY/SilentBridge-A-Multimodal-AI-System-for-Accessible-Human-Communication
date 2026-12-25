"""Read-only views over the model registry. Every number comes from an evaluation run."""

from __future__ import annotations

import json

from app.core.config import BACKEND_DIR
from app.core.errors import AppError
from app.schemas.analytics import (
    CategoryConfusion,
    Comparison,
    ComparisonResponse,
    ComparisonRow,
    MetricsResponse,
    ModelReport,
)
from app.services.learning_service import library
from app.services.registry import get_registry

COLUMNS = {
    "sign": [
        "accuracy",
        "top5_accuracy",
        "macro_precision",
        "macro_recall",
        "macro_f1",
        "latency_ms_p50",
    ],
    "lip": ["wer", "cer", "wer_greedy", "sentence_accuracy", "loss", "latency_ms_p50"],
}
CONFUSION_FILE = BACKEND_DIR / "app/assets/sign_confusion.json"


def _serving_names() -> set[str]:
    registry = get_registry()
    chosen = (registry.select(task) for task in ("sign", "lip", "fusion"))
    return {entry.name for entry in chosen if entry}


def metrics() -> MetricsResponse:
    registry, serving = get_registry(), _serving_names()
    models = [
        ModelReport(
            name=e.name,
            version=e.version,
            task=e.task,
            architecture=e.architecture,
            dataset=e.dataset,
            trained_at=e.trained_at,
            training_seconds=e.training_seconds,
            parameters=e.parameters,
            available=registry.available(e),
            serving=e.name in serving,
            metrics=e.metrics,
            hyperparameters=e.hyperparameters,
            history=e.history,
            notes=e.notes,
        )
        for e in registry.entries()
    ]
    return MetricsResponse(trained=bool(models), models=models, practice=library().evaluation)


def comparison() -> ComparisonResponse:
    serving, out = _serving_names(), []
    for task, columns in COLUMNS.items():
        rows = []
        for entry in get_registry().for_task(task):
            for split, values in entry.metrics.items():
                if not (split.startswith("test") or split == "webcam"):
                    continue
                protocol = {
                    "test_seen": "Known speakers, new sentences",
                    "test_unseen": "New speakers",
                }.get(split) or (
                    "Take-disjoint" if "take-disjoint" in entry.dataset else "Official split"
                )
                if split == "webcam":
                    protocol += ", webcam view"
                rows.append(
                    ComparisonRow(
                        name=entry.name,
                        architecture=entry.architecture,
                        protocol=protocol,
                        serving=entry.name in serving,
                        values={c: values.get(c) for c in columns},
                    )
                )
        if rows:
            rows.sort(key=lambda r: (r.protocol, r.name))
            out.append(Comparison(task=task, metrics=columns, rows=rows))
    return ComparisonResponse(comparisons=out)


def confusion() -> CategoryConfusion:
    if not CONFUSION_FILE.exists():
        raise AppError(404, "not_evaluated", "No confusion matrix has been generated yet.")
    return CategoryConfusion(**json.loads(CONFUSION_FILE.read_text(encoding="utf-8")))
