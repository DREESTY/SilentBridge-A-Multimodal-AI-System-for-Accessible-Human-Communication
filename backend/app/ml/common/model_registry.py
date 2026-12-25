"""File-backed model registry.

``registry.json`` is committed and holds metadata, metrics and the SHA-256 of
each checkpoint. Checkpoints themselves stay out of git. A model is *available*
only when its file is on disk and matches the recorded hash, so a tampered or
stale file is never deserialised.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while block := handle.read(1 << 20):
            digest.update(block)
    return digest.hexdigest()


@dataclass
class ModelEntry:
    name: str
    version: str
    task: str
    architecture: str
    dataset: str
    trained_at: str
    checkpoint: str
    sha256: str
    metrics: dict[str, dict] = field(default_factory=dict)
    hyperparameters: dict = field(default_factory=dict)
    history: list[dict] = field(default_factory=list)
    training_seconds: float | None = None
    parameters: int | None = None
    serving: bool = False
    notes: str = ""


class ModelRegistry:
    def __init__(self, models_dir: Path) -> None:
        self.models_dir = Path(models_dir)
        self.path = self.models_dir / "registry.json"
        self._verified: dict[str, tuple[float, int, bool]] = {}

    def entries(self) -> list[ModelEntry]:
        if not self.path.exists():
            return []
        raw = json.loads(self.path.read_text(encoding="utf-8"))
        return [ModelEntry(**item) for item in raw["models"]]

    def for_task(self, task: str) -> list[ModelEntry]:
        return [e for e in self.entries() if e.task == task]

    def get(self, name: str) -> ModelEntry | None:
        return next((e for e in self.entries() if e.name == name), None)

    def register(self, entry: ModelEntry) -> None:
        """Insert or replace by name."""
        kept = [e for e in self.entries() if e.name != entry.name]
        self._write([*kept, entry])

    def set_serving(self, task: str, name: str) -> None:
        entries = self.entries()
        if not any(e.task == task and e.name == name for e in entries):
            raise KeyError(f"{name} is not registered for {task}")
        for entry in entries:
            if entry.task == task:
                entry.serving = entry.name == name
        self._write(entries)

    def _write(self, entries: list[ModelEntry]) -> None:
        self.models_dir.mkdir(parents=True, exist_ok=True)
        entries.sort(key=lambda e: (e.task, e.name))
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(
            json.dumps({"models": [asdict(e) for e in entries]}, indent=1) + "\n",
            encoding="utf-8",
            newline="\n",
        )
        tmp.replace(self.path)

    def resolve(self, entry: ModelEntry) -> Path:
        path = (self.models_dir / entry.checkpoint).resolve()
        if not path.is_relative_to(self.models_dir.resolve()):
            raise ValueError("checkpoint path escapes the models directory")
        return path

    def available(self, entry: ModelEntry) -> bool:
        path = self.resolve(entry)
        if not path.is_file():
            return False
        stat = path.stat()
        cached = self._verified.get(entry.sha256)
        if cached and cached[:2] == (stat.st_mtime, stat.st_size):
            return cached[2]
        valid = sha256_file(path) == entry.sha256
        self._verified[entry.sha256] = (stat.st_mtime, stat.st_size, valid)
        return valid

    def select(self, task: str, preference: str = "auto") -> ModelEntry | None:
        """The preferred available model: explicit name, else serving flag, else any."""
        ready = [e for e in self.for_task(task) if self.available(e)]
        if preference != "auto":
            return next((e for e in ready if e.name == preference), None)
        return next((e for e in ready if e.serving), ready[0] if ready else None)
