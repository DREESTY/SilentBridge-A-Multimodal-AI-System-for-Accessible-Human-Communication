"""Fixtures. Test checkpoints are untrained networks: they exercise plumbing, not accuracy."""

import os
import tempfile
from pathlib import Path

_TMP = Path(tempfile.mkdtemp(prefix="silentbridge-tests-"))
os.environ["SILENTBRIDGE_MODELS_DIR"] = str(_TMP / "models")
# CI sets a PostgreSQL URL here; locally the tests use a throwaway SQLite file.
os.environ["SILENTBRIDGE_DATABASE_URL"] = os.environ.get(
    "TEST_DATABASE_URL", f"sqlite:///{(_TMP / 'test.db').as_posix()}"
)
os.environ["SILENTBRIDGE_RATE_LIMIT_PER_MINUTE"] = "100000"
os.environ["SILENTBRIDGE_MAX_UPLOAD_MB"] = "2"
os.environ["SILENTBRIDGE_MAX_VIDEO_SECONDS"] = "4"

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402
from alembic.config import Config  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

from alembic import command  # noqa: E402
from app.core.config import BACKEND_DIR, get_settings  # noqa: E402
from app.ml.common.checkpoint_manager import save_checkpoint  # noqa: E402
from app.ml.common.model_registry import ModelEntry, ModelRegistry, sha256_file  # noqa: E402
from app.services import registry as model_access  # noqa: E402

CLIENT = {"X-Client-Id": "test-client-0123456789"}


@pytest.fixture(scope="session", autouse=True)
def database():
    config = Config(str(BACKEND_DIR / "alembic.ini"))
    command.upgrade(config, "head")
    yield config


@pytest.fixture
def client():
    from app.main import app

    with TestClient(app, raise_server_exceptions=False) as test_client:
        yield test_client


def signing_clip(frames: int = 40, seed: int = 0, hands: bool = True) -> np.ndarray:
    """A plausible person whose right hand traces an arc."""
    rng = np.random.default_rng(seed)
    points = np.zeros((frames, 75, 2), dtype=np.float32)
    points[:, :33] = [0.5, 0.35]
    points[:, 11], points[:, 12] = [0.62, 0.5], [0.38, 0.5]
    points[:, 13], points[:, 14] = [0.66, 0.7], [0.34, 0.7]
    if hands:
        t = np.linspace(0, np.pi, frames)[:, None]
        shape = rng.uniform(-0.04, 0.04, (21, 2))
        path = np.concatenate([0.4 + 0.1 * np.cos(t), 0.6 - 0.15 * np.sin(t)], axis=1)
        points[:, 54:75] = path[:, None] + shape
    return points


def register(task: str, name: str, payload: dict, **fields) -> None:
    models = ModelRegistry(get_settings().models_dir)
    path = models.models_dir / f"{name}.pt"
    save_checkpoint(path, payload)
    models.register(
        ModelEntry(
            name=name,
            version="0",
            task=task,
            architecture="test",
            dataset="none",
            trained_at="2026-01-01T00:00:00+00:00",
            checkpoint=path.name,
            sha256=sha256_file(path),
            **fields,
        )
    )


@pytest.fixture
def models():
    """Install untrained sign, lip and fusion checkpoints, then remove them."""
    from app.ml.fusion.architectures.models import build_fusion_model
    from app.ml.fusion.training.data import WORDS
    from app.ml.lipreading.architectures.models import build_lip_model
    from app.ml.lipreading.datasets.grid import LEXICON
    from app.ml.lipreading.inference.ctc import TOKENS
    from app.ml.sign.architectures.models import build_sign_model
    from app.ml.sign.preprocessing.features import FEATURES

    model_access.reset()
    names = [{"id": w, "label": w.title(), "category": "Colours"} for w in [*WORDS, "hello"]]
    sign = {"width": 16, "layers": 1}
    register("sign", "t-sign", {
        "kind": "bilstm", "options": sign, "features": FEATURES, "frames": 16, "names": names,
        "temperature": 1.0, "threshold": 0.0,
        "state": build_sign_model("bilstm", FEATURES, 5, **sign).state_dict(),
    }, metrics={"test": {"accuracy": 0.2}})  # fmt: skip
    lip = {"width": 16, "layers": 1}
    register("lip", "t-lip", {
        "kind": "cnn_bilstm", "options": lip, "tokens": TOKENS, "lexicon": sorted(LEXICON),
        "calibration": {"x": [0, 1], "y": [0, 1]},
        "state": build_lip_model("cnn_bilstm", TOKENS, **lip).state_dict(),
    })  # fmt: skip
    entries = {e.task: e for e in ModelRegistry(get_settings().models_dir).entries()}
    options = {"sign_size": 32, "lip_size": 32, "classes": 4, "width": 8, "dropout": 0.0}
    register("fusion", "t-fusion", {
        "chosen": "attention_gate", "words": WORDS, "weights": {"sign": 1.0, "lip": 1.0},
        "options": options,
        "states": {"attention_gate": build_fusion_model("attention_gate", **options).state_dict()},
        "sign_sha256": entries["sign"].sha256, "lip_sha256": entries["lip"].sha256,
    })  # fmt: skip
    yield
    for path in get_settings().models_dir.iterdir():
        if path.is_file():
            path.unlink()
    model_access.reset()


@pytest.fixture
def video(tmp_path):
    """Write a small video of noise; there is no face in it."""

    def write(frames: int = 20, fps: float = 25.0, name: str = "clip.avi") -> Path:
        path = tmp_path / name
        writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), fps, (96, 64))
        rng = np.random.default_rng(0)
        for _ in range(frames):
            writer.write(rng.integers(0, 255, (64, 96, 3), dtype=np.uint8))
        writer.release()
        return path

    return write
