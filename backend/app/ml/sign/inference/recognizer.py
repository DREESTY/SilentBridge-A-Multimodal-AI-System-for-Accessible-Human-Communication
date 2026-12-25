"""Isolated-sign prediction and the live streaming decoder."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from threading import Lock

import numpy as np
import torch

from app.ml.common.calibration import softmax
from app.ml.common.checkpoint_manager import load_checkpoint
from app.ml.sign.architectures.models import build_sign_model
from app.ml.sign.preprocessing.features import (
    LEFT_HAND,
    LEFT_SHOULDER,
    RIGHT_HAND,
    UnusableLandmarks,
    clip_to_features,
)


@dataclass
class SignPrediction:
    probs: np.ndarray
    embedding: np.ndarray
    logits: np.ndarray

    @property
    def index(self) -> int:
        return int(self.probs.argmax())

    @property
    def confidence(self) -> float:
        return float(self.probs.max())


class SignRecognizer:
    """A loaded checkpoint. Inference is stateless and safe to share across threads."""

    def __init__(self, checkpoint: Path) -> None:
        saved = load_checkpoint(checkpoint)
        self.names: list[dict] = saved["names"]
        self.frames: int = saved["frames"]
        self.temperature: float = saved["temperature"]
        self.threshold: float = saved["threshold"]
        self.model = build_sign_model(
            saved["kind"], saved["features"], len(self.names), **saved["options"]
        )
        self.model.load_state_dict(saved["state"])
        self.model.eval()

    def predict(self, points: np.ndarray, aspect: float) -> SignPrediction:
        x = torch.from_numpy(clip_to_features(points, aspect, self.frames))[None]
        with torch.inference_mode():
            embedding = self.model.embed(x)
            logits = self.model.head(embedding)[0].numpy()
        return SignPrediction(softmax(logits, self.temperature), embedding[0].numpy(), logits)

    def top(self, probs: np.ndarray, k: int = 5) -> list[dict]:
        return [
            {**self.names[i], "confidence": round(float(probs[i]), 4)}
            for i in np.argsort(-probs)[:k]
        ]


@dataclass
class StreamConfig:
    min_seconds: float = 0.5  # shortest movement that can be a sign
    max_seconds: float = 4.0  # sliding-window length
    end_seconds: float = 0.35  # hands gone for this long ends the sign
    stride_seconds: float = 0.2  # time between model runs
    smoothing: float = 0.5  # weight of the newest prediction
    stable_runs: int = 5  # agreeing runs that commit while hands stay up
    repeat_seconds: float = 1.5  # suppress the same sign committed twice


@dataclass
class StreamUpdate:
    state: str  # no_person | waiting | signing | recognised | uncertain
    live: list[dict] = field(default_factory=list)
    committed: dict | None = None


class StreamDecoder:
    """Turns a landmark stream into discrete signs.

    Hand visibility opens and closes a segment. Inside one, the model runs on a
    sliding window and its probabilities are smoothed. A sign is committed when
    the hands drop, or earlier if several consecutive runs agree. Anything below
    the calibrated threshold is reported as uncertain, never as a word.
    """

    def __init__(self, recognizer: SignRecognizer, config: StreamConfig | None = None) -> None:
        self.recognizer, self.config = recognizer, config or StreamConfig()
        self.frames: deque[tuple[float, np.ndarray]] = deque()
        self.last_time = -np.inf
        self.last_commit: tuple[str, float] = ("", -np.inf)
        self._clear()

    def _clear(self) -> None:
        self.frames.clear()
        self.last_active = -np.inf
        self.last_run = -np.inf
        self.smoothed: np.ndarray | None = None
        self.streak: tuple[int, int] = (-1, 0)

    def push(self, times: list[float], points: np.ndarray, aspect: float) -> StreamUpdate:
        """Feed frames in time order. ``times`` are seconds on the client's clock."""
        update = StreamUpdate("waiting")
        for time, frame in zip(times, points, strict=True):
            if time <= self.last_time:
                continue
            if time - self.last_time > 2.0:
                self._clear()  # the tab was paused; old context is meaningless
            self.last_time = time
            step = self._step(time, frame, aspect)
            if update.committed is None or step.committed is not None:
                update = step
        return update

    def _step(self, time: float, frame: np.ndarray, aspect: float) -> StreamUpdate:
        cfg = self.config
        hands = bool(np.any(frame[LEFT_HAND]) or np.any(frame[RIGHT_HAND]))
        if hands:
            self.last_active = time
        if not self.frames and not hands:
            return StreamUpdate("waiting" if np.any(frame[LEFT_SHOULDER]) else "no_person")
        self.frames.append((time, frame))
        while time - self.frames[0][0] > cfg.max_seconds:
            self.frames.popleft()

        active_for = self.last_active - self.frames[0][0]
        if time - self.last_active >= cfg.end_seconds:
            update = StreamUpdate("waiting")
            if active_for >= cfg.min_seconds and (found := self._run(aspect)) is not None:
                probs = found if self.smoothed is None else 0.6 * found + 0.4 * self.smoothed
                update = self._decide(probs, time)
            self._clear()
            return update

        if active_for < cfg.min_seconds or time - self.last_run < cfg.stride_seconds:
            return StreamUpdate("signing", self._live())
        self.last_run = time
        found = self._run(aspect)
        if found is None:
            return StreamUpdate("signing", self._live())
        self.smoothed = (
            found
            if self.smoothed is None
            else cfg.smoothing * found + (1 - cfg.smoothing) * self.smoothed
        )
        best = int(self.smoothed.argmax())
        agreeing = self.streak[1] + 1 if self.streak[0] == best else 1
        self.streak = (best, agreeing)
        if agreeing >= cfg.stable_runs and self.smoothed[best] >= self.recognizer.threshold:
            update = self._decide(self.smoothed, time)
            self._clear()
            return update
        return StreamUpdate("signing", self._live())

    def _live(self) -> list[dict]:
        return [] if self.smoothed is None else self.recognizer.top(self.smoothed, 3)

    def _run(self, aspect: float) -> np.ndarray | None:
        times = np.array([t for t, _ in self.frames])
        stack = np.stack([f for _, f in self.frames])
        # Pick frames evenly in time so an uneven camera rate does not warp the motion.
        even = np.linspace(times[0], times[-1], len(times))
        index = np.abs(times[None] - even[:, None]).argmin(1)
        try:
            return self.recognizer.predict(stack[index], aspect).probs
        except UnusableLandmarks:
            return None

    def _decide(self, probs: np.ndarray, time: float) -> StreamUpdate:
        top = self.recognizer.top(probs, 3)
        if top[0]["confidence"] < self.recognizer.threshold:
            return StreamUpdate("uncertain", top)
        label, when = self.last_commit
        self.last_commit = (top[0]["id"], time)
        if label == top[0]["id"] and time - when < self.config.repeat_seconds:
            return StreamUpdate("signing", top)
        return StreamUpdate("recognised", top, top[0])


class SessionStore:
    """Live decoders by session id, bounded in number and age. Nothing is persisted."""

    def __init__(self, limit: int = 200, idle_seconds: float = 120.0) -> None:
        self.limit, self.idle = limit, idle_seconds
        self._items: dict[str, tuple[float, StreamDecoder, Lock]] = {}
        self._lock = Lock()

    def get(self, key: str, now: float, make) -> tuple[StreamDecoder, Lock]:
        with self._lock:
            self._items = {k: v for k, v in self._items.items() if now - v[0] < self.idle}
            if key in self._items:
                _, decoder, lock = self._items[key]
            else:
                if len(self._items) >= self.limit:
                    del self._items[min(self._items, key=lambda k: self._items[k][0])]
                decoder, lock = make(), Lock()
            self._items[key] = (now, decoder, lock)
            return decoder, lock

    def drop(self, key: str) -> None:
        with self._lock:
            self._items.pop(key, None)
