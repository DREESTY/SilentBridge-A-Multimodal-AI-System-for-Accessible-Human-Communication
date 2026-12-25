"""Silent video to text."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from app.ml.common.checkpoint_manager import load_checkpoint
from app.ml.lipreading.architectures.models import build_lip_model
from app.ml.lipreading.inference.ctc import beam_decode, path_confidence
from app.ml.lipreading.preprocessing.mouth import to_input


@dataclass
class LipPrediction:
    text: str
    confidence: float
    log_probs: np.ndarray  # (T, tokens)
    states: np.ndarray  # (T, width) encoder output, used by fusion


class LipReader:
    def __init__(self, checkpoint: Path) -> None:
        saved = load_checkpoint(checkpoint)
        self.model = build_lip_model(saved["kind"], saved["tokens"], **saved["options"])
        self.model.load_state_dict(saved["state"])
        self.model.eval()
        self.lexicon = frozenset(saved["lexicon"])
        self.calibration = saved["calibration"]

    def encode(self, crops: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        x = torch.from_numpy(to_input(crops))[None]
        with torch.inference_mode():
            states = self.model.embed(x)
            log_probs = self.model.head(states).log_softmax(-1)
        return log_probs[0].numpy(), states[0].numpy()

    def calibrated(self, raw: float) -> float:
        """Map path confidence to the word accuracy it had on validation clips."""
        return float(np.interp(raw, self.calibration["x"], self.calibration["y"]))

    def predict(self, crops: np.ndarray) -> LipPrediction:
        log_probs, states = self.encode(crops)
        text = beam_decode(log_probs, lexicon=self.lexicon)
        return LipPrediction(text, self.calibrated(path_confidence(log_probs)), log_probs, states)
