"""Runtime fusion of whatever modalities a request actually contains."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from app.ml.common.checkpoint_manager import load_checkpoint
from app.ml.fusion.architectures.models import build_fusion_model
from app.ml.fusion.inference.pooling import Evidence, pool

DEFAULT_WEIGHTS = {"sign": 1.0, "lip": 0.6, "speech": 1.0}


@dataclass
class FusionOutput:
    ranking: list[tuple[str, float]]
    contributions: dict[str, float]
    conflict: bool
    method: str


def _plain(text: str) -> str:
    return " ".join(re.sub(r"[^a-z0-9]+", " ", text.lower()).split())


def words_in(text: str, labels: dict[str, str]) -> list[str]:
    """Sign ids whose label occurs in a transcript, longest labels first."""
    clean = f" {_plain(text)} "
    found = []
    for sign_id, label in sorted(labels.items(), key=lambda kv: -len(kv[1])):
        phrase = _plain(label)
        if phrase and f" {phrase} " in clean:
            found.append(sign_id)
            clean = clean.replace(f" {phrase} ", " | ")
    return found


class FusionEngine:
    """Decision-level pooling for any words, plus the trained model where it applies.

    The trained strategy only knows the words shared by both training sets, so it
    is used when a sign and a lip clip are both present and the sign model already
    points at one of those words. Everything else uses calibrated pooling.
    """

    def __init__(self, checkpoint: Path | None = None) -> None:
        self.weights = dict(DEFAULT_WEIGHTS)
        self.words: list[str] = []
        self.model = None
        self.chosen = "decision_weighted"
        self.shared_weights = {"sign": 1.0, "lip": 1.0}
        self.encoders: tuple[str, str] | None = None
        if checkpoint is not None:
            saved = load_checkpoint(checkpoint)
            self.words, self.chosen = saved["words"], saved["chosen"]
            self.shared_weights = saved["weights"]
            self.encoders = (saved["sign_sha256"], saved["lip_sha256"])
            if self.chosen in saved["states"]:
                self.model = build_fusion_model(self.chosen, **saved["options"])
                self.model.load_state_dict(saved["states"][self.chosen])
                self.model.eval()

    def supports(self, sign_sha256: str, lip_sha256: str) -> bool:
        """Learned fusion is only valid for the exact encoders it was trained on."""
        return self.encoders == (sign_sha256, lip_sha256)

    def shared_word(self, sign, lip) -> FusionOutput:
        """Trained fusion. Arguments are ``(embedding, log-scores over words)``."""
        sign_scores, lip_scores = np.asarray(sign[1]), np.asarray(lip[1])
        if self.model is not None:
            batch = {
                "sign": torch.from_numpy(np.asarray(sign[0]))[None].float(),
                "sign_scores": torch.from_numpy(sign_scores)[None].float(),
                "lip": torch.from_numpy(np.asarray(lip[0]))[None].float(),
                "lip_scores": torch.from_numpy(lip_scores)[None].float(),
                "mask": torch.ones(1, 2, dtype=torch.bool),
            }
            with torch.inference_mode():
                logits, share = self.model(batch)
            probs, shares = logits.softmax(1)[0].numpy(), share[0].tolist()
        else:
            tuned = self.chosen != "decision_equal"
            ws = self.shared_weights["sign"] if tuned else 1.0
            wl = self.shared_weights["lip"] if tuned else 1.0
            total = ws * sign_scores + wl * lip_scores
            probs = np.exp(total - total.max())
            probs = probs / probs.sum()
            best = int(probs.argmax())
            lift = [
                max(0.0, float(w * (s[best] - s.mean())))
                for w, s in ((ws, sign_scores), (wl, lip_scores))
            ]
            shares = [v / (sum(lift) or 1.0) for v in lift]
        order = np.argsort(-probs)
        return FusionOutput(
            [(self.words[i], float(probs[i])) for i in order],
            {"sign": round(shares[0], 4), "lip": round(shares[1], 4)},
            conflict=int(sign_scores.argmax()) != int(lip_scores.argmax()),
            method=self.chosen,
        )

    def open_words(self, evidence: list[Evidence]) -> FusionOutput:
        result = pool(evidence, self.weights)
        return FusionOutput(result.ranking, result.contributions, result.conflict, "decision_pool")
