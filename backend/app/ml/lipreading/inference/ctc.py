"""Character CTC: vocabulary, decoding and scoring of candidate words."""

from __future__ import annotations

from collections import defaultdict

import numpy as np
import torch

BLANK = 0
CHARS = " abcdefghijklmnopqrstuvwxyz'"
TOKENS = len(CHARS) + 1
_INDEX = {c: i + 1 for i, c in enumerate(CHARS)}


def encode(text: str) -> list[int]:
    return [_INDEX[c] for c in text.lower()]


def greedy_decode(log_probs: np.ndarray) -> str:
    path = log_probs.argmax(1)
    keep = (path != BLANK) & (path != np.concatenate([[BLANK], path[:-1]]))
    return " ".join("".join(CHARS[i - 1] for i in path[keep]).split())


def beam_decode(
    log_probs: np.ndarray,
    width: int = 16,
    lexicon: frozenset[str] | None = None,
    prune: float = -7.0,
) -> str:
    """Prefix beam search. With a lexicon, only its words can be spelled."""
    prefixes: set[str] | None = None
    if lexicon:
        prefixes = {word[:i] for word in lexicon for i in range(len(word) + 1)}

    def allowed(text: str, char: str) -> bool:
        if prefixes is None:
            return True
        tail = text.rsplit(" ", 1)[-1]
        if char == " ":
            return tail in lexicon
        return tail + char in prefixes

    minus = -np.inf
    beams: dict[str, tuple[float, float]] = {"": (0.0, minus)}  # ends in blank, ends in char
    for row in log_probs:
        candidates = [c for c in np.flatnonzero(row > prune) if c != BLANK]
        following: dict[str, list[float]] = defaultdict(lambda: [minus, minus])
        for text, (blank, char) in beams.items():
            total = np.logaddexp(blank, char)
            entry = following[text]
            entry[0] = np.logaddexp(entry[0], total + row[BLANK])
            if text:
                entry[1] = np.logaddexp(entry[1], char + row[_INDEX[text[-1]]])
            for c in candidates:
                symbol = CHARS[c - 1]
                if not allowed(text, symbol):
                    continue
                source = blank if text and text[-1] == symbol else total
                if source > minus:
                    extended = following[text + symbol]
                    extended[1] = np.logaddexp(extended[1], source + row[c])
        ranked = sorted(following.items(), key=lambda kv: -np.logaddexp(*kv[1]))
        beams = {text: (score[0], score[1]) for text, score in ranked[:width]}
    ordered = sorted(beams, key=lambda t: -np.logaddexp(*beams[t]))
    if lexicon:
        complete = [t for t in ordered if not t.strip() or t.split(" ")[-1] in lexicon | {""}]
        ordered = complete or ordered
    return " ".join(ordered[0].split())


def path_confidence(log_probs: np.ndarray) -> float:
    """Geometric mean of the best posterior over frames that emit a character."""
    best = log_probs.max(1)
    emitting = log_probs.argmax(1) != BLANK
    if not emitting.any():
        return 0.0
    return float(np.exp(best[emitting].mean()))


def word_log_likelihoods(log_probs: np.ndarray, words: list[str]) -> np.ndarray:
    """Exact CTC log-likelihood of each candidate word for one short segment."""
    frames = len(log_probs)
    targets = [encode(w) for w in words]
    losses = torch.nn.functional.ctc_loss(
        torch.from_numpy(log_probs)[:, None].expand(-1, len(words), -1),
        torch.tensor([t for target in targets for t in target]),
        torch.full((len(words),), frames),
        torch.tensor([len(t) for t in targets]),
        blank=BLANK,
        reduction="none",
    )
    return -losses.numpy()
