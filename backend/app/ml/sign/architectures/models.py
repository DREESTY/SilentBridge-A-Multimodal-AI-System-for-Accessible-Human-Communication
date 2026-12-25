"""Temporal classifiers over landmark features.

Both networks share the same input, so differences in results come from how they
model time. Each exposes ``embed`` for the fusion engine.
"""

from __future__ import annotations

import math

import torch
from torch import nn


class MotionInput(nn.Module):
    """Concatenate frame-to-frame differences, then project."""

    def __init__(self, features: int, width: int, dropout: float) -> None:
        super().__init__()
        self.project = nn.Sequential(
            nn.Linear(features * 2, width), nn.LayerNorm(width), nn.GELU(), nn.Dropout(dropout)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        motion = torch.diff(x, dim=1, prepend=x[:, :1])
        return self.project(torch.cat([x, motion * 4], dim=-1))


class SignBiLSTM(nn.Module):
    def __init__(
        self,
        features: int,
        classes: int,
        width: int = 192,
        layers: int = 2,
        dropout: float = 0.35,
        **_: object,
    ) -> None:
        super().__init__()
        self.input = MotionInput(features, width, dropout)
        self.lstm = nn.LSTM(
            width, width, layers, batch_first=True, bidirectional=True, dropout=dropout
        )
        self.score = nn.Linear(width * 2, 1)
        self.embedding_size = width * 2
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(width * 2, classes))

    def embed(self, x: torch.Tensor) -> torch.Tensor:
        states, _ = self.lstm(self.input(x))
        weights = self.score(states).softmax(1)
        return (states * weights).sum(1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.embed(x))


class SinusoidalPositions(nn.Module):
    def __init__(self, width: int, max_len: int = 512) -> None:
        super().__init__()
        position = torch.arange(max_len).unsqueeze(1)
        rate = torch.exp(torch.arange(0, width, 2) * (-math.log(10000.0) / width))
        table = torch.zeros(max_len, width)
        table[:, 0::2] = torch.sin(position * rate)
        table[:, 1::2] = torch.cos(position * rate)
        self.register_buffer("table", table, persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.table[: x.shape[1]]


class SignTransformer(nn.Module):
    def __init__(
        self,
        features: int,
        classes: int,
        width: int = 192,
        layers: int = 4,
        heads: int = 6,
        dropout: float = 0.25,
        **_: object,
    ) -> None:
        super().__init__()
        self.input = MotionInput(features, width, dropout)
        self.positions = SinusoidalPositions(width)
        self.cls = nn.Parameter(torch.zeros(1, 1, width))
        nn.init.normal_(self.cls, std=0.02)
        layer = nn.TransformerEncoderLayer(
            width, heads, width * 4, dropout, activation="gelu", batch_first=True, norm_first=True
        )
        self.encoder = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(width)
        self.embedding_size = width
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(width, classes))

    def embed(self, x: torch.Tensor) -> torch.Tensor:
        hidden = self.positions(self.input(x))
        hidden = torch.cat([self.cls.expand(len(x), -1, -1), hidden], dim=1)
        return self.norm(self.encoder(hidden)[:, 0])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.embed(x))


ARCHITECTURES = {"bilstm": SignBiLSTM, "transformer": SignTransformer}


def build_sign_model(kind: str, features: int, classes: int, **kwargs: object) -> nn.Module:
    if kind not in ARCHITECTURES:
        raise ValueError(f"unknown architecture {kind!r}; choose from {sorted(ARCHITECTURES)}")
    return ARCHITECTURES[kind](features, classes, **kwargs)
