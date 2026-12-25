"""Visual speech encoders. Input ``(B, T, H, W)``, output per-frame CTC logits."""

from __future__ import annotations

import torch
from torch import nn

from app.ml.lipreading.preprocessing.mouth import INPUT_HEIGHT, INPUT_WIDTH
from app.ml.sign.architectures.models import SinusoidalPositions

SPATIAL = 96 * (INPUT_HEIGHT // 16) * (INPUT_WIDTH // 16)


def _conv(inputs: int, outputs: int, stride: int = 2) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(inputs, outputs, 3, stride, 1, bias=False), nn.BatchNorm2d(outputs), nn.ReLU()
    )


class LipCnnBiLSTM(nn.Module):
    """Baseline: a 2D CNN applied to each frame, then a BiLSTM."""

    def __init__(
        self, tokens: int, width: int = 192, layers: int = 2, dropout: float = 0.3
    ) -> None:
        super().__init__()
        self.frontend = nn.Sequential(
            _conv(1, 16), _conv(16, 32), _conv(32, 64), nn.Dropout2d(dropout / 2), _conv(64, 96)
        )
        self.project = nn.Sequential(
            nn.Flatten(),
            nn.Linear(SPATIAL, width),
            nn.LayerNorm(width),
            nn.ReLU(),
            nn.Dropout(dropout),
        )
        self.temporal = nn.LSTM(
            width, width, layers, batch_first=True, bidirectional=True, dropout=dropout
        )
        self.embedding_size = width * 2
        self.head = nn.Linear(width * 2, tokens)

    def embed(self, x: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        batch, time = x.shape[:2]
        spatial = self.project(self.frontend(x.reshape(batch * time, 1, *x.shape[2:])))
        return self.temporal(spatial.view(batch, time, -1))[0]

    def forward(self, x: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        return self.head(self.embed(x, mask))


class LipConv3dTransformer(nn.Module):
    """Advanced: a spatio-temporal 3D stem, a 2D trunk and a Transformer encoder."""

    def __init__(
        self, tokens: int, width: int = 192, layers: int = 3, heads: int = 4, dropout: float = 0.2
    ) -> None:
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv3d(1, 16, (5, 3, 3), (1, 2, 2), (2, 1, 1), bias=False),
            nn.BatchNorm3d(16),
            nn.ReLU(),
        )
        self.trunk = nn.Sequential(
            _conv(16, 32), _conv(32, 64), nn.Dropout2d(dropout / 2), _conv(64, 96)
        )
        self.project = nn.Sequential(
            nn.Flatten(), nn.Linear(SPATIAL, width), nn.LayerNorm(width), nn.Dropout(dropout)
        )
        # Local temporal mixing before global attention, as in Conformer-style encoders.
        self.local = nn.Sequential(
            nn.Conv1d(width, width, 5, padding=2, groups=width),
            nn.Conv1d(width, width, 1),
            nn.ReLU(),
        )
        self.positions = SinusoidalPositions(width, 1024)
        layer = nn.TransformerEncoderLayer(
            width, heads, width * 4, dropout, activation="gelu", batch_first=True, norm_first=True
        )
        self.temporal = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(width)
        self.embedding_size = width
        self.head = nn.Linear(width, tokens)

    def embed(self, x: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        batch, time = x.shape[:2]
        stem = self.stem(x.unsqueeze(1)).transpose(1, 2).flatten(0, 1)
        hidden = self.project(self.trunk(stem)).view(batch, time, -1)
        hidden = hidden + self.local(hidden.transpose(1, 2)).transpose(1, 2)
        return self.norm(self.temporal(self.positions(hidden), src_key_padding_mask=mask))

    def forward(self, x: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        return self.head(self.embed(x, mask))


ARCHITECTURES = {"cnn_bilstm": LipCnnBiLSTM, "conv3d_transformer": LipConv3dTransformer}


def build_lip_model(kind: str, tokens: int, **options: object) -> nn.Module:
    if kind not in ARCHITECTURES:
        raise ValueError(f"unknown architecture {kind!r}; choose from {sorted(ARCHITECTURES)}")
    return ARCHITECTURES[kind](tokens, **options)
