"""Learned fusion over modality embeddings, with explicit missing-modality masks."""

from __future__ import annotations

import torch
from torch import nn


class ModalityEncoder(nn.Module):
    """Project one modality's embedding and its word scores into a shared space."""

    def __init__(self, embedding: int, classes: int, width: int, dropout: float) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(embedding)
        self.net = nn.Sequential(
            nn.Linear(embedding + classes, width),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(width, width),
            nn.LayerNorm(width),
        )

    def forward(self, embedding: torch.Tensor, scores: torch.Tensor) -> torch.Tensor:
        return self.net(torch.cat([self.norm(embedding), scores], dim=-1))


class FeatureFusion(nn.Module):
    """Concatenation baseline. A missing modality is a learned placeholder."""

    def __init__(
        self, sign_size: int, lip_size: int, classes: int, width: int = 64, dropout: float = 0.3
    ) -> None:
        super().__init__()
        self.sign = ModalityEncoder(sign_size, classes, width, dropout)
        self.lip = ModalityEncoder(lip_size, classes, width, dropout)
        self.absent = nn.Parameter(torch.zeros(2, width))
        self.head = nn.Sequential(
            nn.Linear(width * 2, width), nn.GELU(), nn.Dropout(dropout), nn.Linear(width, classes)
        )

    def forward(self, batch: dict[str, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
        mask = batch["mask"]
        encoded = torch.stack(
            [
                self.sign(batch["sign"], batch["sign_scores"]),
                self.lip(batch["lip"], batch["lip_scores"]),
            ],
            dim=1,
        )
        encoded = torch.where(mask.unsqueeze(-1), encoded, self.absent.expand_as(encoded))
        share = mask.float() / mask.float().sum(1, keepdim=True).clamp(min=1)
        return self.head(encoded.flatten(1)), share


class AttentionFusion(nn.Module):
    """A gate scores how much to trust each present modality for this sample."""

    def __init__(
        self, sign_size: int, lip_size: int, classes: int, width: int = 64, dropout: float = 0.3
    ) -> None:
        super().__init__()
        self.sign = ModalityEncoder(sign_size, classes, width, dropout)
        self.lip = ModalityEncoder(lip_size, classes, width, dropout)
        self.gate = nn.Sequential(nn.Linear(width, width // 2), nn.Tanh(), nn.Linear(width // 2, 1))
        self.head = nn.Linear(width, classes)

    def forward(self, batch: dict[str, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
        encoded = torch.stack(
            [
                self.sign(batch["sign"], batch["sign_scores"]),
                self.lip(batch["lip"], batch["lip_scores"]),
            ],
            dim=1,
        )
        score = self.gate(encoded).squeeze(-1).masked_fill(~batch["mask"], -1e4)
        weight = score.softmax(1)
        return self.head((encoded * weight.unsqueeze(-1)).sum(1)), weight


ARCHITECTURES = {"feature_concat": FeatureFusion, "attention_gate": AttentionFusion}


def build_fusion_model(kind: str, **options: object) -> nn.Module:
    return ARCHITECTURES[kind](**options)
