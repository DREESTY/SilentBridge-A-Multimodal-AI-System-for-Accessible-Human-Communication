from typing import Literal

from pydantic import BaseModel


class ModalityReading(BaseModel):
    modality: Literal["sign", "lip", "speech"]
    status: Literal["used", "low_confidence", "not_provided", "unavailable", "failed"]
    text: str | None = None
    confidence: float | None = None
    contribution: float = 0.0
    detail: str


class FusedCandidate(BaseModel):
    id: str
    label: str
    confidence: float


class MultimodalResponse(BaseModel):
    text: str | None
    confidence: float
    recognised: bool
    conflict: bool
    method: str
    message: str
    candidates: list[FusedCandidate]
    modalities: list[ModalityReading]
    processing_ms: float
