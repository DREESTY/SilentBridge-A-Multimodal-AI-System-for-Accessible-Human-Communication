from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

Modality = Literal["sign", "lip", "speech", "fusion"]


class Health(BaseModel):
    status: Literal["ok", "degraded"]
    version: str
    environment: str
    database: bool
    uptime_seconds: float


class ModelStatus(BaseModel):
    task: str
    label: str
    state: Literal["ready", "not_trained", "checkpoint_missing", "disabled"]
    detail: str
    model: str | None = None
    version: str | None = None
    kind: Literal["trained_here", "pretrained", "rule_based"] | None = None


class ModelStatusResponse(BaseModel):
    models: list[ModelStatus]


class HistoryCreate(BaseModel):
    modality: Modality
    text: str = Field(min_length=1, max_length=2000)
    confidence: float | None = Field(default=None, ge=0, le=1)
    model: str | None = Field(default=None, max_length=100)
    session_id: str | None = Field(default=None, max_length=36)


class HistoryItem(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    id: str
    session_id: str
    modality: Modality
    text: str
    confidence: float | None
    model: str | None
    created_at: datetime


class HistoryPage(BaseModel):
    items: list[HistoryItem]
    total: int


class UsageStats(BaseModel):
    counts: dict[str, int]
