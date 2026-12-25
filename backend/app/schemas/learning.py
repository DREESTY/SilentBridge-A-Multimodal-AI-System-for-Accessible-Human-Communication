from datetime import datetime

from pydantic import BaseModel, Field


class VocabularyItem(BaseModel):
    id: str
    label: str
    category: str
    hands: int
    duration_seconds: float
    evaluable: bool = Field(description="False when correct performances do not score reliably")


class VocabularyResponse(BaseModel):
    items: list[VocabularyItem]
    categories: list[str]
    total: int


class ReferenceSign(BaseModel):
    sign: VocabularyItem
    frames: list[list[float]] = Field(
        description="75 landmarks as [x, y], in shoulder widths from the shoulder midpoint"
    )
    hands_present: list[list[bool]]
    source: str


class ModelOpinion(BaseModel):
    top_label: str
    confidence: float
    agrees: bool
    confident: bool


class EvaluateResponse(BaseModel):
    sign_id: str
    score: float
    passed: bool
    components: dict[str, float]
    feedback: list[str]
    mirrored: bool
    reliable: bool
    model_opinion: ModelOpinion | None


class SignProgress(BaseModel):
    sign_id: str
    label: str
    attempts: int
    best_score: float
    last_practised_at: datetime


class Attempt(BaseModel):
    sign_id: str
    label: str
    score: float
    created_at: datetime


class ProgressResponse(BaseModel):
    signs_practised: int
    signs_passed: int
    vocabulary_size: int
    progress: list[SignProgress]
    recent: list[Attempt]
