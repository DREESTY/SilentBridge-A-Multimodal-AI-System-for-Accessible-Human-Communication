"""Request and response shapes for the recognition endpoints."""

from typing import Annotated, Literal

import numpy as np
from pydantic import BaseModel, Field, field_validator, model_validator

from app.ml.sign.preprocessing.features import at_reference_rate

NUM_POINTS = 75
MAX_FRAMES = 900

Coordinate = Annotated[float, Field(ge=-10, le=10, allow_inf_nan=False)]


class LandmarkClip(BaseModel):
    """MediaPipe Holistic points: 33 pose, 21 left hand, 21 right hand, as [x, y].

    Coordinates are relative to the image. Points that were not detected are [0, 0].
    ``frames`` is flat per frame (150 numbers) to keep payloads small.
    """

    frames: list[Annotated[list[Coordinate], Field(min_length=150, max_length=150)]] = Field(
        min_length=1, max_length=MAX_FRAMES
    )
    aspect_ratio: float = Field(gt=0.2, lt=5, description="Video width divided by height")
    duration_seconds: float | None = Field(
        default=None, gt=0, le=30, description="Length of the clip, to correct slow cameras"
    )

    def points(self) -> np.ndarray:
        """Landmarks, brought to the training frame rate if the clip's length is known."""
        points = np.asarray(self.frames, dtype=np.float32).reshape(-1, NUM_POINTS, 2)
        if self.duration_seconds is None or len(points) < 2:
            return points
        return at_reference_rate(np.linspace(0, self.duration_seconds, len(points)), points)


class SignPredictRequest(LandmarkClip):
    frames: list[Annotated[list[Coordinate], Field(min_length=150, max_length=150)]] = Field(
        min_length=5, max_length=MAX_FRAMES
    )


class SignCandidate(BaseModel):
    id: str
    label: str
    category: str
    confidence: float


class SignPredictResponse(BaseModel):
    recognised: bool = Field(description="False when confidence is below the calibrated threshold")
    text: str | None
    message: str
    confidence: float
    threshold: float
    candidates: list[SignCandidate]
    model: str
    processing_ms: float


class SignStreamRequest(LandmarkClip):
    session_id: str = Field(pattern=r"^[A-Za-z0-9_-]{8,64}$")
    duration_seconds: None = None  # live frames carry their own times
    times: list[Annotated[float, Field(ge=0, allow_inf_nan=False)]] = Field(
        min_length=1, max_length=MAX_FRAMES, description="Capture time of each frame in seconds"
    )
    reset: bool = False

    @model_validator(mode="after")
    def same_length(self):
        if len(self.times) != len(self.frames):
            raise ValueError("times and frames must have the same length")
        return self


class SignStreamResponse(BaseModel):
    state: Literal["no_person", "waiting", "signing", "recognised", "uncertain"]
    message: str
    live: list[SignCandidate]
    committed: SignCandidate | None
    threshold: float
    model: str


class LipQuality(BaseModel):
    frames: int
    fps: float
    duration_seconds: float
    face_visible: float
    lip_movement: float
    warnings: list[str]


class LipPredictResponse(BaseModel):
    text: str
    confidence: float = Field(description="Expected word accuracy, calibrated on validation data")
    reliable: bool
    message: str
    quality: LipQuality
    mouth_preview: list[str] = Field(description="Sampled mouth crops as PNG data URLs")
    model: str
    domain: str
    processing_ms: float


class SpeechResponse(BaseModel):
    text: str
    language: str
    language_confidence: float
    confidence: float
    duration_seconds: float
    model: str
    processing_ms: float


class SynthesisRequest(BaseModel):
    text: str = Field(min_length=1, max_length=500)
    rate: float = Field(default=1.0, ge=0.5, le=2.0)
    language: str = Field(default="en", pattern=r"^[a-z]{2}(-[a-zA-Z]{2,4})?$")

    @field_validator("text")
    @classmethod
    def printable(cls, value: str) -> str:
        cleaned = " ".join(value.split())
        if not cleaned:
            raise ValueError("text is blank")
        return cleaned


class EvaluateRequest(LandmarkClip):
    sign_id: str = Field(max_length=64)
    duration_seconds: float = Field(gt=0, le=30)
