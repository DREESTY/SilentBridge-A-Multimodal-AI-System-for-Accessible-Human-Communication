from pydantic import BaseModel


class ModelReport(BaseModel):
    name: str
    version: str
    task: str
    architecture: str
    dataset: str
    trained_at: str
    training_seconds: float | None
    parameters: int | None
    available: bool
    serving: bool
    metrics: dict[str, dict]
    hyperparameters: dict
    history: list[dict]
    notes: str


class MetricsResponse(BaseModel):
    trained: bool
    models: list[ModelReport]
    practice: dict


class ComparisonRow(BaseModel):
    name: str
    architecture: str
    protocol: str
    serving: bool
    values: dict[str, float | None]


class Comparison(BaseModel):
    task: str
    metrics: list[str]
    rows: list[ComparisonRow]


class ComparisonResponse(BaseModel):
    comparisons: list[Comparison]


class CategoryConfusion(BaseModel):
    model: str
    labels: list[str]
    matrix: list[list[int]]
    most_confused: list[dict]
