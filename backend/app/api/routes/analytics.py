from fastapi import APIRouter

from app.schemas.analytics import CategoryConfusion, ComparisonResponse, MetricsResponse
from app.services import analytics_service

router = APIRouter(prefix="/analytics", tags=["analytics"])


@router.get("/metrics", response_model=MetricsResponse)
def metrics() -> MetricsResponse:
    """Evaluation results and training history of every trained model."""
    return analytics_service.metrics()


@router.get("/model-comparison", response_model=ComparisonResponse)
def model_comparison() -> ComparisonResponse:
    """Models of the same task side by side, on held-out data only."""
    return analytics_service.comparison()


@router.get("/confusion", response_model=CategoryConfusion)
def confusion() -> CategoryConfusion:
    """Sign confusions of the serving model, grouped by vocabulary category."""
    return analytics_service.confusion()
