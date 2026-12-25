import logging
import time

from fastapi import APIRouter, Depends
from sqlalchemy import text
from sqlalchemy.orm import Session

from app import __version__
from app.core.config import Settings, get_settings
from app.db.database import get_db
from app.schemas.common import Health, ModelStatusResponse
from app.services.status import model_statuses

router = APIRouter(tags=["system"])
STARTED = time.monotonic()
log = logging.getLogger(__name__)


@router.get("/health", response_model=Health)
def health(settings: Settings = Depends(get_settings), db: Session = Depends(get_db)) -> Health:
    """Liveness plus database reachability. Stays 200 when the database is down."""
    try:
        db.execute(text("SELECT 1"))
        database = True
    except Exception:
        log.warning("database check failed", exc_info=True)
        database = False
    return Health(
        status="ok" if database else "degraded",
        version=__version__,
        environment=settings.environment,
        database=database,
        uptime_seconds=round(time.monotonic() - STARTED, 1),
    )


@router.get("/models/status", response_model=ModelStatusResponse)
def models_status() -> ModelStatusResponse:
    """What each module can really do right now, and why."""
    return ModelStatusResponse(models=model_statuses())
