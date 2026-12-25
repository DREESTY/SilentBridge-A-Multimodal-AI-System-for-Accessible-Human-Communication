from fastapi import APIRouter, Depends, Query, Response
from sqlalchemy.orm import Session

from app.core.security import required_client_key
from app.db import repositories as repo
from app.db.database import get_db
from app.schemas.common import HistoryCreate, HistoryItem, HistoryPage, Modality, UsageStats

router = APIRouter(prefix="/history", tags=["history"])


@router.get("", response_model=HistoryPage)
def read_history(
    modality: Modality | None = None,
    limit: int = Query(default=20, ge=1, le=100),
    offset: int = Query(default=0, ge=0),
    client: str = Depends(required_client_key),
    db: Session = Depends(get_db),
) -> HistoryPage:
    items, total = repo.list_history(db, client, modality, limit, offset)
    return HistoryPage(items=[HistoryItem.model_validate(i) for i in items], total=total)


@router.post("", response_model=HistoryItem, status_code=201)
def save_entry(
    entry: HistoryCreate,
    client: str = Depends(required_client_key),
    db: Session = Depends(get_db),
) -> HistoryItem:
    """Save recognised text. Media and landmarks are never part of history."""
    return HistoryItem.model_validate(repo.add_history(db, client, **entry.model_dump()))


@router.get("/stats", response_model=UsageStats)
def usage(client: str = Depends(required_client_key), db: Session = Depends(get_db)) -> UsageStats:
    return UsageStats(counts=repo.usage_counts(db, client))


@router.delete("", status_code=204)
def erase(client: str = Depends(required_client_key), db: Session = Depends(get_db)) -> Response:
    """Delete everything stored for this browser."""
    repo.delete_user_data(db, client)
    return Response(status_code=204)
