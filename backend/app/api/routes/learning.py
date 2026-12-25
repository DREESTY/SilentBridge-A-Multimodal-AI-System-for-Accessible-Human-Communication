from fastapi import APIRouter, Depends, Query
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from app.core.security import client_key, required_client_key
from app.db import repositories as repo
from app.db.database import get_db
from app.schemas.learning import (
    Attempt,
    EvaluateResponse,
    ProgressResponse,
    ReferenceSign,
    SignProgress,
    VocabularyResponse,
)
from app.schemas.ml import EvaluateRequest
from app.services import learning_service as service

router = APIRouter(prefix="/learning", tags=["learning"])


@router.get("/vocabulary", response_model=VocabularyResponse)
def vocabulary(
    search: str | None = Query(default=None, max_length=60),
    category: str | None = Query(default=None, max_length=60),
) -> VocabularyResponse:
    items = service.vocabulary(search, category)
    return VocabularyResponse(items=items, categories=service.categories(), total=len(items))


@router.get("/vocabulary/{sign_id}/reference", response_model=ReferenceSign)
def reference(sign_id: str) -> ReferenceSign:
    """A real recording of the sign, reduced to landmarks."""
    return service.reference(sign_id)


@router.post("/evaluate", response_model=EvaluateResponse)
def evaluate(
    request: EvaluateRequest,
    client: str | None = Depends(client_key),
    db: Session = Depends(get_db),
) -> EvaluateResponse:
    """Score a practice attempt. The score is saved only when a client id is sent."""
    result = service.evaluate_attempt(request)
    if client:
        try:
            repo.record_attempt(db, client, result.sign_id, result.score, result.components)
        except SQLAlchemyError:
            db.rollback()  # feedback still matters when the database is down
    return result


@router.get("/progress", response_model=ProgressResponse)
def progress(
    client: str = Depends(required_client_key), db: Session = Depends(get_db)
) -> ProgressResponse:
    rows, attempts = repo.learning_overview(db, client)
    signs = service.library().signs
    labels = {s["id"]: s["label"] for s in signs}
    return ProgressResponse(
        signs_practised=len(rows),
        signs_passed=sum(r.best_score >= service.PASS_SCORE for r in rows),
        vocabulary_size=len(signs),
        progress=[
            SignProgress(
                sign_id=r.sign_id,
                label=labels.get(r.sign_id, r.sign_id),
                attempts=r.attempts,
                best_score=r.best_score,
                last_practised_at=r.last_practised_at,
            )
            for r in rows
        ],
        recent=[
            Attempt(
                sign_id=a.sign_id,
                label=labels.get(a.sign_id, a.sign_id),
                score=a.score,
                created_at=a.created_at,
            )
            for a in attempts
        ],
    )
