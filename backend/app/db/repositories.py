"""All queries live here so routes stay free of SQL."""

from datetime import UTC, datetime

from sqlalchemy import delete, func, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from app.db.models import (
    LearningProgress,
    ModelEvaluation,
    ModelVersion,
    PracticeAttempt,
    TranslationHistory,
    TranslationSession,
    User,
)


def get_or_create_user(db: Session, client_key: str) -> User:
    query = select(User).where(User.client_key == client_key)
    if user := db.scalar(query):
        return user
    db.add(User(client_key=client_key))
    try:
        db.commit()
    except IntegrityError:  # a parallel request created it first
        db.rollback()
    return db.scalars(query).one()


def add_history(
    db: Session,
    client_key: str,
    *,
    modality: str,
    text: str,
    confidence: float | None,
    model: str | None,
    session_id: str | None,
) -> TranslationHistory:
    user = get_or_create_user(db, client_key)
    session = None
    if session_id:
        session = db.scalar(
            select(TranslationSession).where(
                TranslationSession.id == session_id, TranslationSession.user_id == user.id
            )
        )
    if session is None:
        session = TranslationSession(user_id=user.id, modality=modality)
        db.add(session)
        db.flush()
    entry = TranslationHistory(
        user_id=user.id,
        session_id=session.id,
        modality=modality,
        text=text,
        confidence=confidence,
        model=model,
    )
    db.add(entry)
    db.commit()
    return entry


def _find_user(db: Session, client_key: str) -> User | None:
    return db.scalar(select(User).where(User.client_key == client_key))


def list_history(
    db: Session, client_key: str, modality: str | None, limit: int, offset: int
) -> tuple[list[TranslationHistory], int]:
    user = _find_user(db, client_key)
    if user is None:
        return [], 0
    where = [TranslationHistory.user_id == user.id]
    if modality:
        where.append(TranslationHistory.modality == modality)
    total = db.scalar(select(func.count()).select_from(TranslationHistory).where(*where)) or 0
    rows = db.scalars(
        select(TranslationHistory)
        .where(*where)
        .order_by(TranslationHistory.created_at.desc())
        .limit(limit)
        .offset(offset)
    ).all()
    return list(rows), total


def usage_counts(db: Session, client_key: str) -> dict[str, int]:
    user = _find_user(db, client_key)
    if user is None:
        return {}
    rows = db.execute(
        select(TranslationHistory.modality, func.count())
        .where(TranslationHistory.user_id == user.id)
        .group_by(TranslationHistory.modality)
    ).all()
    counts = {modality: count for modality, count in rows}
    counts["practice"] = (
        db.scalar(
            select(func.count())
            .select_from(PracticeAttempt)
            .where(PracticeAttempt.user_id == user.id)
        )
        or 0
    )
    return counts


def delete_user_data(db: Session, client_key: str) -> None:
    """Remove the anonymous user; foreign keys cascade to everything they own."""
    db.execute(delete(User).where(User.client_key == client_key))
    db.commit()


def record_attempt(
    db: Session, client_key: str, sign_id: str, score: float, components: dict
) -> LearningProgress:
    user = get_or_create_user(db, client_key)
    db.add(PracticeAttempt(user_id=user.id, sign_id=sign_id, score=score, components=components))
    progress = db.scalar(
        select(LearningProgress).where(
            LearningProgress.user_id == user.id, LearningProgress.sign_id == sign_id
        )
    )
    if progress is None:
        progress = LearningProgress(user_id=user.id, sign_id=sign_id, attempts=0, best_score=0.0)
        db.add(progress)
    progress.attempts += 1
    progress.best_score = max(progress.best_score, score)
    progress.last_practised_at = datetime.now(UTC)
    db.commit()
    return progress


def learning_overview(
    db: Session, client_key: str
) -> tuple[list[LearningProgress], list[PracticeAttempt]]:
    user = _find_user(db, client_key)
    if user is None:
        return [], []
    progress = db.scalars(
        select(LearningProgress)
        .where(LearningProgress.user_id == user.id)
        .order_by(LearningProgress.last_practised_at.desc())
    ).all()
    attempts = db.scalars(
        select(PracticeAttempt)
        .where(PracticeAttempt.user_id == user.id)
        .order_by(PracticeAttempt.created_at.desc())
        .limit(50)
    ).all()
    return list(progress), list(attempts)


def sync_model_versions(db: Session, entries: list[dict]) -> None:
    """Mirror the file registry into the database so evaluations are queryable."""
    for entry in entries:
        version = db.scalar(
            select(ModelVersion).where(
                ModelVersion.name == entry["name"], ModelVersion.version == entry["version"]
            )
        )
        if version is None:
            version = ModelVersion(name=entry["name"], version=entry["version"])
            db.add(version)
        version.task = entry["task"]
        version.architecture = entry["architecture"]
        version.dataset = entry["dataset"]
        version.trained_at = entry["trained_at"]
        version.checkpoint_sha256 = entry["sha256"]
        db.flush()
        for split, metrics in entry["metrics"].items():
            row = db.scalar(
                select(ModelEvaluation).where(
                    ModelEvaluation.model_version_id == version.id, ModelEvaluation.split == split
                )
            )
            if row is None:
                row = ModelEvaluation(model_version_id=version.id, split=split)
                db.add(row)
            row.metrics = metrics
    db.commit()
