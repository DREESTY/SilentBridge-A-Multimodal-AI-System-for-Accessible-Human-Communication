from sqlalchemy import func, select
from sqlalchemy.orm import Session

from alembic import command
from app.core.security import SlidingWindowLimiter
from app.db import repositories as repo
from app.db.database import get_engine
from app.db.models import ModelEvaluation, PracticeAttempt, TranslationHistory, User


def test_migrations_match_the_models(database):
    command.check(database)


def test_erasing_a_user_cascades():
    with Session(get_engine()) as db:
        repo.add_history(
            db, "erase-me", modality="lip", text="x", confidence=None, model=None, session_id=None
        )
        repo.record_attempt(db, "erase-me", "red", 80.0, {})
        user = db.scalars(select(User).where(User.client_key == "erase-me")).one().id
        repo.delete_user_data(db, "erase-me")
        for table in (TranslationHistory, PracticeAttempt):
            left = select(func.count()).select_from(table).where(table.user_id == user)
            assert db.scalar(left) == 0


def test_progress_keeps_the_best_score():
    with Session(get_engine()) as db:
        for score in (40.0, 90.0, 60.0):
            progress = repo.record_attempt(db, "best-score", "blue", score, {})
        assert (progress.attempts, progress.best_score) == (3, 90.0)


def test_registry_sync_is_idempotent():
    entry = {
        "name": "m", "version": "1", "task": "sign", "architecture": "a", "dataset": "d",
        "trained_at": "t", "sha256": "0" * 64, "metrics": {"test": {"accuracy": 0.5}},
    }  # fmt: skip
    with Session(get_engine()) as db:
        repo.sync_model_versions(db, [entry])
        repo.sync_model_versions(db, [entry | {"metrics": {"test": {"accuracy": 0.6}}}])
        rows = db.scalars(select(ModelEvaluation)).all()
        assert [r.metrics for r in rows if r.metrics == {"accuracy": 0.6}] == [{"accuracy": 0.6}]


def test_rate_limiter_window():
    limiter = SlidingWindowLimiter(window=10)
    assert [limiter.allow("a", 2, now=t) for t in (0, 1, 2)] == [True, True, False]
    assert limiter.allow("b", 2, now=2)
    assert limiter.allow("a", 2, now=10.5)
