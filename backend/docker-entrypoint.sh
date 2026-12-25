#!/bin/sh
set -e
python -m alembic upgrade head
# Missing checkpoints leave a feature unavailable; they must not stop the API.
if [ -n "$SILENTBRIDGE_CHECKPOINTS_URL" ]; then
    python -m app.ml.common.fetch_checkpoints || echo "Some checkpoints were not installed."
fi
exec python -m uvicorn app.main:app --host 0.0.0.0 --port "${PORT:-8000}"
