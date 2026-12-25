#!/usr/bin/env bash
# Prepare a development machine: Python environment, packages, settings, database.
set -euo pipefail
cd "$(dirname "$0")/.."
PYTHON="${PYTHON:-python3.12}"
VENV="${VENV:-backend/.venv}"

[ -d "$VENV" ] || "$PYTHON" -m venv "$VENV"
if [ -f "$VENV/Scripts/python.exe" ]; then PY="$VENV/Scripts/python.exe"; else PY="$VENV/bin/python"; fi
"$PY" -m pip install --quiet --upgrade pip
"$PY" -m pip install -r backend/requirements-dev.txt

[ -f backend/.env ] || cp backend/.env.example backend/.env
[ -f frontend/.env.local ] || cp frontend/.env.example frontend/.env.local
PY="$(cd "$(dirname "$PY")" && pwd)/$(basename "$PY")"
(cd backend && "$PY" -m alembic upgrade head)
(cd frontend && npm ci && npm run prepare-assets)

echo "Ready. Start the API:  cd backend && $PY -m uvicorn app.main:app --port 8000"
echo "Start the web app:     cd frontend && npm run dev"
