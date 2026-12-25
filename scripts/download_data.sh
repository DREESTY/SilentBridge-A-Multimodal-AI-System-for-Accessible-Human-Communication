#!/usr/bin/env bash
# Download the training data: INCLUDE poses (663 MB) and GRID speakers (about 400 MB each).
# Usage: scripts/download_data.sh [speaker ...]     default speakers: 1 2 3 4 5
set -euo pipefail
cd "$(dirname "$0")/.."
PYTHON="${PYTHON:-python}"
[ $# -gt 0 ] || set -- 1 2 3 4 5
"$PYTHON" scripts/download_data.py include-poses
"$PYTHON" scripts/download_data.py grid --speakers "$@"
