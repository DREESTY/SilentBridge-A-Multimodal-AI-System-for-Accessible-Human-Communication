#!/usr/bin/env bash
# Train and evaluate every sign model under both split protocols.
# Usage: scripts/run_sign_experiments.sh [extra arguments for the trainer]
set -euo pipefail
cd "$(dirname "$0")/../backend"
PYTHON="${PYTHON:-python}"
for protocol in take_disjoint official; do
  for model in forest bilstm transformer; do
    "$PYTHON" -m app.ml.sign.training.train \
      --config "configs/sign_${model}.yaml" --protocol "$protocol" "$@"
  done
done
