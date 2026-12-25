#!/usr/bin/env bash
# Train both lip-reading models, fine-tune each on short excerpts, serve the best, then train fusion on it.
# Interrupted? Run it again: it continues from the last finished epoch.
# Usage: scripts/run_lip_experiments.sh [--data-dir DIR --models-dir DIR --mlflow-uri URI]
set -euo pipefail
cd "$(dirname "$0")/../backend"
PYTHON="${PYTHON:-python}"
MODELS=()
for ((i = 1; i < $#; i++)); do
  if [ "${!i}" = "--models-dir" ]; then next=$((i + 1)); MODELS=(--models-dir "${!next}"); fi
done
for model in cnn_bilstm cnn_bilstm_words conv3d_transformer conv3d_transformer_words; do
  "$PYTHON" -u -m app.ml.lipreading.training.train --config "configs/lip_${model}.yaml" --resume "$@"
done
"$PYTHON" -m app.ml.common.promote lip "${MODELS[@]}"
"$PYTHON" -u -m app.ml.fusion.training.train --config configs/fusion.yaml "$@"
