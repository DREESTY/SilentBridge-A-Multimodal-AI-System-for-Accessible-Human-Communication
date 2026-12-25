# Models

`registry.json` is committed: it records every trained model, its metrics and the
SHA-256 of its checkpoint. The checkpoints (`*.pt`, `*.joblib`) are not. Train them
with the commands in [docs/EXPERIMENTS.md](../../docs/EXPERIMENTS.md) or install a
published set with `python -m app.ml.common.fetch_checkpoints --url <address>` (run in `backend/`).
