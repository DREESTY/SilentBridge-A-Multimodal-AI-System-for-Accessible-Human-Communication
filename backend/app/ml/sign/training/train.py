"""Train one sign-recognition model.

    python -m app.ml.sign.training.train --config configs/sign_transformer.yaml

The test split is read once, after the checkpoint, temperature and threshold
have all been fixed on validation data.
"""

from __future__ import annotations

import argparse
import logging
import time
from datetime import UTC, datetime
from pathlib import Path

import joblib
import numpy as np
import torch
from torch.nn import functional as F

from app.core.config import get_settings
from app.ml.common.calibration import fit_temperature, pick_threshold, softmax
from app.ml.common.checkpoint_manager import save_checkpoint
from app.ml.common.metrics import bootstrap_ci, classification_metrics, confusion, measure_latency
from app.ml.common.model_registry import ModelEntry, ModelRegistry, sha256_file
from app.ml.common.training import Tracker, fit, load_config, pick_device, seed_everything
from app.ml.sign.architectures.models import build_sign_model
from app.ml.sign.datasets.include import SignData
from app.ml.sign.preprocessing.features import FEATURES
from app.ml.sign.training.data import PreparedSplit

log = logging.getLogger("train")


def predict_logits(model: torch.nn.Module, x: np.ndarray, device: torch.device) -> np.ndarray:
    out = []
    with torch.inference_mode():
        for at in range(0, len(x), 128):
            out.append(model(torch.from_numpy(x[at : at + 128]).to(device)).float().cpu().numpy())
    return np.concatenate(out)


def baseline_features(x: np.ndarray, samples: int = 8) -> np.ndarray:
    """Fixed-size summary for the forest: ordered samples plus motion statistics."""
    at = np.linspace(0, x.shape[1] - 1, samples).astype(int)
    motion = np.abs(np.diff(x, axis=1)).mean(1)
    return np.concatenate([x[:, at].reshape(len(x), -1), x.mean(1), x.std(1), motion], axis=1)


def final_report(probs: np.ndarray, labels: np.ndarray, classes: int, threshold: float) -> dict:
    report = classification_metrics(labels, probs, classes)
    correct = (probs.argmax(1) == labels).astype(float)
    report["accuracy_ci95"] = list(bootstrap_ci(correct))
    accepted = probs.max(1) >= threshold
    report["accepted_coverage"] = float(accepted.mean())
    report["accepted_precision"] = float(correct[accepted].mean()) if accepted.any() else 0.0
    return report


def train_forest(cfg: dict, train, val, test, classes: int) -> tuple:
    from sklearn.ensemble import RandomForestClassifier

    began = time.time()
    forest = RandomForestClassifier(
        n_estimators=cfg["model"]["trees"],
        max_features="sqrt",
        min_samples_leaf=cfg["model"].get("min_samples_leaf", 1),
        n_jobs=4,
        random_state=cfg["seed"],
    )
    x, y = train.both_views()
    forest.fit(baseline_features(x), y)
    seconds = time.time() - began

    def full(split_x: np.ndarray) -> np.ndarray:
        probs = np.zeros((len(split_x), classes))
        probs[:, forest.classes_] = forest.predict_proba(baseline_features(split_x))
        return probs

    val_x, val_y = val.both_views()
    val_probs, test_x = full(val_x), test.features()
    threshold, _, _ = pick_threshold(val_probs, val_y, cfg["target_precision"])
    forest.n_jobs = 1
    latency = measure_latency(lambda: forest.predict_proba(baseline_features(test_x[:1])), 15, 2)
    webcam_probs = full(test.features(webcam=True))
    return forest, val_probs, full(test_x), webcam_probs, threshold, latency, seconds


def main() -> None:
    settings = get_settings()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, default=settings.data_dir)
    parser.add_argument("--models-dir", type=Path, default=settings.models_dir)
    parser.add_argument("--protocol", choices=["official", "take_disjoint"])
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--epochs", type=int, help="override, for smoke runs")
    parser.add_argument("--mlflow-uri", help="for example sqlite:///mlflow.db")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")

    cfg = load_config(args.config)
    if args.protocol and args.protocol != cfg["protocol"]:
        cfg["protocol"] = args.protocol
        cfg["name"] += f"-{args.protocol.replace('_', '-')}"
    if args.epochs:
        cfg["training"]["epochs"] = args.epochs
    seed_everything(cfg["seed"])
    torch.set_num_threads(cfg.get("threads", 4))
    device = pick_device(cfg.get("device", "auto"))
    log.info("%s on %s", cfg["name"], device)

    data = SignData.load(args.data_dir / "processed/include.npz")
    classes, length = len(data.names), cfg["frames"]
    parts = data.partition(cfg["protocol"], cfg["split_seed"])
    train, val, test = (PreparedSplit(data, parts[k], length) for k in ("train", "val", "test"))
    log.info(
        "%s split: %d train, %d val, %d test", cfg["protocol"], len(train), len(val), len(test)
    )
    tracker = Tracker("silentbridge-sign", cfg["name"], args.mlflow_uri)
    tracker.params({"config": cfg["name"], **cfg["model"], **cfg.get("training", {})})

    history: list[dict] = []
    parameters = None
    if cfg["model"]["kind"] == "random_forest":
        forest, val_probs, test_probs, webcam_probs, threshold, latency, seconds = train_forest(
            cfg, train, val, test, classes
        )
        val_labels = np.concatenate([val.labels, val.labels])
        file = args.models_dir / f"{cfg['name']}.joblib"
        args.models_dir.mkdir(parents=True, exist_ok=True)
        joblib.dump(forest, file, compress=3)
    else:
        kind = cfg["model"]["kind"]
        options = {k: v for k, v in cfg["model"].items() if k != "kind"}
        model = build_sign_model(kind, FEATURES, classes, **options)
        parameters = sum(p.numel() for p in model.parameters())
        hyper = cfg["training"]
        val_x, val_labels = val.both_views()
        val_y = torch.from_numpy(val_labels)

        def loss_fn(net, batch):
            x, y = (t.to(device) for t in batch)
            return F.cross_entropy(net(x), y, label_smoothing=hyper["label_smoothing"])

        def validate(net) -> dict:
            logits = predict_logits(net, val_x, device)
            scores = classification_metrics(val_labels, softmax(logits), classes)
            return {
                "val_loss": float(F.cross_entropy(torch.from_numpy(logits), val_y)),
                "val_accuracy": scores["accuracy"],
                "val_macro_f1": scores["macro_f1"],
            }

        file = args.models_dir / f"{cfg['name']}.pt"
        result = fit(
            model,
            lambda epoch: train.augmented_batches(
                hyper["batch_size"], cfg["seed"] * 100_003 + epoch, cfg.get("augment", {})
            ),
            -(-len(train) // hyper["batch_size"]),
            loss_fn,
            validate,
            hyper,
            file,
            monitor="val_macro_f1",
            device=device,
            resume=args.resume,
            tracker=tracker,
        )
        history, seconds = result.history, result.seconds
        val_logits = predict_logits(model, val_x, device)
        temperature = fit_temperature(val_logits, val_labels)
        val_probs = softmax(val_logits, temperature)
        threshold, _, _ = pick_threshold(val_probs, val_labels, cfg["target_precision"])
        test_x = test.features()
        test_probs = softmax(predict_logits(model, test_x, device), temperature)
        webcam_probs = softmax(
            predict_logits(model, test.features(webcam=True), device), temperature
        )
        model.cpu()
        torch.set_num_threads(1)
        one = torch.from_numpy(test_x[:1])
        with torch.inference_mode():
            latency = measure_latency(lambda: model(one))
        save_checkpoint(
            file,
            {
                "kind": kind,
                "options": options,
                "features": FEATURES,
                "frames": length,
                "names": data.names,
                "temperature": temperature,
                "threshold": threshold,
                "state": model.state_dict(),
            },
        )

    test_report = final_report(test_probs, test.labels, classes, threshold) | latency
    test_report["threshold"] = threshold
    webcam_report = final_report(webcam_probs, test.labels, classes, threshold)
    val_report = final_report(val_probs, val_labels, classes, threshold)
    log.info("test: %s", test_report)
    log.info("webcam view: %s", webcam_report)
    tracker.metrics({f"test_{k}": v for k, v in test_report.items()})
    tracker.close()

    reports = args.models_dir / "predictions"
    reports.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        reports / f"{cfg['name']}.npz",
        val_probs=val_probs.astype(np.float32),
        val_labels=val_labels,
        webcam_probs=webcam_probs.astype(np.float32),
        test_probs=test_probs.astype(np.float32),
        test_labels=test.labels,
        test_index=test.kept,
        confusion=np.array(confusion(test.labels, test_probs.argmax(1), classes), np.int16),
    )
    ModelRegistry(args.models_dir).register(
        ModelEntry(
            name=cfg["name"],
            version=cfg["version"],
            task="sign",
            architecture=cfg["architecture"],
            dataset=f"INCLUDE, {classes} signs, {cfg['protocol'].replace('_', '-')} split",
            trained_at=datetime.now(UTC).isoformat(timespec="seconds"),
            checkpoint=file.name,
            sha256=sha256_file(file),
            metrics={"test": test_report, "webcam": webcam_report, "validation": val_report},
            hyperparameters={**cfg["model"], **cfg.get("training", {}), "seed": cfg["seed"]},
            history=history,
            training_seconds=round(seconds, 1),
            parameters=parameters,
        )
    )


if __name__ == "__main__":
    main()
