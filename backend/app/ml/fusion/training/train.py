"""Train and compare fusion strategies on class-matched INCLUDE + GRID pairs.

    python -m app.ml.fusion.training.train --config configs/fusion.yaml

Methods: sign only, lip only, equal and tuned decision-level pooling, feature
concatenation, and an attention gate. The strategy to serve is picked on
validation pairs, then every method is scored once on test pairs.
"""

from __future__ import annotations

import argparse
import logging
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from app.core.config import get_settings
from app.ml.common.calibration import softmax
from app.ml.common.checkpoint_manager import load_checkpoint, save_checkpoint
from app.ml.common.metrics import bootstrap_ci
from app.ml.common.model_registry import ModelEntry, ModelRegistry, sha256_file
from app.ml.common.training import Tracker, fit, load_config, seed_everything
from app.ml.fusion.architectures.models import build_fusion_model
from app.ml.fusion.training.data import WORDS, Bank, build_lip_bank, build_sign_bank, pair
from app.ml.lipreading.datasets.grid import GridData, split_indices
from app.ml.lipreading.inference.reader import LipReader
from app.ml.sign.datasets.include import SignData
from app.ml.sign.inference.recognizer import SignRecognizer

log = logging.getLogger("train")

# name: (sign quality, lip quality); None means the modality is absent
CONDITIONS = {
    "clean": ("clean", "clean"),
    "sign_degraded": ("degraded", "clean"),
    "lip_degraded": ("clean", "degraded"),
    "both_degraded": ("degraded", "degraded"),
    "sign_missing": (None, "clean"),
    "lip_missing": ("clean", None),
}


@dataclass
class Pairs:
    batch: dict[str, torch.Tensor]
    labels: np.ndarray
    groups: np.ndarray

    @property
    def y(self) -> torch.Tensor:
        return torch.from_numpy(self.labels).long()


def assemble(
    sign: Bank, lip: Bank, count: int, seed: int, use=(True, True), conflict: bool = False
) -> Pairs:
    first, second, labels = pair(sign, lip, count, np.random.default_rng(seed), conflict)
    batch = {
        "sign": torch.from_numpy(sign.embeddings[first]).float() * use[0],
        "sign_scores": torch.from_numpy(sign.scores[first]).float() * use[0],
        "lip": torch.from_numpy(lip.embeddings[second]).float() * use[1],
        "lip_scores": torch.from_numpy(lip.scores[second]).float() * use[1],
        "mask": torch.tensor([use]).expand(count, 2).clone(),
    }
    return Pairs(batch, labels, sign.groups[first])


def concat(parts: list[Pairs]) -> Pairs:
    return Pairs(
        {k: torch.cat([p.batch[k] for p in parts]) for k in parts[0].batch},
        np.concatenate([p.labels for p in parts]),
        np.concatenate([p.groups for p in parts]),
    )


def by_condition(banks: dict, count: int, seed: int) -> dict[str, Pairs]:
    return {
        name: assemble(
            banks["sign"][sign or "clean"],
            banks["lip"][lip or "clean"],
            count,
            seed + k,
            (sign is not None, lip is not None),
        )
        for k, (name, (sign, lip)) in enumerate(CONDITIONS.items())
    }


def pooled(batch: dict[str, torch.Tensor], w_sign: float, w_lip: float) -> np.ndarray:
    """Weighted log-linear pooling. Absent modalities contribute nothing."""
    mask = batch["mask"].float()
    total = w_sign * batch["sign_scores"] * mask[:, :1] + w_lip * batch["lip_scores"] * mask[:, 1:]
    return softmax(total.numpy())


def tune_weights(validation: dict[str, Pairs]) -> tuple[float, float]:
    """Grid search for the pooling weights with the lowest validation loss."""
    grid = np.geomspace(0.05, 2.0, 16)

    def loss(ws: float, wl: float) -> float:
        rows = [
            pooled(p.batch, ws, wl)[np.arange(len(p.labels)), p.labels] for p in validation.values()
        ]
        return float(-np.log(np.concatenate(rows) + 1e-9).mean())

    return min(((float(a), float(b)) for a in grid for b in grid), key=lambda w: loss(*w))


def main() -> None:
    settings = get_settings()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, default=settings.data_dir)
    parser.add_argument("--models-dir", type=Path, default=settings.models_dir)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--mlflow-uri")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    cfg = load_config(args.config)
    seed_everything(cfg["seed"])

    registry = ModelRegistry(args.models_dir)
    sign_entry = registry.select("sign", cfg.get("sign_model", "auto"))
    lip_entry = registry.select("lip", cfg.get("lip_model", "auto"))
    if sign_entry is None or lip_entry is None:
        raise SystemExit("Train a sign model and a lip model first.")
    recognizer = SignRecognizer(registry.resolve(sign_entry))
    reader = LipReader(registry.resolve(lip_entry))
    log.info("encoders: %s and %s", sign_entry.name, lip_entry.name)

    signs = SignData.load(args.data_dir / "processed/include.npz")
    # Same partition the sign encoder was trained with, so its test takes stay unseen.
    sign_parts = signs.partition(cfg["sign_protocol"], cfg["split_seed"])
    lip_cfg = load_checkpoint(registry.resolve(lip_entry))
    grid = GridData.load(
        args.data_dir / "processed/grid", lip_cfg["speakers"] + lip_cfg["unseen_speakers"]
    )
    lip_parts = split_indices(grid, lip_cfg["unseen_speakers"], lip_cfg["split_seed"])

    def banks(sign_split: str, lip_split: str, copies: int, limit: int, seed: int) -> dict:
        return {
            "sign": {
                q: build_sign_bank(
                    recognizer, signs, sign_parts[sign_split], copies, q == "degraded", seed
                )
                for q in ("clean", "degraded")
            },
            "lip": {
                q: build_lip_bank(reader, grid, lip_parts[lip_split], limit, q == "degraded", seed)
                for q in ("clean", "degraded")
            },
        }

    size = cfg["data"]
    train = banks("train", "train", size["sign_copies"], size["lip_train"], 1)
    val = banks("val", "val", size["sign_copies"], size["lip_eval"], 2)
    test = banks("test", "test_unseen", size["sign_copies"], size["lip_eval"], 3)
    for name, group in (("train", train), ("val", val), ("test", test)):
        log.info(
            "%s: %d sign clips, %d lip segments",
            name,
            len(np.unique(group["sign"]["clean"].groups)),
            len(np.unique(group["lip"]["clean"].groups)),
        )

    val_sets = by_condition(val, size["eval_pairs"], 200)
    val_all = concat(list(val_sets.values()))
    hyper = cfg["training"]
    tracker = Tracker("silentbridge-fusion", cfg["name"], args.mlflow_uri)

    def train_batches(epoch: int):
        merged = concat(
            list(by_condition(train, size["train_pairs"], 10_000 + epoch * 10).values())
        )
        order = torch.randperm(len(merged.labels))
        for at in range(0, len(order), hyper["batch_size"]):
            index = order[at : at + hyper["batch_size"]]
            yield {k: v[index] for k, v in merged.batch.items()}, merged.y[index]

    def validate(net) -> dict:
        logits, _ = net(val_all.batch)
        return {
            "val_loss": float(F.cross_entropy(logits, val_all.y)),
            "val_accuracy": float((logits.argmax(1) == val_all.y).float().mean()),
        }

    options = {
        "sign_size": int(train["sign"]["clean"].embeddings.shape[1]),
        "lip_size": int(train["lip"]["clean"].embeddings.shape[1]),
        "classes": len(WORDS),
        "width": cfg["model"]["width"],
        "dropout": cfg["model"]["dropout"],
    }
    learned, histories, seconds = {}, {}, 0.0
    steps = -(-size["train_pairs"] * len(CONDITIONS) // hyper["batch_size"])
    for kind in ("feature_concat", "attention_gate"):
        net = build_fusion_model(kind, **options)
        result = fit(
            net,
            train_batches,
            steps,
            lambda n, b: F.cross_entropy(n(b[0])[0], b[1], label_smoothing=0.05),
            validate,
            hyper,
            args.models_dir / f"{cfg['name']}-{kind}.pt",
            monitor="val_loss",
            mode="min",
            resume=args.resume,
        )
        learned[kind], histories[kind] = net, result.history
        seconds += result.seconds

    weights = tune_weights(val_sets)
    log.info("tuned pooling weights: sign %.2f, lip %.2f", *weights)

    def predict_with(net):
        def run(batch):
            with torch.inference_mode():
                return net(batch)[0].softmax(1).numpy()

        return run

    methods = {
        "sign_only": lambda b: pooled(b, 1.0, 0.0),
        "lip_only": lambda b: pooled(b, 0.0, 1.0),
        "decision_equal": lambda b: pooled(b, 1.0, 1.0),
        "decision_weighted": lambda b: pooled(b, *weights),
        **{kind: predict_with(net) for kind, net in learned.items()},
    }

    def hits(method, pairs: Pairs) -> np.ndarray:
        return (method(pairs.batch).argmax(1) == pairs.labels).astype(float)

    fusers = [m for m in methods if not m.endswith("_only")]
    val_scores = {
        m: float(np.mean([hits(methods[m], p).mean() for p in val_sets.values()])) for m in fusers
    }
    chosen = max(val_scores, key=val_scores.get)
    log.info("validation accuracy %s; serving %s", val_scores, chosen)

    test_sets = by_condition(test, size["eval_pairs"], 300)
    results: dict[str, dict] = {}
    for condition, pairs in test_sets.items():
        absent = {"sign_missing": "sign_only", "lip_missing": "lip_only"}.get(condition)
        results[condition] = {}
        for name, method in methods.items():
            if name == absent:
                continue  # nothing to predict from
            correct = hits(method, pairs)
            low, high = bootstrap_ci(correct, groups=pairs.groups)
            results[condition][name] = {
                "accuracy": round(float(correct.mean()), 4),
                "ci95": [round(low, 4), round(high, 4)],
            }
        log.info("%s: %s", condition, {k: v["accuracy"] for k, v in results[condition].items()})

    # Conflicts: can disagreement between the two recognisers be detected?
    def disagree(pairs: Pairs) -> float:
        sign_top = pairs.batch["sign_scores"].argmax(1)
        return float((sign_top != pairs.batch["lip_scores"].argmax(1)).float().mean())

    clash = assemble(
        test["sign"]["clean"], test["lip"]["clean"], size["eval_pairs"], 400, conflict=True
    )
    metrics = {
        "test": {
            "accuracy": float(np.mean([r[chosen]["accuracy"] for r in results.values()])),
            "samples_per_condition": size["eval_pairs"],
            "sign_clips": int(len(np.unique(test["sign"]["clean"].groups))),
            "lip_segments": int(len(np.unique(test["lip"]["clean"].groups))),
            "conflict_flagged_when_mismatched": disagree(clash),
            "conflict_flagged_when_matched": disagree(test_sets["clean"]),
        },
        "conditions": results,
        "validation": val_scores,
    }
    tracker.params({"chosen": chosen, "sign_weight": weights[0], "lip_weight": weights[1]})
    tracker.metrics({"test_accuracy": metrics["test"]["accuracy"], **val_scores})
    tracker.close()

    file = args.models_dir / f"{cfg['name']}.pt"
    save_checkpoint(
        file,
        {
            "chosen": chosen,
            "words": WORDS,
            "weights": {"sign": weights[0], "lip": weights[1]},
            "options": options,
            "states": {kind: net.state_dict() for kind, net in learned.items()},
            "sign_sha256": sign_entry.sha256,
            "lip_sha256": lip_entry.sha256,
        },
    )
    registry.register(
        ModelEntry(
            name=cfg["name"],
            version=cfg["version"],
            task="fusion",
            architecture=f"{chosen.replace('_', ' ')} (selected from {len(fusers)} strategies)",
            dataset="Class-matched INCLUDE + GRID pairs over 4 shared words",
            trained_at=datetime.now(UTC).isoformat(timespec="seconds"),
            checkpoint=file.name,
            sha256=sha256_file(file),
            metrics=metrics,
            hyperparameters={
                **cfg["model"],
                **hyper,
                "seed": cfg["seed"],
                "words": WORDS,
                "encoders": [sign_entry.name, lip_entry.name],
            },
            history=histories["attention_gate"],
            training_seconds=round(seconds, 1),
            parameters=sum(p.numel() for p in learned["attention_gate"].parameters()),
            serving=True,
        )
    )


if __name__ == "__main__":
    main()
