"""The training loop shared by the sign, lip and fusion trainers.

Provides seeding, device selection, mixed precision on CUDA, gradient clipping,
warm-up plus cosine decay, early stopping, resumable checkpoints and tracking.
"""

from __future__ import annotations

import logging
import math
import random
import time
from collections.abc import Callable
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import yaml

from app.ml.common.checkpoint_manager import load_checkpoint, save_checkpoint

log = logging.getLogger("train")


def load_config(path: str | Path) -> dict:
    with open(path, encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def pick_device(requested: str = "auto") -> torch.device:
    if requested != "auto":
        return torch.device(requested)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


@dataclass
class FitResult:
    history: list[dict]
    best_metric: float
    seconds: float
    best_state: dict


class Tracker:
    """MLflow when installed and enabled; otherwise a no-op."""

    def __init__(self, experiment: str, run_name: str, uri: str | None) -> None:
        self.mlflow = None
        if uri:
            import mlflow

            mlflow.set_tracking_uri(uri)
            mlflow.set_experiment(experiment)
            mlflow.start_run(run_name=run_name)
            self.mlflow = mlflow

    def params(self, values: dict) -> None:
        if self.mlflow:
            self.mlflow.log_params({k: str(v)[:500] for k, v in values.items()})

    def metrics(self, values: dict, step: int | None = None) -> None:
        if self.mlflow:
            numeric = {k: float(v) for k, v in values.items() if isinstance(v, int | float)}
            self.mlflow.log_metrics(numeric, step=step)

    def close(self) -> None:
        if self.mlflow:
            self.mlflow.end_run()


def fit(
    model: torch.nn.Module,
    train_batches: Callable[[int], object],
    steps_per_epoch: int,
    loss_fn: Callable[[torch.nn.Module, object], torch.Tensor],
    validate: Callable[[torch.nn.Module], dict],
    cfg: dict,
    checkpoint: Path,
    monitor: str,
    mode: str = "max",
    device: torch.device | None = None,
    resume: bool = False,
    tracker: Tracker | None = None,
) -> FitResult:
    """Train and restore the best weights. ``train_batches(epoch)`` yields batches."""
    device = device or torch.device("cpu")
    model.to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=cfg["lr"], weight_decay=cfg.get("weight_decay", 0.01)
    )
    total = max(1, cfg["epochs"] * steps_per_epoch)
    warmup = max(1, int(cfg.get("warmup_fraction", 0.05) * total))

    def schedule(step: int) -> float:
        if step < warmup:
            return (step + 1) / warmup
        return 0.02 + 0.98 * 0.5 * (1 + math.cos(math.pi * (step - warmup) / (total - warmup + 1)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, schedule)
    amp = device.type == "cuda" and cfg.get("mixed_precision", True)
    scaler = torch.amp.GradScaler("cuda", enabled=amp)

    sign = 1 if mode == "max" else -1
    best, stale, start_epoch = -math.inf, 0, 0
    history: list[dict] = []
    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    spent = 0.0
    last = checkpoint.with_name(checkpoint.stem + ".last.pt")
    if resume and last.exists():
        state = load_checkpoint(last)
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        best, stale, start_epoch = state["best"], state["stale"], state["epoch"] + 1
        history, best_state, spent = state["history"], state["best_state"], state["seconds"]
        log.info("resumed from epoch %d", start_epoch)

    began = time.time()
    for epoch in range(start_epoch, cfg["epochs"]):
        model.train()
        running, count, epoch_began = 0.0, 0, time.time()
        for batch in train_batches(epoch):
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda") if amp else nullcontext():
                loss = loss_fn(model, batch)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"non-finite loss in epoch {epoch}")
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.get("grad_clip", 1.0))
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            running, count = running + loss.item(), count + 1
        model.eval()
        with torch.inference_mode():
            scores = validate(model)
        row = {
            "epoch": epoch + 1,
            "train_loss": running / max(count, 1),
            **scores,
            "lr": optimizer.param_groups[0]["lr"],
            "seconds": round(time.time() - epoch_began, 1),
        }
        history.append(row)
        log.info(
            " ".join(f"{k}={v:.4g}" if isinstance(v, float) else f"{k}={v}" for k, v in row.items())
        )
        if tracker:
            tracker.metrics(row, step=epoch + 1)
        if sign * scores[monitor] > best:
            best, stale = sign * scores[monitor], 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            stale += 1
        save_checkpoint(
            last,
            {
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
                "best": best,
                "stale": stale,
                "epoch": epoch,
                "history": history,
                "best_state": best_state,
                "seconds": spent + time.time() - began,
            },
        )
        if stale >= cfg.get("patience", 10):
            log.info("early stop after epoch %d", epoch + 1)
            break
    model.load_state_dict(best_state)
    model.eval()
    return FitResult(history, sign * best, spent + time.time() - began, best_state)
