"""Train a visual speech model with CTC.

    python -m app.ml.lipreading.training.train --config configs/lip_cnn_bilstm.yaml

Validation and ``test_seen`` contain sentences never trained on; ``test_unseen``
contains speakers never trained on. Audio is not used anywhere.
"""

from __future__ import annotations

import argparse
import logging
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from app.core.config import get_settings
from app.ml.common.checkpoint_manager import load_checkpoint, save_checkpoint
from app.ml.common.metrics import (
    bootstrap_ci,
    char_error_rate,
    edit_distance,
    measure_latency,
    word_error_rate,
)
from app.ml.common.model_registry import ModelEntry, ModelRegistry, sha256_file
from app.ml.common.training import Tracker, fit, load_config, pick_device, seed_everything
from app.ml.lipreading.architectures.models import build_lip_model
from app.ml.lipreading.datasets.grid import LEXICON, GridData, split_indices
from app.ml.lipreading.evaluation.conditions import CONDITIONS
from app.ml.lipreading.inference.ctc import (
    BLANK,
    TOKENS,
    beam_decode,
    encode,
    greedy_decode,
    path_confidence,
)
from app.ml.lipreading.preprocessing.mouth import (
    HEIGHT,
    INPUT_HEIGHT,
    INPUT_WIDTH,
    WIDTH,
    to_input,
)

log = logging.getLogger("train")
WORD_IDS = {word: k + 1 for k, word in enumerate(sorted(LEXICON))}


def augment(
    frames: np.ndarray, spoken: np.ndarray, rng: np.random.Generator
) -> tuple[np.ndarray, np.ndarray]:
    """A varied copy of a clip, with the word labels moved along in time."""
    top = int(rng.integers(0, HEIGHT - INPUT_HEIGHT + 1))
    left = int(rng.integers(0, WIDTH - INPUT_WIDTH + 1))
    x = to_input(frames, top, left)
    if rng.random() < 0.5:
        x = x[:, :, ::-1]
    x = x * rng.uniform(0.85, 1.15) + rng.uniform(-0.15, 0.15)
    if rng.random() < 0.5:  # repeat or skip frames to vary speaking rate
        time = np.sort(rng.uniform(0, len(x) - 1, len(x))) * 0.5 + np.arange(len(x)) * 0.5
        index = np.rint(time).astype(int)
        x, spoken = x[index], spoken[index]
    if rng.random() < 0.5:  # hide a short span so context has to fill it in
        size = int(rng.integers(1, 7))
        at = int(rng.integers(0, len(x) - size))
        x = x.copy()
        x[at : at + size] = 0
    return np.ascontiguousarray(x, dtype=np.float32), spoken


def excerpt(
    clip: np.ndarray, words: list, rng: np.random.Generator, longest: int = 3
) -> tuple[np.ndarray, list]:
    """One to three neighbouring words between still frames, as long as the clip.

    People may say a single word to the app. Trained on whole sentences only, the
    network expects every clip to open with a command verb.
    """
    count = int(rng.integers(1, min(longest, len(words)) + 1))
    first = int(rng.integers(0, len(words) - count + 1))
    chosen = words[first : first + count]
    start, stop = max(0, chosen[0][0] - 3), min(len(clip), chosen[-1][1] + 3)
    piece = clip[start:stop]
    before = int(rng.integers(0, len(clip) - len(piece) + 1))
    after = len(clip) - len(piece) - before
    frames = np.concatenate(
        [np.repeat(piece[:1], before, 0), piece, np.repeat(piece[-1:], after, 0)]
    )
    return frames, [[a - start + before, b - start + before, w] for a, b, w in chosen]


def roughen(frames: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """A shaky or dim, noisy copy, so poor webcams are not a complete surprise."""
    if rng.random() < 0.5:
        reach = int(rng.integers(1, 5))
        moves = rng.integers(-reach, reach + 1, (len(frames), 2))
        padded = np.pad(frames, ((0, 0), (reach, reach), (reach, reach)), mode="edge")
        height, width = frames.shape[1:]
        return np.stack(
            [
                f[reach + dy : reach + dy + height, reach + dx : reach + dx + width]
                for f, (dy, dx) in zip(padded, moves, strict=True)
            ]
        )
    light = rng.uniform(0.2, 0.8)
    noisy = frames * light + rng.normal(0, rng.uniform(1, 6), frames.shape)
    return np.clip(noisy, 0, 255).astype(np.uint8)


def single_word_accuracy(model, data: GridData, indices: np.ndarray, device) -> float:
    """Share of words read correctly when shown alone, out of the whole vocabulary."""
    rng, right = np.random.default_rng(7), 0
    with torch.inference_mode():
        for at in range(0, len(indices), 32):
            clips, truth = [], []
            for i in indices[at : at + 32]:
                words = data.meta[i]["words"]
                word = words[int(rng.integers(len(words)))]
                frames, _ = excerpt(data.clip(i), [word], rng, longest=1)
                clips.append(to_input(frames))
                truth.append(word[2])
            rows = model(torch.from_numpy(np.stack(clips)).to(device)).float().log_softmax(-1).cpu()
            right += sum(
                beam_decode(r, lexicon=LEXICON) == w
                for r, w in zip(rows.numpy(), truth, strict=True)
            )
    return right / len(indices)


def spoken_words(words: list, frames: int) -> np.ndarray:
    """Which word is being said in each frame. Zero is silence."""
    out = np.zeros(frames, dtype=np.int64)
    for start, stop, word in words:
        out[start : max(stop, start + 1)] = WORD_IDS[word]
    return out


class WordSupervised(nn.Module):
    """Adds a per-frame word classifier used only as extra guidance in training.

    CTC alone has to discover where words are, which takes many epochs on a small
    dataset. GRID provides word timings, so this head shows it. It is thrown away
    afterwards: the saved model is ``net``.
    """

    def __init__(self, net: nn.Module) -> None:
        super().__init__()
        self.net = net
        self.words = nn.Linear(net.embedding_size, len(WORD_IDS) + 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)

    def loss(self, batch, weight: float, device) -> torch.Tensor:
        x, targets, spoken = batch
        hidden = self.net.embed(x.to(device))
        guide = F.cross_entropy(self.words(hidden).flatten(0, 1), spoken.to(device).flatten())
        return ctc(self.net.head(hidden), targets) + weight * guide


def batches(
    data: GridData,
    indices: np.ndarray,
    size: int,
    seed: int,
    excerpts: float = 0.0,
    rough: float = 0.0,
):
    rng = np.random.default_rng(seed)
    order = rng.permutation(indices)
    for at in range(0, len(order) - size + 1, size):
        index = order[at : at + size]
        rows, texts = [], []
        for i in index:
            clip, words = data.clip(i), data.meta[i]["words"]
            if rng.random() < excerpts:
                clip, words = excerpt(clip, words, rng)
            if rng.random() < rough:
                clip = roughen(clip, rng)
            rows.append(augment(clip, spoken_words(words, len(clip)), rng))
            texts.append(" ".join(w for *_, w in words))
        x, spoken = (torch.from_numpy(np.stack(part)) for part in zip(*rows, strict=True))
        yield x, [encode(text) for text in texts], spoken


def ctc(logits: torch.Tensor, targets: list[list[int]]) -> torch.Tensor:
    batch, frames = logits.shape[:2]
    return F.ctc_loss(
        logits.log_softmax(-1).transpose(0, 1),
        torch.tensor([t for row in targets for t in row]),
        torch.full((batch,), frames),
        torch.tensor([len(row) for row in targets]),
        blank=BLANK,
        zero_infinity=True,
    )


def run(
    model, data: GridData, indices: np.ndarray, device, condition: str = "clean"
) -> tuple[list[np.ndarray], float]:
    rows, losses = [], []
    change, rng = CONDITIONS[condition], np.random.default_rng(7)
    with torch.inference_mode():
        for at in range(0, len(indices), 32):
            index = indices[at : at + 32]
            x = torch.from_numpy(np.stack([to_input(change(data.clip(i), rng)) for i in index]))
            x = x.to(device)
            logits = model(x).float()
            losses.append(ctc(logits, [encode(data.text(i)) for i in index]).item() * len(index))
            rows += list(logits.log_softmax(-1).cpu().numpy())
    return rows, sum(losses) / len(indices)


def report(rows: list[np.ndarray], refs: list[str], speakers: list[str]) -> dict:
    greedy = [greedy_decode(r) for r in rows]
    beam = [beam_decode(r, lexicon=LEXICON) for r in rows]
    per_clip = np.array(
        [
            edit_distance(ref.split(), hyp.split()) / len(ref.split())
            for ref, hyp in zip(refs, beam, strict=True)
        ]
    )
    speaker = np.array(speakers)
    return {
        "wer": word_error_rate(refs, beam),
        "wer_ci95": list(bootstrap_ci(per_clip)),
        "cer": char_error_rate(refs, beam),
        "wer_greedy": word_error_rate(refs, greedy),
        "cer_greedy": char_error_rate(refs, greedy),
        "sentence_accuracy": float(np.mean([a == b for a, b in zip(refs, beam, strict=True)])),
        "samples": len(refs),
        "wer_by_speaker": {
            s: round(float(per_clip[speaker == s].mean()), 4) for s in sorted(set(speakers))
        },
    }


def fit_calibration(rows: list[np.ndarray], refs: list[str]) -> dict:
    from sklearn.isotonic import IsotonicRegression

    raw = np.array([path_confidence(r) for r in rows])
    accuracy = [
        max(0.0, 1 - edit_distance(ref.split(), hyp.split()) / len(ref.split()))
        for ref, hyp in zip(refs, (beam_decode(r, lexicon=LEXICON) for r in rows), strict=True)
    ]
    model = IsotonicRegression(y_min=0, y_max=1, out_of_bounds="clip").fit(raw, accuracy)
    x = np.linspace(raw.min(), raw.max(), 24)
    return {"x": x.tolist(), "y": model.predict(x).tolist()}


def main() -> None:
    settings = get_settings()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, default=settings.data_dir)
    parser.add_argument("--models-dir", type=Path, default=settings.models_dir)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--epochs", type=int, help="override, for smoke runs")
    parser.add_argument("--mlflow-uri")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")

    cfg = load_config(args.config)
    hyper = cfg["training"]
    if args.epochs:
        hyper["epochs"] = args.epochs
    seed_everything(cfg["seed"])
    torch.set_num_threads(cfg.get("threads", 4))
    device = pick_device(cfg.get("device", "auto"))

    speakers = cfg["speakers"] + cfg["unseen_speakers"]
    data = GridData.load(args.data_dir / "processed/grid", speakers)
    splits = split_indices(data, cfg["unseen_speakers"], cfg["split_seed"])
    log.info("%s on %s: %s", cfg["name"], device, {k: len(v) for k, v in splits.items()})

    options = {k: v for k, v in cfg["model"].items() if k != "kind"}
    model = build_lip_model(cfg["model"]["kind"], TOKENS, **options)
    if cfg.get("start_from"):
        first = load_checkpoint(args.models_dir / f"{cfg['start_from']}.pt")
        if first["speakers"] != cfg["speakers"] or first["split_seed"] != cfg["split_seed"]:
            raise SystemExit("The starting model was trained on a different split.")
        model.load_state_dict(first["state"])
    val_refs = [data.text(i) for i in splits["val"]]

    def validate(net) -> dict:
        rows, loss = run(net, data, splits["val"], device)
        text = [greedy_decode(r) for r in rows]
        scores = {
            "val_loss": loss,
            "val_wer": word_error_rate(val_refs, text),
            "val_cer": char_error_rate(val_refs, text),
        }
        if cfg["excerpts"]:
            alone = single_word_accuracy(net, data, splits["val"], device)
            scores["val_error"] = (scores["val_wer"] + 1 - alone) / 2
        return scores

    tracker = Tracker("silentbridge-lip", cfg["name"], args.mlflow_uri)
    tracker.params({"config": cfg["name"], **cfg["model"], **hyper})
    file = args.models_dir / f"{cfg['name']}.pt"
    guided = WordSupervised(model)
    result = fit(
        guided,
        lambda epoch: batches(
            data,
            splits["train"],
            hyper["batch_size"],
            cfg["seed"] * 100_003 + epoch,
            cfg["excerpts"],
            cfg["rough_video"],
        ),
        len(splits["train"]) // hyper["batch_size"],
        lambda net, batch: net.loss(batch, cfg["word_guidance"], device),
        validate,
        hyper,
        file,
        monitor="val_error" if cfg["excerpts"] else "val_cer",
        mode="min",
        device=device,
        resume=args.resume,
        tracker=tracker,
    )

    # Every user is a new speaker, so confidence is calibrated on one.
    held = splits["calibration"]
    calibration = fit_calibration(run(model, data, held, device)[0], [data.text(i) for i in held])
    metrics = {}
    for split in ("val", "test_seen", "test_unseen"):
        index = splits[split]
        rows, loss = run(model, data, index, device)
        metrics[split] = report(
            rows, [data.text(i) for i in index], [data.meta[i]["speaker"] for i in index]
        ) | {"loss": loss, "single_word_accuracy": single_word_accuracy(model, data, index, device)}
        log.info("%s: %s", split, metrics[split])
    metrics["conditions"] = {}
    for speakers_kind in ("test_seen", "test_unseen"):
        index = splits[speakers_kind][:200]
        refs = [data.text(i) for i in index]
        metrics["conditions"][speakers_kind] = {
            name: word_error_rate(
                refs,
                [beam_decode(r, lexicon=LEXICON) for r in run(model, data, index, device, name)[0]],
            )
            for name in CONDITIONS
        }
    log.info("conditions: %s", metrics["conditions"])
    model.cpu()
    torch.set_num_threads(1)
    one = torch.from_numpy(to_input(data.clip(splits["val"][0])))[None]
    with torch.inference_mode():
        metrics["test_seen"] |= measure_latency(lambda: model(one), 15, 3)
    tracker.metrics(
        {f"{s}_{k}": v for s, m in metrics.items() if s != "conditions" for k, v in m.items()}
    )
    tracker.close()

    save_checkpoint(
        file,
        {
            "kind": cfg["model"]["kind"],
            "options": options,
            "tokens": TOKENS,
            "lexicon": sorted(LEXICON),
            "calibration": calibration,
            "speakers": cfg["speakers"],
            "unseen_speakers": cfg["unseen_speakers"],
            "split_seed": cfg["split_seed"],
            "state": model.state_dict(),
        },
    )
    ModelRegistry(args.models_dir).register(
        ModelEntry(
            name=cfg["name"],
            version=cfg["version"],
            task="lip",
            architecture=cfg["architecture"],
            dataset=f"GRID, trained on {len(cfg['speakers'])} speakers, video only",
            trained_at=datetime.now(UTC).isoformat(timespec="seconds"),
            checkpoint=file.name,
            sha256=sha256_file(file),
            metrics=metrics,
            hyperparameters={**cfg["model"], **hyper, "seed": cfg["seed"]},
            history=result.history,
            training_seconds=round(result.seconds, 1),
            parameters=sum(p.numel() for p in model.parameters()),
        )
    )


if __name__ == "__main__":
    main()
