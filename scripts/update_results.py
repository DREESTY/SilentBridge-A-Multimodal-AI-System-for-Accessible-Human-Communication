"""Fill the result tables in the documentation from the model registry.

    python scripts/update_results.py --models-dir backend/models

Every block between ``<!-- results:NAME -->`` and ``<!-- /results -->`` is
rewritten, so published numbers always match the evaluated checkpoints.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FILES = [ROOT / "README.md", *sorted((ROOT / "docs").glob("*.md"))]
PENDING = "*No trained model yet.*"
METHODS = {
    "sign_only": "Signing only",
    "lip_only": "Lips only",
    "decision_equal": "Equal pooling",
    "decision_weighted": "Tuned pooling",
    "feature_concat": "Concatenation",
    "attention_gate": "Attention gate",
}


def table(head: list[str], rows: list[list[str]]) -> str:
    lines = [head, ["---"] * len(head), *rows]
    return "\n".join("| " + " | ".join(line) + " |" for line in lines)


def pct(value: float | None) -> str:
    return "–" if value is None else f"{value * 100:.1f}%"


def span(interval: list[float]) -> str:
    return f"{interval[0] * 100:.1f} to {interval[1] * 100:.1f}%"


def title(model: dict) -> str:
    name = model["name"].removesuffix("-official").split("-", 1)[1]
    names = {
        "bilstm": "BiLSTM",
        "transformer": "Transformer",
        "random-forest": "Random forest",
        "cnn-bilstm": "CNN + BiLSTM",
        "conv3d-transformer": "3D CNN + Transformer",
        "cnn-bilstm-words": "CNN + BiLSTM, fine-tuned",
        "conv3d-transformer-words": "3D CNN + Transformer, fine-tuned",
    }
    return names.get(name, name) + (" (served)" if model["serving"] else "")


def sign(models: list[dict], protocol: str) -> str:
    rows = []
    for m in models:
        if m["task"] != "sign" or m["name"].endswith("-official") != (
            protocol == "official"
        ):
            continue
        t, w = m["metrics"]["test"], m["metrics"]["webcam"]
        scores = [
            t[k]
            for k in ("macro_precision", "macro_recall", "macro_f1", "top5_accuracy")
        ]
        rows.append(
            [
                title(m),
                f"{pct(t['accuracy'])} ({span(t['accuracy_ci95'])})",
                pct(w["accuracy"]),
            ]
            + [pct(s) for s in scores]
            + [f"{t['latency_ms_p50']:.0f} ms"]
        )
    head = "Model|Accuracy (95% interval)|At webcam framing|Precision|Recall|Macro F1|Top 5|Time"
    return table(head.split("|"), rows) if rows else PENDING


def acceptance(models: list[dict]) -> str:
    rows = [
        [
            title(m),
            f"{m['metrics']['test']['threshold']:.2f}",
            pct(m["metrics"]["test"]["accepted_coverage"]),
            pct(m["metrics"]["test"]["accepted_precision"]),
            f"{m['metrics']['test']['ece']:.3f}",
        ]
        for m in models
        if m["task"] == "sign" and not m["name"].endswith("-official")
    ]
    head = [
        "Model",
        "Threshold",
        "Signs answered",
        "Answers that are right",
        "Calibration error",
    ]
    return table(head, rows) if rows else PENDING


def streaming(models: list[dict]) -> str:
    rows = [
        [
            f"{r['fps']:.0f}",
            pct(r["recognised"]),
            pct(r["no_answer"]),
            f"{r['wrong_words_per_clip']:.2f}",
            f"{r['seconds_after_last_hand_median']:.2f} s",
        ]
        for m in models
        if m["task"] == "sign" and m["serving"]
        for r in m["metrics"].get("streaming", {}).get("by_fps", [])
    ]
    head = [
        "Frames per second",
        "Recognised",
        "“Not sure”",
        "Wrong words per sign",
        "Delay",
    ]
    return table(head, rows) if rows else PENDING


def lip(models: list[dict]) -> str:
    rows = []
    for m in models:
        if m["task"] != "lip":
            continue
        for key, label in (("test_seen", "known"), ("test_unseen", "new")):
            t = m["metrics"][key]
            rows.append(
                [
                    title(m),
                    label,
                    f"{pct(t['wer'])} ({span(t['wer_ci95'])})",
                    pct(t["cer"]),
                ]
                + [pct(t["sentence_accuracy"]), pct(t.get("single_word_accuracy"))]
                + [f"{t['loss']:.2f}", str(t["samples"])]
            )
    head = "Model|Speakers|Word error rate (95% interval)|Character error rate"
    head += "|Sentences fully right|Single words right|Loss|Clips"
    return table(head.split("|"), rows) if rows else PENDING


def conditions(models: list[dict]) -> str:
    chosen = [m for m in models if m["task"] == "lip"]
    if not chosen:
        return PENDING
    names = list(chosen[0]["metrics"]["conditions"]["test_seen"])
    columns = [(m, k) for m in chosen for k in ("test_seen", "test_unseen")]
    head = ["Video"] + [
        f"{title(m)}, {'known' if k == 'test_seen' else 'new'}" for m, k in columns
    ]
    rows = [
        [n.replace("_", " ").capitalize()]
        + [pct(m["metrics"]["conditions"][k][n]) for m, k in columns]
        for n in names
    ]
    return table(head, rows)


def fusion(models: list[dict]) -> str:
    model = next((m for m in models if m["task"] == "fusion"), None)
    if model is None:
        return PENDING
    rows = [
        [condition.replace("_", " ").capitalize()]
        + [pct(scores[m]["accuracy"]) if m in scores else "–" for m in METHODS]
        for condition, scores in model["metrics"]["conditions"].items()
    ]
    return table(["Input", *METHODS.values()], rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models-dir", type=Path, default=ROOT / "backend/models")
    args = parser.parse_args()
    models = json.loads(
        (args.models_dir / "registry.json").read_text(encoding="utf-8")
    )["models"]
    blocks = {
        "sign": sign(models, "take_disjoint"),
        "sign-official": sign(models, "official"),
        "acceptance": acceptance(models),
        "streaming": streaming(models),
        "lip": lip(models),
        "conditions": conditions(models),
        "fusion": fusion(models),
    }
    pattern = re.compile(r"(<!-- results:([\w-]+) -->\n).*?(<!-- /results -->)", re.DOTALL)
    for file in FILES:
        text = file.read_text(encoding="utf-8")
        new = pattern.sub(lambda m: f"{m[1]}{blocks[m[2]]}\n{m[3]}", text)
        if new != text:
            file.write_text(new, encoding="utf-8", newline="\n")
            print(f"updated {file.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
