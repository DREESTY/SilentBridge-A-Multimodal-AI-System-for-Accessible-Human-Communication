import hashlib
import json
import pickle
from dataclasses import asdict

import numpy as np
import pytest
import torch

from app.ml.common.calibration import fit_temperature, pick_threshold
from app.ml.common.checkpoint_manager import load_checkpoint, save_checkpoint
from app.ml.common.metrics import classification_metrics, edit_distance, word_error_rate
from app.ml.common.model_registry import ModelEntry, ModelRegistry, sha256_file
from app.ml.common.training import fit
from app.ml.fusion.architectures.models import build_fusion_model
from app.ml.fusion.inference.engine import words_in
from app.ml.fusion.inference.pooling import Evidence, pool
from app.ml.lipreading.architectures.models import build_lip_model
from app.ml.lipreading.datasets.grid import GridData, parse_alignment, split_indices
from app.ml.lipreading.inference import ctc
from app.ml.lipreading.preprocessing.mouth import HEIGHT, WIDTH, resample_frames, to_input
from app.ml.sign.architectures.models import build_sign_model
from app.ml.sign.datasets.augment import augment
from app.ml.sign.datasets.include import SignData, load_pose, slug
from app.ml.sign.evaluation.practice import dtw_path, evaluate, prepare
from app.ml.sign.preprocessing import features as F
from tests.conftest import signing_clip

TOLERANCE = {k: (0.2, 0.5) for k in ("position", "handshape", "orientation", "movement")}


# --- sign preprocessing ---------------------------------------------------------------------


def test_features_ignore_camera_position_and_distance():
    clip = signing_clip()
    far = clip.copy()
    seen = np.abs(far).sum(-1) > 0
    far[seen] = far[seen] * 0.5 + 0.2
    a, b = F.clip_to_features(clip, 1.5, 32), F.clip_to_features(far, 1.5, 32)
    assert a.shape == (32, F.FEATURES)
    np.testing.assert_allclose(a, b, atol=2e-3)


def test_short_tracking_gaps_are_filled_and_long_ones_are_not():
    clip = signing_clip(40)
    clip[10:13, F.RIGHT_HAND] = 0
    clip[20:34, F.RIGHT_HAND] = 0
    _, present = F.normalise(clip, 1.0)
    assert present[10:13, 1].all() and not present[20:34, 1].any()


def test_resting_hands_do_not_count_as_signing():
    clip = signing_clip()
    aspect = 1.0
    xy, present = F.normalise(clip, aspect)
    assert present[:, 1].any()
    low = clip.copy()
    shoulders = low[:, [F.LEFT_SHOULDER, F.RIGHT_SHOULDER]]
    width = np.linalg.norm(shoulders[:, 0] - shoulders[:, 1], axis=1).max()
    drop = shoulders[:, :, 1].max() + 3.4 * width - low[:, F.RIGHT_HAND, 1].mean()
    low[:, F.RIGHT_HAND, 1] += drop
    assert not F.normalise(low, aspect)[1][:, 1].any()
    assert F.hands_raised(clip[15], aspect)
    low[:, F.LEFT_HAND] = 0
    assert not F.hands_raised(low[15], aspect)


def test_a_webcam_view_hides_only_what_is_below_its_edge():
    xy, present = F.normalise(signing_clip(), 1.0)
    same, seen = F.hide_below(xy, present, 6.0)
    assert np.array_equal(same, xy) and np.array_equal(seen, present)
    cropped, seen = F.hide_below(xy, present, -5.0)
    assert not seen.any() and not cropped[:, F.RIGHT_HAND].any()


def test_unusable_clips_raise():
    with pytest.raises(F.UnusableLandmarks):
        F.clip_to_features(np.zeros((20, 75, 2)), 1.0, 16)
    with pytest.raises(F.UnusableLandmarks):
        F.clip_to_features(signing_clip(hands=False), 1.0, 16)
    with pytest.raises(ValueError):
        F.normalise(np.full((5, 75, 2), np.nan), 1.0)


def test_mirror_is_its_own_inverse_and_swaps_hands():
    xy, present = F.normalise(signing_clip(), 1.0)
    once = F.mirror(xy, present)
    assert once[1][:, 0].all() and not once[1][:, 1].any()
    twice = F.mirror(*once)
    keep = np.r_[F.BODY, 33:75]
    np.testing.assert_allclose(twice[0][:, keep], xy[:, keep], atol=1e-6)


def test_augmentation_is_reproducible_and_finite():
    xy, present = F.normalise(signing_clip(), 1.0)
    a, b = (augment(xy, present, 32, np.random.default_rng(3), {}) for _ in range(2))
    assert np.isfinite(a).all() and a.shape == (32, F.FEATURES)
    np.testing.assert_array_equal(a, b)


# --- INCLUDE dataset ------------------------------------------------------------------------


def make_data(signs=6, takes=3, clips=4) -> SignData:
    clip = signing_clip(20)
    labels, numbers = [], []
    for s in range(signs):
        for t in range(takes):
            for c in range(clips):
                labels.append(s)
                numbers.append(1000 * s + 100 * t + c)
    n = len(labels)
    return SignData(
        np.concatenate([signing_clip(20, seed=s) for s in labels]),
        np.arange(n + 1) * len(clip),
        np.array(labels),
        np.array([1 if i % 5 == 0 else 0 for i in range(n)]),
        np.array(numbers),
        np.full(n, 1.5, np.float32),
        [{"id": str(i), "label": str(i), "category": "x"} for i in range(signs)],
    )


@pytest.mark.parametrize("protocol", ["official", "take_disjoint"])
def test_partitions_are_disjoint_and_complete(protocol):
    data = make_data()
    parts = data.partition(protocol)
    joined = np.concatenate(list(parts.values()))
    assert len(joined) == len(np.unique(joined)) == len(data.labels)
    assert set(data.labels[parts["train"]]) == set(range(6))


def test_take_disjoint_never_shares_a_recording_take():
    data = make_data()
    parts, takes = data.partition("take_disjoint"), data.takes()
    groups = [set(takes[v]) for v in parts.values()]
    assert not (groups[0] & groups[1] or groups[0] & groups[2] or groups[1] & groups[2])


def test_dataset_round_trip(tmp_path):
    data = make_data()
    data.save(tmp_path / "x.npz")
    again = SignData.load(tmp_path / "x.npz")
    np.testing.assert_array_equal(again.clip(3), data.clip(3))
    assert again.names == data.names


def test_pose_loader_refuses_code_execution():
    class Evil:
        def __reduce__(self):
            return (print, ("owned",))

    with pytest.raises(pickle.UnpicklingError):
        load_pose(pickle.dumps(Evil()))
    good = {"keypoints": np.zeros((3, 75, 3)), "vid_shape": (1080, 1920)}
    points, aspect = load_pose(pickle.dumps(good))
    assert points.shape == (3, 75, 2) and aspect == pytest.approx(16 / 9)


def test_slug():
    assert slug("48. Good Morning") == slug("Good morning") == "good-morning"


# --- models ---------------------------------------------------------------------------------


@pytest.mark.parametrize("kind", ["bilstm", "transformer"])
def test_sign_models_forward(kind):
    model = build_sign_model(kind, F.FEATURES, 9, width=20, layers=1, heads=4).eval()
    x = torch.randn(2, 16, F.FEATURES)
    assert model(x).shape == (2, 9) and model.embed(x).shape == (2, model.embedding_size)


@pytest.mark.parametrize("kind", ["cnn_bilstm", "conv3d_transformer"])
def test_lip_models_forward_any_length(kind):
    model = build_lip_model(kind, ctc.TOKENS, width=16, layers=1).eval()
    for frames in (9, 40):
        crops = np.random.default_rng(0).integers(0, 255, (frames, HEIGHT, WIDTH), dtype=np.uint8)
        x = torch.from_numpy(to_input(crops))[None]
        assert model(x).shape == (1, frames, ctc.TOKENS)


@pytest.mark.parametrize("kind", ["feature_concat", "attention_gate"])
def test_fusion_ignores_the_content_of_a_missing_modality(kind):
    model = build_fusion_model(kind, sign_size=6, lip_size=5, classes=4, width=8).eval()
    batch = {
        "sign": torch.randn(3, 6), "sign_scores": torch.randn(3, 4),
        "lip": torch.randn(3, 5), "lip_scores": torch.randn(3, 4),
        "mask": torch.tensor([[True, False]] * 3),
    }  # fmt: skip
    before, share = model(batch)
    after, _ = model(batch | {"lip": torch.randn(3, 5), "lip_scores": torch.randn(3, 4)})
    torch.testing.assert_close(before, after)
    torch.testing.assert_close(share, torch.tensor([[1.0, 0.0]] * 3))


# --- training loop --------------------------------------------------------------------------


def _fit(tmp_path, epochs, resume=False):
    torch.manual_seed(0)
    x = torch.randn(64, 4)
    y = (x[:, 0] > 0).long()
    model = torch.nn.Linear(4, 2)
    return fit(
        model, lambda _: [(x, y)] * 4, 4,
        lambda m, b: torch.nn.functional.cross_entropy(m(b[0]), b[1]),
        lambda m: {"acc": float((m(x).argmax(1) == y).float().mean())},
        {"epochs": epochs, "lr": 0.05, "patience": 50},
        tmp_path / "m.pt", monitor="acc", resume=resume,
    )  # fmt: skip


def test_training_learns_and_resumes(tmp_path):
    first = _fit(tmp_path, 6)
    assert first.history[-1]["train_loss"] < first.history[0]["train_loss"]
    assert first.best_metric > 0.85
    resumed = _fit(tmp_path, 9, resume=True)
    assert [h["epoch"] for h in resumed.history] == list(range(1, 10))


# --- checkpoints and registry ---------------------------------------------------------------


def test_checkpoints_cannot_run_code(tmp_path):
    class Evil:
        def __reduce__(self):
            return (print, ("owned",))

    torch.save({"x": Evil()}, tmp_path / "evil.pt")
    with pytest.raises(pickle.UnpicklingError):
        load_checkpoint(tmp_path / "evil.pt")


def test_registry_rejects_tampered_and_escaping_files(tmp_path):
    save_checkpoint(tmp_path / "a.pt", {"v": 1})
    registry = ModelRegistry(tmp_path)
    entry = ModelEntry("a", "1", "sign", "", "", "", "a.pt", sha256_file(tmp_path / "a.pt"))
    registry.register(entry)
    assert registry.select("sign").name == "a"
    save_checkpoint(tmp_path / "a.pt", {"v": 2, "more": "bytes"})
    assert ModelRegistry(tmp_path).select("sign") is None
    entry.checkpoint = "../outside.pt"
    with pytest.raises(ValueError):
        registry.resolve(entry)


# --- metrics and calibration ----------------------------------------------------------------


def test_metrics_by_hand():
    assert edit_distance("kitten", "sitting") == 3
    assert word_error_rate(["a b c d"], ["a x d"]) == 0.5
    probs = np.array([[0.9, 0.1], [0.2, 0.8], [0.7, 0.3], [0.4, 0.6]])
    scores = classification_metrics(np.array([0, 1, 1, 1]), probs, 2)
    assert scores["accuracy"] == 0.75
    assert scores["macro_recall"] == pytest.approx((1 + 2 / 3) / 2)


def test_threshold_and_temperature():
    probs = np.array([[0.95, 0.05], [0.9, 0.1], [0.8, 0.2], [0.6, 0.4]])
    threshold, precision, coverage = pick_threshold(probs, np.array([0, 0, 1, 0]), 0.95)
    assert (threshold, precision, coverage) == (0.9, 1.0, 0.5)
    rng = np.random.default_rng(0)
    labels = rng.integers(0, 3, 400)
    logits = np.eye(3)[np.where(rng.random(400) < 0.6, labels, rng.integers(0, 3, 400))] * 9
    assert fit_temperature(logits, labels) > 1.5  # overconfident logits are softened


# --- lip reading ----------------------------------------------------------------------------


def spelled(text: str, noise: float = 1e-4) -> np.ndarray:
    rows = []
    for index in ctc.encode(text):
        for token in (index, ctc.BLANK):
            row = np.full(ctc.TOKENS, noise)
            row[token] = 1
            rows.append(row / row.sum())
    return np.log(np.array(rows, dtype=np.float32))


def test_ctc_decoders_agree_on_clean_input():
    log_probs = spelled("place blue at f nine now")
    assert ctc.greedy_decode(log_probs) == "place blue at f nine now"
    assert ctc.beam_decode(log_probs) == "place blue at f nine now"


def test_beam_search_merges_paths_that_greedy_misses():
    # Classic case: the best single path is blank, the best labelling is "a".
    a, blank = ctc.encode("a")[0], ctc.BLANK
    row = np.full(ctc.TOKENS, 1e-9)
    row[blank], row[a] = 0.6, 0.4
    log_probs = np.log(np.stack([row, row]))
    assert ctc.greedy_decode(log_probs) == "" and ctc.beam_decode(log_probs) == "a"


def test_lexicon_repairs_a_misspelling_and_repeats_survive():
    assert ctc.beam_decode(spelled("gren", 0.02), lexicon=frozenset({"green", "red"})) in {
        "green", "",
    }  # fmt: skip
    assert ctc.beam_decode(spelled("three"), lexicon=frozenset({"three"})) == "three"


def test_word_scores_prefer_the_spoken_word():
    scores = ctc.word_log_likelihoods(spelled("blue"), ["blue", "green", "red", "white"])
    assert scores.argmax() == 0


def test_alignment_and_rate_conversion():
    text = "0 23750 sil\n23750 29500 bin\n29500 34000 blue\n34000 75000 sil"
    assert parse_alignment(text) == [(24, 30, "bin"), (30, 34, "blue")]
    assert len(resample_frames(np.zeros((60, 2, 2)), 30.0)) == 50


def test_lip_splits_share_no_sentence_or_speaker(tmp_path):
    rng = np.random.default_rng(0)
    for speaker in ("s1", "s2", "s9"):
        rows = [
            {"speaker": speaker, "id": str(i), "words": [[0, 5, f"w{rng.integers(60)}"]]}
            for i in range(50)
        ]
        np.save(tmp_path / f"{speaker}.0.npy", np.zeros((50, 2, 2, 2), np.uint8))
        (tmp_path / f"{speaker}.0.json").write_text(json.dumps(rows))
    data = GridData.load(tmp_path, ["s1", "s2", "s9"])
    parts = split_indices(data, ["s9"])
    texts = {k: {data.text(i) for i in v} for k, v in parts.items()}
    assert not texts["train"] & (texts["val"] | texts["test_seen"])
    assert {data.meta[i]["speaker"] for i in parts["test_unseen"]} == {"s9"}
    assert "s9" not in {data.meta[i]["speaker"] for i in parts["train"]}
    assert {data.meta[i]["speaker"] for i in parts["calibration"]} == {"s9"}
    assert sorted(i for v in parts.values() for i in v) == list(range(150))


def test_poor_video_conditions_keep_the_clip_shape():
    from app.ml.lipreading.evaluation.conditions import CONDITIONS

    clip = np.random.default_rng(0).integers(0, 255, (10, HEIGHT, WIDTH), np.uint8)
    for name, change in CONDITIONS.items():
        out = change(clip, np.random.default_rng(1))
        assert out.shape == clip.shape and out.dtype == np.uint8, name
        assert name == "clean" or not np.array_equal(out, clip), name


# --- fusion ---------------------------------------------------------------------------------

WEIGHTS = {"sign": 1.0, "lip": 1.0, "speech": 1.0}


def test_agreement_raises_confidence_and_silence_changes_nothing():
    sign = Evidence("sign", {"red": 0.6, "blue": 0.2}, None, 0.6)
    lip = Evidence("lip", {"red": 0.7}, None, 0.7)
    alone, both = pool([sign], WEIGHTS), pool([sign, lip], WEIGHTS)
    assert both.ranking[0][0] == "red" and both.ranking[0][1] > alone.ranking[0][1]
    ignored = pool([sign, Evidence("lip", {"blue": 0.1}, None, 0.1)], WEIGHTS)
    assert ignored.ranking == alone.ranking and "lip" not in ignored.contributions


def test_conflict_is_flagged_and_the_stronger_side_wins():
    result = pool(
        [Evidence("sign", {"red": 0.9}, None, 0.9), Evidence("lip", {"blue": 0.5}, None, 0.5)],
        WEIGHTS,
    )
    assert result.conflict and result.ranking[0][0] == "red"


def test_a_modality_cannot_veto_words_it_does_not_know():
    sign = Evidence("sign", {"hello": 0.8, "red": 0.1}, None, 0.8)
    lip = Evidence("lip", {"red": 0.4}, frozenset({"red", "blue"}), 0.4)
    assert pool([sign, lip], WEIGHTS).ranking[0][0] == "hello"
    assert pool([], WEIGHTS).ranking == []


def test_transcript_matching_uses_whole_words():
    labels = {"good-morning": "Good Morning", "good": "Good", "he": "He", "red": "Red"}
    assert words_in("Good morning, the RED one", labels) == ["good-morning", "red"]


# --- practice -------------------------------------------------------------------------------


def test_dtw_absorbs_timing_but_not_shape():
    a = np.sin(np.linspace(0, 3, 30))
    b = np.interp(np.linspace(0, 1, 30) ** 1.4, np.linspace(0, 1, 30), a)
    cost = np.abs(a[:, None] - b[None])
    path = dtw_path(cost)
    assert path[0] == (0, 0) and path[-1] == (29, 29)
    assert np.mean([cost[i, j] for i, j in path]) < np.abs(a - b).mean() / 2


def test_practice_scores_and_feedback():
    reference = prepare(signing_clip(seed=1), 1.0)
    same = evaluate(reference, reference, TOLERANCE, 1.0, 1.0)
    assert same.score == 100 and "Close match" in same.feedback[0]
    low = signing_clip(seed=1)
    low[:, F.RIGHT_HAND, 1] += 0.3
    moved = evaluate(prepare(low, 1.0), reference, TOLERANCE, 1.0, 1.0)
    assert moved.score < same.score and any("higher" in f for f in moved.feedback)
    slow = evaluate(reference, reference, TOLERANCE, 4.0, 1.0)
    assert any("slower" in f for f in slow.feedback)


def test_left_handed_signing_is_accepted():
    reference = prepare(signing_clip(seed=1), 1.0)
    result = evaluate(F.mirror(*reference), reference, TOLERANCE, 1.0, 1.0)
    assert result.mirrored and result.score > 90


def test_published_checkpoints_must_match_the_registry(tmp_path, monkeypatch):
    import io

    from app.ml.common import fetch_checkpoints

    good, bad = b"weights", b"tampered"
    models = [
        ModelEntry(
            name=name,
            version="1",
            task="sign",
            architecture="",
            dataset="",
            trained_at="",
            checkpoint=f"{name}.pt",
            sha256=hashlib.sha256(good).hexdigest(),
            serving=True,
        )
        for name in ("a", "b")
    ]
    (tmp_path / "registry.json").write_text(json.dumps({"models": [asdict(m) for m in models]}))
    served = {"https://host/m/a.pt": good, "https://host/m/b.pt": bad}
    monkeypatch.setattr(
        fetch_checkpoints.urllib.request, "urlopen", lambda url, timeout: io.BytesIO(served[url])
    )
    assert fetch_checkpoints.install("https://host/m/", tmp_path) == ["b"]
    assert sorted(p.name for p in tmp_path.iterdir()) == ["a.pt", "registry.json"]
    with pytest.raises(SystemExit):
        fetch_checkpoints.install("http://host/m", tmp_path)


def test_streams_are_brought_to_the_training_frame_rate():
    from app.ml.sign.preprocessing.features import LEFT_HAND, at_reference_rate

    times = np.array([0.0, 0.1, 0.25, 0.4])
    points = np.zeros((4, 75, 2), np.float32)
    points[:, :33, 0] = (1 + times)[:, None]
    points[2:, LEFT_HAND] = 0.5  # the hand appears between the second and third frame
    out = at_reference_rate(times, points)
    assert out.shape == (11, 75, 2)
    np.testing.assert_allclose(out[:, 0, 0], np.linspace(1, 1.4, 11), atol=1e-5)
    assert set(np.unique(out[:, LEFT_HAND])) == {0.0, 0.5}  # never a half-visible hand


def test_missing_lip_speakers_are_an_error(tmp_path):
    from app.ml.lipreading.datasets.grid import GridData

    words = [[2, 5, "bin"], [5, 8, "blue"]]
    np.save(tmp_path / "s1.0.npy", np.zeros((1, 75, 40, 72), np.uint8))
    (tmp_path / "s1.0.json").write_text(json.dumps([{"speaker": "s1", "id": "a", "words": words}]))
    assert GridData.load(tmp_path, ["s1"]).text(0) == "bin blue"
    with pytest.raises(FileNotFoundError, match="s5"):
        GridData.load(tmp_path, ["s1", "s5"])


def test_word_guidance_labels_follow_the_timings():
    from app.ml.lipreading.architectures.models import build_lip_model
    from app.ml.lipreading.inference.ctc import TOKENS, encode
    from app.ml.lipreading.preprocessing.mouth import INPUT_HEIGHT, INPUT_WIDTH
    from app.ml.lipreading.training.train import WORD_IDS, WordSupervised, spoken_words

    spoken = spoken_words([[2, 5, "bin"], [5, 5, "at"]], 10)
    assert spoken.tolist() == [0, 0, *[WORD_IDS["bin"]] * 3, WORD_IDS["at"], 0, 0, 0, 0]
    model = WordSupervised(build_lip_model("cnn_bilstm", TOKENS, width=16, layers=1))
    x = torch.zeros(1, 10, INPUT_HEIGHT, INPUT_WIDTH)
    batch = (x, [encode("at")], torch.from_numpy(spoken)[None])
    model.loss(batch, 1.0, torch.device("cpu")).backward()
    assert model.words.weight.grad.abs().sum() > 0
    assert not any(name.startswith("words") for name in model.net.state_dict())


def test_excerpts_keep_length_and_move_word_timings():
    from app.ml.lipreading.training.train import excerpt

    clip = np.arange(75, dtype=np.uint8)[:, None, None] * np.ones((1, 40, 72), np.uint8)
    words = [[10, 15, "bin"], [15, 20, "blue"], [20, 24, "at"], [24, 30, "f"]]
    for seed in range(20):
        frames, moved = excerpt(clip, words, np.random.default_rng(seed))
        assert frames.shape == clip.shape and 1 <= len(moved) <= 3
        for start, stop, word in moved:
            original = next(w for w in words if w[2] == word)
            assert frames[start, 0, 0] == original[0] and stop - start == original[1] - original[0]


def test_promotion_uses_validation_and_skips_the_leaky_split(tmp_path):
    from app.ml.common.promote import promote

    registry = ModelRegistry(tmp_path)
    for name, val, test in (("a", 0.7, 0.1), ("b", 0.6, 0.9), ("c-official", 0.99, 0.99)):
        metrics = {"validation": {"macro_f1": val}, "test": {"macro_f1": test}}
        registry.register(ModelEntry(name, "1", "sign", "", "", "", "", "", metrics))
    assert promote(registry, "sign") == "a"
    assert registry.get("a").serving and not registry.get("b").serving


def test_word_scores_do_not_depend_on_when_the_model_writes_the_word():
    from app.ml.fusion.training.data import WORDS, lip_evidence
    from app.ml.lipreading.inference.ctc import encode

    class Early:
        """Writes "green" long before the word is spoken, as a Transformer may."""

        def encode(self, crops):
            log_probs = np.full((len(crops), 28), np.log(1e-4), np.float32)
            log_probs[:, 0] = np.log(0.99)
            for k, token in enumerate(encode("green")):
                log_probs[5 + 2 * k, [0, token]] = np.log([1e-4, 0.99])
            return log_probs, np.zeros((len(crops), 4), np.float32)

    _, scores = lip_evidence(Early(), np.zeros((12, 40, 72), np.uint8))
    assert WORDS[int(np.argmax(scores))] == "green"


def test_rough_video_keeps_shape_and_type():
    from app.ml.lipreading.training.train import roughen

    clip = np.random.default_rng(0).integers(0, 255, (20, 40, 72), dtype=np.uint8)
    for seed in range(8):
        rough = roughen(clip, np.random.default_rng(seed))
        assert rough.shape == clip.shape and rough.dtype == np.uint8
        assert not np.array_equal(rough, clip)


def test_short_clips_are_held_to_the_trained_length():
    from app.ml.lipreading.inference.reader import with_still_frames

    clip = np.arange(12, dtype=np.uint8)[:, None, None] * np.ones((1, 40, 72), np.uint8)
    held = with_still_frames(clip)
    assert len(held) == 75 and held[0, 0, 0] == 0 and held[-1, 0, 0] == 11
    assert len(with_still_frames(np.zeros((90, 40, 72), np.uint8))) == 90
