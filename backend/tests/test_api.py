import json
import wave

import numpy as np
import pytest

from tests.conftest import CLIENT, signing_clip


def clip_body(**extra):
    points = signing_clip()
    return {"frames": points.reshape(len(points), -1).tolist(), "aspect_ratio": 1.5, **extra}


def test_health_reports_database(client):
    body = client.get("/api/health").json()
    assert body["status"] == "ok" and body["database"] is True


def test_openapi_lists_required_endpoints(client):
    paths = client.get("/api/openapi.json").json()["paths"]
    required = [
        ("get", "/api/health"), ("get", "/api/models/status"), ("post", "/api/sign/predict"),
        ("post", "/api/sign/stream"), ("post", "/api/lipreading/predict"),
        ("post", "/api/multimodal/predict"), ("post", "/api/speech/transcribe"),
        ("post", "/api/speech/synthesize"), ("get", "/api/learning/vocabulary"),
        ("get", "/api/analytics/metrics"), ("get", "/api/analytics/model-comparison"),
        ("post", "/api/learning/evaluate"), ("get", "/api/history"),
    ]  # fmt: skip
    assert [p for m, p in required if m not in paths.get(p, {})] == []


def test_without_checkpoints_models_are_reported_untrained(client):
    states = {m["task"]: m["state"] for m in client.get("/api/models/status").json()["models"]}
    assert states["sign"] == states["lip"] == "not_trained"
    response = client.post("/api/sign/predict", json=clip_body())
    assert response.status_code == 503
    assert response.json()["error"]["code"] == "model_unavailable"
    assert client.get("/api/analytics/metrics").json()["trained"] is False


def test_sign_prediction_shape(client, models):
    body = client.post("/api/sign/predict", json=clip_body()).json()
    assert len(body["candidates"]) == 5
    assert sum(c["confidence"] for c in body["candidates"]) == pytest.approx(1, abs=0.01)
    assert body["text"] == body["candidates"][0]["label"]


def test_sign_prediction_without_hands_is_explained(client, models):
    points = signing_clip(hands=False)
    body = {"frames": points.reshape(len(points), -1).tolist(), "aspect_ratio": 1.5}
    response = client.post("/api/sign/predict", json=body)
    assert response.status_code == 422 and response.json()["error"]["code"] == "no_hands"


@pytest.mark.parametrize(
    "change",
    [
        {"frames": []},
        {"frames": [[0.1] * 149] * 10},
        {"aspect_ratio": 0},
        {"frames": [[99.0] * 150] * 10},
    ],
)
def test_bad_landmarks_are_rejected(client, models, change):
    response = client.post("/api/sign/predict", json=clip_body() | change)
    assert response.status_code == 422
    assert response.json()["error"]["code"] == "validation_error"


def test_stream_commits_after_hands_drop(client, models):
    signing, rest = signing_clip(30), signing_clip(20, hands=False)
    frames = [*signing, *rest]
    committed, states = [], set()
    for at in range(0, len(frames), 5):
        chunk = frames[at : at + 5]
        body = {
            "session_id": "stream-test-1",
            "frames": [f.reshape(-1).tolist() for f in chunk],
            "times": [(at + i) / 25 for i in range(len(chunk))],
            "aspect_ratio": 1.5,
        }
        update = client.post("/api/sign/stream", json=body, headers=CLIENT).json()
        states.add(update["state"])
        if update["committed"]:
            committed.append(update["committed"]["id"])
    assert committed and "signing" in states


def test_stream_needs_matching_times_and_client(client, models):
    body = clip_body(session_id="stream-test-2", times=[0.0])
    assert client.post("/api/sign/stream", json=body, headers=CLIENT).status_code == 422
    body["times"] = [i / 25 for i in range(40)]
    assert client.post("/api/sign/stream", json=body).status_code == 400


def test_lipreading_rejects_bad_uploads(client, models, video):
    def post(name, data):
        return client.post("/api/lipreading/predict", files={"file": (name, data)})

    assert post("notes.txt", b"hello").status_code == 415
    assert post("fake.mp4", b"not a video at all").status_code == 415
    assert post("empty.mp4", b"").status_code == 422
    assert post("big.mp4", b"\0\0\0\x18ftyp" + b"0" * (2 * 1024 * 1024)).status_code == 413
    broken = post("broken.mp4", b"\0\0\0\x18ftypmp42" + b"0" * 5000)
    assert broken.status_code == 422 and broken.json()["error"]["code"] == "invalid_media"
    assert post("short.avi", video(frames=3).read_bytes()).json()["error"]["code"] == "too_short"
    long = post("long.avi", video(frames=60, fps=10).read_bytes())
    assert long.json()["error"]["code"] == "too_long"


def test_lipreading_without_a_face(client, models, video):
    response = client.post(
        "/api/lipreading/predict", files={"file": ("a.avi", video().read_bytes())}
    )
    assert response.status_code == 422 and response.json()["error"]["code"] == "no_face"


def test_errors_do_not_leak_paths(client, models):
    response = client.post(
        "/api/lipreading/predict", files={"file": ("x.mp4", b"\0\0\0\x18ftypmp42" + b"0" * 99)}
    )
    assert "silentbridge-" not in response.text and "\\" not in response.text


def test_multimodal_needs_input(client):
    assert client.post("/api/multimodal/predict").json()["error"]["code"] == "no_input"


def test_multimodal_survives_one_bad_modality(client, models, video):
    response = client.post(
        "/api/multimodal/predict",
        data={"sign_landmarks": json.dumps(clip_body())},
        files={"lip_video": ("a.avi", video().read_bytes())},
    )
    body = response.json()
    status = {m["modality"]: m["status"] for m in body["modalities"]}
    assert response.status_code == 200
    assert status == {"sign": "used", "lip": "failed", "speech": "not_provided"}
    shares = {m["modality"]: m["contribution"] for m in body["modalities"]}
    assert shares["lip"] == shares["speech"] == 0


def test_vocabulary_search_reference_and_unknown(client):
    body = client.get("/api/learning/vocabulary", params={"search": "good m"}).json()
    assert [i["id"] for i in body["items"]] == ["good-morning"]
    reference = client.get("/api/learning/vocabulary/good-morning/reference").json()
    assert len(reference["frames"][0]) == 150
    missing = client.get("/api/learning/vocabulary/nope/reference")
    assert missing.status_code == 404


def test_practising_the_reference_itself_scores_high_and_is_saved(client):
    reference = client.get("/api/learning/vocabulary/red/reference").json()
    body = {
        "sign_id": "red", "frames": reference["frames"], "aspect_ratio": 1.0,
        "duration_seconds": reference["sign"]["duration_seconds"],
    }  # fmt: skip
    headers = {"X-Client-Id": "practice-client-000001"}
    result = client.post("/api/learning/evaluate", json=body, headers=headers).json()
    assert result["score"] > 95 and result["passed"]
    progress = client.get("/api/learning/progress", headers=headers).json()
    assert progress["signs_practised"] == progress["signs_passed"] == 1


def test_a_slow_camera_does_not_ruin_a_good_attempt(client):
    reference = client.get("/api/learning/vocabulary/red/reference").json()
    seconds = reference["sign"]["duration_seconds"]
    step = max(2, round(len(reference["frames"]) / seconds / 7))  # about 7 frames a second
    body = {
        "sign_id": "red", "frames": reference["frames"][::step], "aspect_ratio": 1.0,
        "duration_seconds": seconds,
    }  # fmt: skip
    headers = {"X-Client-Id": "slow-camera-client-01"}
    assert client.post("/api/learning/evaluate", json=body, headers=headers).json()["score"] > 80


def test_a_lone_weak_input_is_not_a_result():
    from app.ml.fusion.inference.pooling import Evidence
    from app.services.fusion_service import _supported

    weak = Evidence("lip", {"red": 0.5}, None, 0.5, reliable=False)
    strong = Evidence("sign", {"red": 0.9}, None, 0.9)
    agreeing = Evidence("sign", {"red": 0.4, "blue": 0.1}, None, 0.4, reliable=False)
    assert not _supported("red", [weak])
    assert _supported("red", [weak, agreeing]) and _supported("red", [strong])


def test_history_round_trip_and_isolation(client):
    mine, other = {"X-Client-Id": "history-client-00001"}, {"X-Client-Id": "history-client-00002"}
    entry = {"modality": "sign", "text": "Hello", "confidence": 0.9}
    saved = client.post("/api/history", json=entry, headers=mine)
    assert saved.status_code == 201
    assert client.get("/api/history", headers=mine).json()["total"] == 1
    assert client.get("/api/history", headers=other).json()["total"] == 0
    assert client.get("/api/history/stats", headers=mine).json()["counts"]["sign"] == 1
    # A guessed session id must not attach to someone else's session.
    stolen = client.post(
        "/api/history", json=entry | {"session_id": saved.json()["session_id"]}, headers=other
    )
    assert stolen.json()["session_id"] != saved.json()["session_id"]
    assert client.delete("/api/history", headers=mine).status_code == 204
    assert client.get("/api/history", headers=mine).json()["total"] == 0


def test_history_requires_a_valid_client_id(client):
    assert client.get("/api/history").status_code == 400
    assert client.get("/api/history", headers={"X-Client-Id": "short"}).status_code == 400


def test_cors_allows_only_configured_origins(client):
    ok = client.get("/api/health", headers={"Origin": "http://localhost:3000"})
    assert ok.headers["access-control-allow-origin"] == "http://localhost:3000"
    bad = client.get("/api/health", headers={"Origin": "https://evil.example"})
    assert "access-control-allow-origin" not in bad.headers


def test_audio_is_decoded_to_16_khz_mono(tmp_path):
    from app.services.speech_service import decode_audio

    rate = 22050
    tone = np.sin(2 * np.pi * 440 * np.arange(rate * 2) / rate) * 16000
    path = tmp_path / "tone.wav"
    with wave.open(str(path), "wb") as out:
        out.setnchannels(2)
        out.setsampwidth(2)
        out.setframerate(rate)
        out.writeframes(np.repeat(tone.astype("<i2"), 2).tobytes())
    audio = decode_audio(path)
    assert abs(len(audio) - 32000) < 200
    assert np.abs(np.fft.rfft(audio[:16000])).argmax() == 440
    assert 0.4 < np.abs(audio).max() < 0.6


def test_transcription_rejects_non_audio(client):
    response = client.post("/api/speech/transcribe", files={"file": ("a.wav", b"nope")})
    assert response.status_code == 415


def test_synthesis_validation(client):
    assert client.post("/api/speech/synthesize", json={"text": "   "}).status_code == 422
    assert client.post("/api/speech/synthesize", json={"text": "x" * 501}).status_code == 422
