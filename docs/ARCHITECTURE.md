# Architecture

SilentBridge has a Next.js web app, a FastAPI service that runs the models, and a
PostgreSQL database for saved text and practice scores.

```mermaid
flowchart LR
  subgraph browser[Browser]
    cam[Camera] --> mp[MediaPipe body and hand trackers]
    cam --> rec[Silent video recorder]
    mic[Microphone] --> chunks[5 s recordings]
    mp -->|75 points per frame| ui[Next.js pages]
  end
  ui -->|landmark numbers only| sign
  rec -->|video, sound removed| lip
  chunks --> stt
  subgraph api[FastAPI]
    sign[Sign recogniser] --> fuse[Fusion engine]
    lip[Lip reader] --> fuse
    stt[Whisper] --> fuse
    practice[Practice scorer]
    reg[(Model registry)] --> sign & lip & fuse
  end
  fuse --> ui
  api --> db[(PostgreSQL)]
```

## The three paths

**Signing.** MediaPipe runs in the browser, in two workers so the page stays responsive,
and camera pictures stay on the device. A hand counts only where the body model sees a
wrist. Tracking runs on the CPU: on the Iris Xe laptop used for development, the GPU
path spent about 30 seconds compiling before its first frame.
Each frame becomes 75 points (33 body, 21 per hand). The page sends batches about
five times a second to `POST /api/sign/stream`. `StreamDecoder`
([recognizer.py](../backend/app/ml/sign/inference/recognizer.py)) opens a segment
when a hand rises, runs the model on a sliding window, smooths the probabilities,
and commits a sign when the hands drop or when five runs in a row agree. Anything
below the calibrated threshold is returned as `uncertain`, never as a word.

**Lip reading.** The browser records or uploads a video. The recorder is built from
the video track alone. The server reads frames with OpenCV, which has no audio
decoder, crops the mouth, and passes the crops to a visual network with CTC output.
There is no code path from audio to this model.

**Speech.** Whisper transcribes short recordings. It is a separate service used by
the conversation page and as an optional third input to fusion. Output speech uses
the browser's voices, with espeak-ng (Linux) or SAPI (Windows) as a fallback.

## Fusion

`FusionEngine` ([engine.py](../backend/app/ml/fusion/inference/engine.py)) picks one of two methods:

1. The learned fusion model, when both signing and lips are present, both point to
   words it was trained on, and validation chose it.
2. Confidence-weighted log-linear pooling in every other case. A missing input is
   left out. A doubtful input spreads its doubt evenly, so it barely moves the
   result. An input can't rule out a word it has never learned.

Every response lists what each input read, its confidence, its share of the result
and whether the inputs disagree.

## Backend layers

| Layer | Path | Role |
|---|---|---|
| Routes | `backend/app/api/routes` | HTTP only: parsing, limits, status codes |
| Services | `backend/app/services` | One module per feature |
| ML | `backend/app/ml` | Datasets, features, models, training, inference |
| Data | `backend/app/db`, `backend/alembic` | SQLAlchemy models, repositories, migrations |

Training and serving share the same preprocessing functions, so the two can't
drift apart.

### Model registry

`backend/models/registry.json` is committed. It holds each model's metrics,
settings, training history and the SHA-256 of its checkpoint. A model counts as
available only if its file is present and the hash matches. Neural checkpoints load
with `weights_only=True`, so a file can't run code. Users can't supply model files.

### Database

| Table | Contents |
|---|---|
| `users`, `user_preferences` | SHA-256 of a random browser ID; settings |
| `translation_sessions`, `translation_history` | Recognised text, confidence, model |
| `learning_progress`, `practice_attempts` | Best scores and attempts per sign |
| `model_versions`, `model_evaluations` | Copy of the registry for queries |

No names, email addresses, video or audio are stored.

## Security and privacy

- Uploads are checked by size while streaming, by extension, and by whether OpenCV
  or the audio decoder can open them. They live in a temporary folder that is
  removed when the request ends, whether or not it succeeded.
- Rate limits apply per client, with a separate allowance for live signing.
- Errors have one shape and never include file paths or stack traces.
- Landmark input is bounded in length and must be finite numbers.
- The server voice receives text through standard input, never as an argument.

## Decisions worth knowing

- **x and y only.** MediaPipe's depth estimate differs between its Python and
  browser builds, so it is dropped.
- **Resting hands are ignored.** Hands more than 2.2 shoulder widths below the
  shoulders count as absent, in training and in the app. INCLUDE shows signers from
  head to knee, a webcam doesn't. See [EXPERIMENTS.md](EXPERIMENTS.md).
- **HTTP instead of WebSockets.** Small batches over HTTP pass through every proxy
  and host. Session state is a bounded in-memory store, so run one API worker, or
  use sticky sessions.
