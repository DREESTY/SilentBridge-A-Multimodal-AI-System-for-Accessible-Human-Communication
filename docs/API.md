# API

Interactive documentation is served at `/api/docs`, the schema at `/api/openapi.json`.
The base address in development is `http://localhost:8000`.

## Conventions

- `X-Client-Id`: a random ID made by the browser (16 to 64 letters, digits, `-` or `_`).
  Required for history, progress, practice and live signing. The server stores only its hash.
- Errors always look like this:

  ```json
  {"error": {"code": "no_face", "message": "No face was found in this video."}}
  ```

- `429` means a rate limit was reached; `503` means a model isn't installed.
- **Landmark frames** are lists of 150 numbers: x and y for 75 points (33 body, 21 left
  hand, 21 right hand), each relative to the picture's width and height. Points that
  weren't found are zero. `aspect_ratio` is width divided by height.

## Endpoints

| Method | Path | Purpose |
|---|---|---|
| GET | `/api/health` | Service and database state |
| GET | `/api/models/status` | Which models can run, and why not |
| POST | `/api/sign/predict` | One trimmed sign as landmarks |
| POST | `/api/sign/predict-video` | One sign as a video file |
| POST | `/api/sign/stream` | Live signing, in small batches |
| POST | `/api/lipreading/predict` | Silent video to text |
| POST | `/api/multimodal/predict` | Any mix of signing, lips and speech |
| POST | `/api/speech/transcribe` | Recording to text (Whisper) |
| POST | `/api/speech/synthesize` | Text to WAV |
| GET | `/api/learning/vocabulary` | Signs; filter with `search` and `category` |
| GET | `/api/learning/vocabulary/{sign_id}/reference` | Reference landmarks |
| POST | `/api/learning/evaluate` | Score a practice attempt |
| GET | `/api/learning/progress` | Best scores and recent attempts |
| GET | `/api/analytics/metrics` | Every trained model with metrics and history |
| GET | `/api/analytics/model-comparison` | Comparison table per task |
| GET | `/api/analytics/confusion` | Confusion between sign categories |
| GET, POST, DELETE | `/api/history` | Read, save or erase saved text and scores |
| GET | `/api/history/stats` | Number of uses per feature |

## Examples

Read lips from a video:

```bash
curl -F "file=@clip.mp4" http://localhost:8000/api/lipreading/predict
```

Combine inputs. Every part is optional, but at least one is needed:

```bash
curl -F "sign_landmarks=@sign.json;type=text/plain" -F "lip_video=@clip.mp4" -F "audio=@voice.wav" \
  http://localhost:8000/api/multimodal/predict
```

Live signing. Send the frames captured since the last call with their times in seconds:

```json
POST /api/sign/stream
{"session_id": "3f0c…", "frames": [[0.51, 0.22, "…150 numbers"]], "times": [12.04], "aspect_ratio": 1.778}
```

The answer has a `state` (`no_person`, `waiting`, `signing`, `recognised` or `uncertain`),
the `live` guesses, and `committed` when a sign was accepted.
