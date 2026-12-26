<div align="center">

<img src="frontend/app/icon.svg" width="72" alt="">

# SilentBridge

**Signing, lip reading and speech, turned into text you can read, edit and speak.**

[![CI](https://github.com/DREESTY/SilentBridge-A-Multimodal-AI-System-for-Accessible-Human-Communication/actions/workflows/ci.yml/badge.svg)](https://github.com/DREESTY/SilentBridge-A-Multimodal-AI-System-for-Accessible-Human-Communication/actions/workflows/ci.yml)
[![Licence: MIT](https://img.shields.io/badge/licence-MIT-2f5d50.svg)](LICENSE)

![The SilentBridge home page](docs/images/landing.png)

</div>

> **Predictions are assistive and can be wrong.** Don't use SilentBridge for medical,
> legal or emergency communication. Ask for a qualified interpreter.

**Contents:** [Overview](#overview) · [Problem](#the-problem) · [Objectives](#objectives) ·
[Features](#features) · [Architecture](#architecture) · [Stack](#technology) ·
[Methods](#machine-learning-methods) · [Datasets](#datasets) · [Setup](#setup) ·
[Variables](#environment-variables) · [Training](#training) · [Results](#results) ·
[API](#api) · [Screenshots](#screenshots) · [Deployment](#deployment) ·
[Tests](#tests) · [Limitations](#limitations) · [Future work](#future-work) ·
[References](#references) · [Acknowledgements](#acknowledgements)

## Overview

SilentBridge is a web app and a set of trained models for people who sign, lip-read or
speak and want to understand each other. It recognises single signs of Indian Sign
Language (ISL) from a webcam, reads short sentences from silent video, transcribes
speech, combines these inputs by confidence, and teaches signs with feedback.

## The problem

Most hearing people don't sign, and interpreters aren't always there. Tools that try to
help often use one input and present every guess as fact. A camera sees poorly in the
dark, a microphone fails in noise, and a wrong word stated with confidence is worse
than none.

## Objectives

1. Recognise dynamic ISL signs live on an ordinary laptop, without a GPU.
2. Read lips from pictures alone. No audio reaches that model.
3. Combine inputs by how reliable each one is, including missing and contradictory ones.
4. Say "not sure" instead of guessing.
5. Measure honestly: no recording shared between training and test, and results for
   webcam framing, unseen speakers and poor video.

## Features

| Page | What it does |
|---|---|
| **Sign translator** | Live recognition of 262 ISL signs, confidence, alternatives, an editable sentence, speech output, history |
| **Lip reading** | Upload a video or record one without sound, see the tracked mouth, copy or save the text |
| **Combined input** | Signing and lip reading together, with each input's share and a warning when they disagree |
| **Conversation** | Two-way chat: signs and typing on one side, transcribed speech on the other |
| **Learn ISL** | Dictionary with moving reference figures, categories, random practice, webcam scoring with specific feedback, progress |
| **Model insights** | Measured accuracy, confusion, speed and training curves, read from the model registry |
| **Dashboard** | Recent activity, progress, model status, and controls to stop saving or delete everything |

Works without an account, in light and dark, by keyboard, and on phones.

## Architecture

```mermaid
flowchart LR
  subgraph browser[Browser, Next.js]
    cam[Camera] --> mp[MediaPipe landmarks]
    cam --> rec[Silent recording]
    mic[Microphone] --> chunk[5 s recordings]
  end
  subgraph api[FastAPI]
    sign[Sign recogniser<br>BiLSTM or Transformer]
    lip[Lip reader<br>CNN and CTC]
    stt[Whisper]
    fuse[Confidence-aware fusion]
    learn[Practice scorer, DTW]
  end
  mp -->|coordinates only| sign & learn
  rec --> lip
  chunk --> stt
  sign & lip & stt --> fuse --> text[Text] --> tts[Speech output]
  api --> db[(PostgreSQL)]
```

Camera pictures stay in the browser while signing. Details:
[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

## Technology

| Part | Tools |
|---|---|
| Web app | Next.js 16, React 19, TypeScript, Tailwind CSS, Radix (shadcn/ui pattern), Motion, Lucide |
| API | FastAPI, Pydantic, SQLAlchemy, Alembic, PostgreSQL (SQLite for development) |
| Models | PyTorch, scikit-learn, MediaPipe, OpenCV, faster-whisper |
| Experiments | MLflow, YAML settings, a file-based model registry with SHA-256 checks |
| Quality | pytest, Vitest, Testing Library, Playwright, Ruff, GitHub Actions, Docker |

## Machine learning methods

**Signs.** Each frame has 75 landmarks, centred on the shoulders and scaled by their
width, plus hand shape, orientation and motion features. Three models are compared: a
random forest on summary statistics, a BiLSTM with attention pooling, and a
Transformer. Live, a decoder finds where a sign starts and ends, smooths predictions,
and commits a word only above a threshold set on validation data.

**Lip reading.** The mouth is found, levelled and cropped in each frame. A CNN with a
BiLSTM is compared with a 3D CNN with a Transformer. Both use CTC and a beam search
limited to known words.

**Fusion.** Signing only, lips only, equal pooling, tuned pooling, feature
concatenation and an attention gate are compared with clear, degraded and missing
inputs. The method served is chosen on validation data.

**Practice.** Dynamic time warping aligns an attempt with real recordings and scores
position, handshape, orientation and movement against how much signers naturally vary.
Signs that can't be told apart reliably this way say so instead of giving a score.

Model cards: [sign](docs/MODEL_CARD_SIGN.md), [lip reading](docs/MODEL_CARD_LIP.md),
[fusion](docs/MODEL_CARD_FUSION.md).

## Datasets

| Dataset | Licence | Use |
|---|---|---|
| [INCLUDE](https://zenodo.org/records/4010759), 262 ISL signs | CC BY 4.0 | Signs, practice |
| [GRID](https://zenodo.org/records/3625687), 5 of its speakers | CC BY 4.0 | Lip reading, fusion |

iSign, LRS2 and AV-HuBERT were studied and left out for access or licence reasons.
[docs/DATASETS.md](docs/DATASETS.md) explains why, and describes a **leak in INCLUDE's
published split** that we found and removed.

## Setup

Needs Python 3.12 and Node 22. On Windows, run the scripts in Git Bash.

```bash
git clone https://github.com/DREESTY/SilentBridge-A-Multimodal-AI-System-for-Accessible-Human-Communication.git silentbridge
cd silentbridge
scripts/setup.sh
```

The script prints the two commands that start the API and the web app. With Docker
instead: `docker compose up --build`. Then open <http://localhost:3000>.

Checkpoints aren't in git. Train them as shown below, or
[install published ones](docs/DEPLOYMENT.md#publish-the-checkpoints). Without them, the
app starts and tells you which models are missing.

## Environment variables

| Variable | Purpose |
|---|---|
| `NEXT_PUBLIC_API_URL` | Address of the API, used by the web app |
| `SILENTBRIDGE_DATABASE_URL` | PostgreSQL address. SQLite if unset |
| `SILENTBRIDGE_CORS_ORIGINS` | Web addresses allowed to call the API |
| `SILENTBRIDGE_MODELS_DIR`, `SILENTBRIDGE_DATA_DIR` | Where checkpoints and datasets live |

All of them: [backend/.env.example](backend/.env.example) and
[frontend/.env.example](frontend/.env.example).

## Training

```bash
export SILENTBRIDGE_DATA_DIR=$PWD/data
scripts/download_data.sh 1 2 3 4 5
python scripts/preprocess.py sign
python scripts/preprocess.py lip --speakers 1 2 3 4 5
scripts/run_sign_experiments.sh
scripts/run_lip_experiments.sh          # lip reading, then fusion
```

Run a script again after an interruption, with `--resume` for the sign models. A GPU is used if there is one; every
result here comes from a laptop CPU.

## Results

All figures are measured on recordings kept out of training, and are written into these
tables from the model registry. Methods and more tables:
[docs/EXPERIMENTS.md](docs/EXPERIMENTS.md).

**Signs.** 260 signs, 880 recordings, none sharing a session with the training data.

<!-- results:sign -->
| Model | Accuracy (95% interval) | At webcam framing | Precision | Recall | Macro F1 | Top 5 | Time |
| --- | --- | --- | --- | --- | --- | --- | --- |
| BiLSTM | 69.9% (66.8 to 73.0%) | 69.1% | 66.7% | 71.2% | 65.9% | 90.7% | 12 ms |
| Random forest | 58.3% (55.1 to 61.4%) | 56.0% | 55.4% | 60.9% | 53.4% | 83.5% | 89 ms |
| Transformer (served) | 76.9% (74.2 to 79.8%) | 75.3% | 75.0% | 77.2% | 73.1% | 94.9% | 13 ms |
<!-- /results -->

The app adds a word only when it is confident, and otherwise offers three suggestions:

<!-- results:acceptance -->
| Model | Threshold | Signs answered | Answers that are right | Calibration error |
| --- | --- | --- | --- | --- |
| BiLSTM | 0.81 | 55.6% | 87.1% | 0.084 |
| Random forest | 0.29 | 28.0% | 81.7% | 0.340 |
| Transformer (served) | 0.64 | 68.5% | 89.1% | 0.047 |
<!-- /results -->

**Lip reading.** Lower is better. "New" is a speaker the model has never seen.

<!-- results:lip -->
| Model | Speakers | Word error rate (95% interval) | Character error rate | Sentences fully right | Single words right | Loss | Clips |
| --- | --- | --- | --- | --- | --- | --- | --- |
| CNN + BiLSTM | known | 7.2% (6.2 to 8.4%) | 3.0% | 63.3% | 0.0% | 0.10 | 319 |
| CNN + BiLSTM | new | 46.4% (44.9 to 47.9%) | 32.9% | 3.4% | 0.0% | 1.33 | 834 |
| CNN + BiLSTM, fine-tuned | known | 9.2% (7.9 to 10.3%) | 3.7% | 54.2% | 24.5% | 0.14 | 319 |
| CNN + BiLSTM, fine-tuned | new | 56.4% (54.8 to 58.1%) | 39.6% | 1.7% | 12.1% | 1.57 | 834 |
| 3D CNN + Transformer | known | 7.5% (6.4 to 8.6%) | 2.9% | 60.2% | 0.0% | 0.08 | 319 |
| 3D CNN + Transformer | new | 29.6% (28.3 to 30.9%) | 20.1% | 15.8% | 0.0% | 0.85 | 834 |
| 3D CNN + Transformer, fine-tuned (served) | known | 8.8% (7.6 to 10.0%) | 3.3% | 54.9% | 48.3% | 0.09 | 319 |
| 3D CNN + Transformer, fine-tuned (served) | new | 34.7% (33.2 to 36.1%) | 23.9% | 9.7% | 21.2% | 0.94 | 834 |
<!-- /results -->

**Fusion.** Four words shared by both datasets. Guessing gives 25%.

<!-- results:fusion -->
| Input | Signing only | Lips only | Equal pooling | Tuned pooling | Concatenation | Attention gate |
| --- | --- | --- | --- | --- | --- | --- |
| Clean | 100.0% | 74.2% | 87.5% | 100.0% | 100.0% | 100.0% |
| Sign degraded | 99.8% | 69.2% | 85.5% | 99.8% | 100.0% | 100.0% |
| Lip degraded | 100.0% | 66.5% | 92.2% | 100.0% | 100.0% | 100.0% |
| Both degraded | 99.2% | 63.0% | 90.2% | 99.8% | 100.0% | 100.0% |
| Sign missing | – | 71.0% | 71.0% | 71.0% | 69.5% | 70.5% |
| Lip missing | 100.0% | – | 100.0% | 100.0% | 100.0% | 100.0% |
<!-- /results -->

To repeat the evaluation:

```bash
cd backend
python -m app.ml.sign.evaluation.report --model sign-transformer
python -m app.ml.sign.evaluation.streaming --split test --fps 25 12
cd .. && python scripts/update_results.py
```

## API

Interactive documentation runs at `/api/docs`. Example:

```bash
curl -F "file=@clip.mp4" http://localhost:8000/api/lipreading/predict
```

All endpoints: [docs/API.md](docs/API.md).

## Screenshots

| | |
|---|---|
| ![Dictionary of signs with moving figures](docs/images/learn.png) Learn ISL | ![Accuracy of each model](docs/images/insights.png) Model insights |
| ![Upload or record a silent video](docs/images/lip-reading.png) Lip reading | ![Activity and model status, dark theme](docs/images/dashboard.png) Dashboard |

## Deployment

**Not deployed yet.** It needs accounts that only the repository owner can open. The web
app is ready for Vercel and the API ships as a container. CI builds both images and
tests the full stack with PostgreSQL. Steps: [docs/DEPLOYMENT.md](docs/DEPLOYMENT.md).

## Tests

```bash
cd backend && python -m pytest          # API, database and models
cd frontend && npm test                 # components, API client, camera, validation
cd frontend && npm run build && npm run e2e   # full pages in a browser
```

## Limitations

- **Words, not translation.** ISL has its own grammar, facial expressions and use of
  space. Recognising single signs doesn't capture them.
- **Few signers.** INCLUDE was recorded with a small group of students at one school in
  Chennai. It has no signer labels, so accuracy on new people can't be measured from it.
- **Lip reading knows 51 words** from British English command sentences. It can't read
  ordinary conversation, and it does worse on speakers it hasn't seen.
- **Fusion was tested on pairs** of separate signing and speaking recordings that share
  a word, because no public dataset has one person doing both in ISL.
- **Slow computers miss short signs.** The dashboard and camera view show the frame rate.

## Future work

- Test and improve the models with Deaf ISL users, and with their say in what matters.
- Continuous signing with iSign, for those who can accept its access terms.
- More lip-reading speakers, then open vocabulary under a suitable licence.
- Facial expressions, which carry grammar in ISL and are ignored today.

## References

1. A. Sridhar, R. G. Ganesan, P. Kumar, M. Khapra. *INCLUDE: A Large Scale Dataset for Indian Sign Language Recognition.* ACM Multimedia, 2020.
2. P. Selvaraj, G. NC, P. Kumar, M. Khapra. *OpenHands: Making Sign Language Recognition Accessible with Pose-based Pretrained Models across Languages.* ACL, 2022.
3. M. Cooke, J. Barker, S. Cunningham, X. Shao. *An audio-visual corpus for speech perception and automatic speech recognition.* JASA, 2006.
4. A. Joshi et al. *iSign: A Benchmark for Indian Sign Language Processing.* Findings of ACL, 2024. [arXiv:2407.05404](https://arxiv.org/abs/2407.05404)
5. B. Shi, W.-N. Hsu, K. Lakhotia, A. Mohamed. *Learning Audio-Visual Speech Representation by Masked Multimodal Cluster Prediction* (AV-HuBERT). ICLR, 2022.
6. Y. Assael, B. Shillingford, S. Whiteson, N. de Freitas. *LipNet: End-to-End Sentence-level Lipreading.* 2016.
7. A. Graves et al. *Connectionist Temporal Classification.* ICML, 2006.
8. A. Radford et al. *Robust Speech Recognition via Large-Scale Weak Supervision* (Whisper). 2022.

## Acknowledgements

Thanks to the deaf students of St. Louis School for the Deaf, Adyar, whose signing is
the basis of the recognition and learning pages; to AI4Bharat and the INCLUDE and GRID
authors for open data; and to the MediaPipe, Whisper and PyTorch teams.

Code: [MIT](LICENSE). The reference signs in `backend/app/assets` derive from INCLUDE
and keep its CC BY 4.0 licence.
