# Progress

Last updated 26 December 2026. "Implemented", "tested", "trained", "evaluated" and
"deployed" are separate claims, and only what was checked is marked.

| Part | Implemented | Tested | Trained | Evaluated | Deployed |
|---|---|---|---|---|---|
| Sign recognition | Yes | Yes | Yes, 3 models | Yes | No |
| Lip reading, CNN + BiLSTM | Yes | Yes | Yes | Yes | No |
| Lip reading, 3D CNN + Transformer | Yes | Yes | No, interrupted | No | No |
| Fusion | Yes | Yes | Yes | Yes | No |
| Speech to text (Whisper) | Yes | Yes, one synthesised recording transcribed exactly | Pretrained | No | No |
| Text to speech | Yes | Yes | Not needed | Not needed | No |
| Learn ISL and practice scoring | Yes | Yes | Not needed | Yes, 880 clips | No |
| Web app, 8 pages | Yes | Yes | | | No |
| API and database | Yes | Yes, on SQLite and PostgreSQL | | | No |
| Docker and CI | Yes | Yes, in GitHub Actions | | | No |

## Data

| Dataset | State |
|---|---|
| INCLUDE landmarks | Downloaded and processed: 4,257 clips, 262 signs |
| INCLUDE videos | 4 test videos, for checking the app |
| GRID | Speakers 1 to 5 downloaded and processed: 4,999 clips |
| iSign, LRS2 | Not requested. Access needs the owner's personal details or signature |

## Remaining training

These need a few hours of computer time. All of them resume after an interruption.

1. Both lip models with the new short excerpts (`configs/lip_*.yaml`). The published lip
   figures are from the CNN + BiLSTM trained without them.
2. Fusion again afterwards, because it is tied to the exact lip model.
3. The three sign models on INCLUDE's published split, only for comparison with papers.

## Blockers and manual steps

- Deployment needs accounts for Vercel, a container host and a database:
  [docs/DEPLOYMENT.md](docs/DEPLOYMENT.md).
- Checkpoints must be uploaded to a GitHub release by the owner before a hosted API can
  use them.
