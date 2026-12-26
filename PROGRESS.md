# Progress

Last updated 26 December 2026. "Implemented", "tested", "trained", "evaluated" and
"deployed" are separate claims, and only what was checked is marked.

| Part | Implemented | Tested | Trained | Evaluated | Deployed |
|---|---|---|---|---|---|
| Sign recognition | Yes | Yes | Yes, 3 models on 2 splits | Yes | No |
| Lip reading, CNN + BiLSTM | Yes | Yes | Yes | Yes | No |
| Lip reading, 3D CNN + Transformer (served) | Yes | Yes | Yes | Yes | No |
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

## Last full check, 26 December 2026

| Check | Result |
|---|---|
| Backend and ML tests | 78 passed |
| Frontend component tests | 39 passed |
| Playwright end-to-end tests | 34 passed |
| Production build of the web app | Passed |
| Three notebooks | Run without errors |
| Real signer video through the live pages | Sign translator, practice and combined input worked at full laptop speed. On battery saving the tracker is too slow, and the app says so |

The full history of milestones is in the commit log, and every push was compared with the
remote branch.

## Blockers and manual steps

- Deployment needs accounts for Vercel, a container host and a database:
  [docs/DEPLOYMENT.md](docs/DEPLOYMENT.md).
- Checkpoints must be uploaded to a GitHub release by the owner before a hosted API can
  use them.
