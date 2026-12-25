# Deployment

**Status: not deployed.** Deploying needs accounts for Vercel, a container host and a
database, which only the repository owner can open. Everything below is ready to use.
CI builds both images, starts the whole stack with PostgreSQL and checks that it answers.

## On one machine

```bash
docker compose up --build
```

Web app: <http://localhost:3000>. API documentation: <http://localhost:8000/api/docs>.
Checkpoints are read from `backend/models`. Without them the app runs and says which
models are missing.

## Publish the checkpoints

Checkpoints aren't in git. The registry stores their SHA-256, and the installer refuses
any file that doesn't match. With the [GitHub CLI](https://cli.github.com) signed in, run
this in `backend/models`:

```bash
gh release create models-v1 *.pt --title "Models v1" --notes "Checkpoints listed in registry.json"
```

Then set this variable on the API host:

```
SILENTBRIDGE_CHECKPOINTS_URL=https://github.com/DREESTY/SilentBridge-A-Multimodal-AI-System-for-Accessible-Human-Communication/releases/download/models-v1
```

## API: Hugging Face Spaces (recommended)

The API needs about 2 GB of memory once PyTorch, MediaPipe and Whisper are loaded. Check
the memory of a host's free plan before choosing it. A Docker Space is the most practical free start:

1. Create a Space with the **Docker** SDK and copy the contents of `backend/` into it.
2. Add this block at the top of the Space's `README.md`:

   ```yaml
   ---
   title: SilentBridge API
   sdk: docker
   app_port: 8000
   ---
   ```
3. Under Settings, add the variables from the table below. Store the database address as a secret.

Render and Railway also work: choose a Docker service with `backend` as its root folder.
Both set `PORT`, which the container follows. The health check path is `/api/health`.

Run one instance. Live signing keeps its short-term state in memory.

## Database

Any PostgreSQL works. Migrations run each time the container starts. `postgres://` and
`postgresql://` addresses are both accepted. Free Space storage is temporary, so without a
database address, saved text and progress are lost at each restart.

## Web app: Vercel

1. Import the repository and set the **root directory** to `frontend`.
2. Set `NEXT_PUBLIC_API_URL` to the API's HTTPS address.
3. Deploy, then set `SILENTBRIDGE_CORS_ORIGINS` on the API to the Vercel address.

Browsers only allow the camera on HTTPS pages (or localhost). Vercel provides that.

## Variables

| Variable | Where | Purpose |
|---|---|---|
| `NEXT_PUBLIC_API_URL` | Web, at build time | Public address of the API |
| `SILENTBRIDGE_DATABASE_URL` | API, secret | PostgreSQL address |
| `SILENTBRIDGE_CORS_ORIGINS` | API | Addresses of the web app, separated by commas |
| `SILENTBRIDGE_CHECKPOINTS_URL` | API | Folder address of the published checkpoints |
| `SILENTBRIDGE_WHISPER_MODEL` | API | `tiny`, `base` or `small`; `SILENTBRIDGE_WHISPER_ENABLED=false` turns it off |
| `SILENTBRIDGE_TRUST_PROXY_HEADERS` | API | `true` only behind a proxy that sets `X-Forwarded-For` |

All settings are in [backend/.env.example](../backend/.env.example).

## Check a deployment

```bash
curl https://<api>/api/health
curl https://<api>/api/models/status
```

Then open the web app, start the camera in the sign translator, and look at the system
status on the dashboard.
