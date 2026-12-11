# Deploying RetinaGuard on Render

RetinaGuard deploys to [Render](https://render.com) from the Blueprint in
[`render.yaml`](../render.yaml). It creates three resources in the Singapore region:

| Resource | Type | Plan | Purpose |
| :--- | :--- | :--- | :--- |
| `retinaguard-web` | Docker web service (nginx) | Free | Serves the React app and proxies API paths to the backend over Render's private network |
| `retinaguard-api` | Docker web service (FastAPI) | Paid (`0.5c-512mb`) | API, plus a 1 GB persistent disk at `/app/data` |
| `retinaguard-db` | Managed PostgreSQL 16 | Paid (default) | Users, screenings and reviews. No access from outside Render |

The backend must be on a paid plan. Free services cannot have a persistent disk or a
pre-deploy command, and cannot receive private-network traffic.

> [!CAUTION]
> RetinaGuard is a research prototype and is not clinically validated. Do not use a
> public deployment for real patients.

## 1. Create the Blueprint

1. Push this repository to GitHub.
2. In the Render Dashboard, choose **New > Blueprint** and select the repository.
3. Render asks for the values marked `sync: false`:
   - `ADMIN_EMAIL` and `ADMIN_PASSWORD`: the first admin account, created at startup.
   - `SARVAM_API_KEY` (optional): server-side voice. Leave it empty to use the browser's speech fallback.

   `JWT_SECRET_KEY` is generated automatically. The API refuses to start without it.
4. Apply the Blueprint. On every deploy, `alembic upgrade head` runs as a pre-deploy step
   before the new version goes live.

## 2. Upload the model artifacts

The ONNX model and OOD statistics are not stored in git, so they are not in the image.
The backend reads them from the persistent disk:

```
/app/data/models/retinaguard_dr_v1.onnx
/app/data/models/ood_stats_v1.npz
```

Copy both files there using Render's SSH or shell access for `retinaguard-api` (see
Render's SSH documentation), then restart the service. Until they are present,
`GET /health` reports `"model_loaded": false` and `POST /screen` returns HTTP 503. The
checksum of the ONNX file must match `onnx_sha256` in `models/registry.json`.

## 3. Check the deployment

- `https://<retinaguard-web URL>/health` should return `"status": "healthy"` and
  `"model_loaded": true`.
- Sign in with the admin account and create clinician and screener accounts
  (`POST /auth/users`).

## How the pieces fit

- **Same origin:** the browser only talks to `retinaguard-web`. nginx forwards `/auth`,
  `/screen`, `/screenings`, `/voice`, `/model`, `/offline`, `/config`, `/referral`,
  `/health` and `/api` to `BACKEND_HOST:BACKEND_PORT`, which `render.yaml` fills in with the
  backend's private hostname and port 8000. No CORS is involved. Uploads up to 20 MB are
  accepted.
- **Persistent data:** the hash-chained audit ledger is written to `/app/data/audit`.
  Anything outside `/app/data` is lost on every deploy.
- **Permissions:** the container starts as root only so its entrypoint can take ownership
  of the mounted disk. It then drops to the unprivileged `retinaguard` user before
  starting the server.
- **Disk trade-offs (Render limitations):** a service with a disk cannot scale beyond one
  instance, and each deploy has a short downtime instead of a zero-downtime swap. Disks can
  grow but cannot shrink.

## Local equivalent

`docker compose up` runs the same images. The frontend's defaults
(`BACKEND_HOST=backend`, `BACKEND_PORT=8000`, `PORT=80`) match the compose service names.
