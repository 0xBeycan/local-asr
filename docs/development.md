# Development

Everything runs in the `dev` image (`compose.yaml`, profile `dev`). The project is bind-mounted at `/work`; the venv,
`node_modules`, caches and model downloads live in named volumes. Deleting the volumes and the folder leaves nothing
behind.

```sh
docker compose --profile dev build dev
docker compose run --rm dev <command>
```

Every command first runs `uv sync --locked --extra cpu`, a no-op when the venv already matches `uv.lock`. The dev
venv has torch's CPU build; the `cuda` extra is only for the `app-cuda` image and for running on an NVIDIA GPU
(README.md, NVIDIA GPU).

## Gate

| Check | Command |
|---|---|
| Python format | `docker compose run --rm dev ruff format --check .` |
| Python lint | `docker compose run --rm dev ruff check .` |
| Python tests (affected only, pytest-testmon) | `docker compose run --rm dev pytest` |
| Python audit (after a `uv.lock` change) | `docker compose run --rm --entrypoint uv dev audit --locked --preview-features audit-command` |
| UI install | `docker compose run --rm -w /work/frontend dev pnpm install --frozen-lockfile` |
| UI lint, types | `docker compose run --rm -w /work/frontend dev sh -c "pnpm run lint && pnpm run typecheck"` |
| UI tests (changed files) | `docker compose run --rm -w /work/frontend dev pnpm exec vitest related --run <files>` |
| UI audit (after a `pnpm-lock.yaml` change) | `docker compose run --rm -w /work/frontend dev pnpm audit` |
| UI build | `docker compose run --rm -w /work/frontend dev pnpm run build` |
| App image | `docker compose build app` |
| CUDA app image | `docker compose --profile cuda build app-cuda` |

The tests never load a real model: `tests/conftest.py` has a fake local engine and the OpenRouter tests use
`httpx.MockTransport`. They need ffmpeg, which the image has.

## UI against a running server

```sh
docker compose up -d app
docker compose run --rm -p 127.0.0.1:5173:5173 -w /work/frontend -e LOCAL_ASR_BACKEND=http://app:8000 dev pnpm run dev
```

Then open <http://127.0.0.1:5173>.

## Layout

| Path | |
|---|---|
| `src/local_asr/server.py` | HTTP routes: UI, jobs, the OpenRouter-compatible API |
| `src/local_asr/service.py` | Picks the engine by model id, adds word times, assembles the transcript |
| `src/local_asr/engines/qwen.py` | Qwen3-ASR and the forced aligner through Transformers |
| `src/local_asr/engines/openrouter.py` | OpenRouter's `/audio/transcriptions` |
| `src/local_asr/transcript.py` | Transcript, segments from word times, SRT / VTT / TXT |
| `src/local_asr/audio.py` | ffmpeg decode, cuts at quiet points, FLAC encode |
| `src/local_asr/jobs.py` | Job store on disk and background workers |
| `src/local_asr/cli.py` | `serve`, `transcribe`, `models` |
| `frontend/` | The web UI (React, Vite, Tailwind); built into the image |
