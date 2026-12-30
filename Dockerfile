# syntax=docker/dockerfile:1
# local-asr images (linux/arm64 and linux/amd64):
#   runtime  the app users run: `docker compose up` (compose.yaml). TORCH_EXTRA picks torch: `cpu` (default, any
#            machine) or `cuda` (NVIDIA GPUs; compose service app-cuda, image local-asr:cuda)
#   dev      the development and test environment: the project is bind-mounted at /work (docs/development.md)

# -- Node and pnpm -----------------------------------------------------------------------------------------------------
FROM node:26.15.1-trixie-slim AS node
RUN npm install --global --no-fund --no-audit pnpm@12.31.0

# -- web UI build ------------------------------------------------------------------------------------------------------
FROM node AS web
WORKDIR /web
COPY frontend/package.json frontend/pnpm-lock.yaml frontend/pnpm-workspace.yaml ./
RUN pnpm install --frozen-lockfile
COPY frontend/ ./
RUN pnpm run build

# -- shared base: Python, uv, ffmpeg -----------------------------------------------------------------------------------
FROM python:3.14.11-slim-trixie AS base
COPY --from=ghcr.io/astral-sh/uv:0.14.0 /uv /uvx /usr/local/bin/
RUN apt-get update \
    && apt-get install -y --no-install-recommends ffmpeg \
    && rm -rf /var/lib/apt/lists/*
ENV UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never \
    UV_COMPILE_BYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    HF_HUB_DISABLE_TELEMETRY=1 \
    HF_HOME=/models \
    LOCAL_ASR_DATA=/data

# -- runtime -----------------------------------------------------------------------------------------------------------
FROM base AS runtime
# The pyproject.toml extra that brings torch. The CUDA libraries come with torch's wheels, so the base stays the same.
ARG TORCH_EXTRA=cpu
WORKDIR /app
ENV UV_PROJECT_ENVIRONMENT=/app/.venv PATH=/app/.venv/bin:$PATH
COPY pyproject.toml uv.lock README.md LICENSE ./
RUN uv sync --locked --no-dev --extra "$TORCH_EXTRA" --no-install-project --no-cache
COPY src ./src
COPY --from=web /web/dist ./src/local_asr/web
RUN uv sync --locked --no-dev --extra "$TORCH_EXTRA" --no-editable --no-cache \
    && useradd --create-home --uid 1000 asr \
    && mkdir -p /models /data \
    && chown asr:asr /models /data
USER asr
VOLUME ["/models", "/data"]
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/api/health', timeout=4)"
CMD ["local-asr", "serve", "--host", "0.0.0.0", "--port", "8000"]

# -- development -------------------------------------------------------------------------------------------------------
FROM base AS dev
COPY --from=node /usr/local/bin/node /usr/local/bin/node
COPY --from=node /usr/local/lib/node_modules /usr/local/lib/node_modules
# pnpm 12 ships as a native binary at the package root
RUN ln -s /usr/local/lib/node_modules/pnpm/pnpm /usr/local/bin/pnpm \
    && ln -s /usr/local/lib/node_modules/npm/bin/npm-cli.js /usr/local/bin/npm \
    && apt-get update && apt-get install -y --no-install-recommends git \
    && rm -rf /var/lib/apt/lists/* \
    && git config --system safe.directory /work
# The venv, the caches and node_modules live in named volumes (compose.yaml), never in the project folder.
ENV UV_PROJECT_ENVIRONMENT=/opt/venv \
    VIRTUAL_ENV=/opt/venv \
    PATH=/opt/venv/bin:$PATH \
    UV_CACHE_DIR=/cache/uv \
    UV_COMPILE_BYTECODE=0 \
    pnpm_config_store_dir=/cache/pnpm-store \
    PYTHONPYCACHEPREFIX=/cache/pycache \
    PYTEST_ADDOPTS="-p no:cacheprovider" \
    RUFF_CACHE_DIR=/cache/ruff \
    TESTMON_DATAFILE=/cache/.testmondata
WORKDIR /work
# Every command first brings the venv in step with uv.lock and the `cpu` extra (a no-op when it already is).
ENTRYPOINT ["/bin/sh", "-c", "uv sync --locked --extra cpu --quiet && exec \"$@\"", "--"]
CMD ["bash"]
