"""Settings, read once from the environment (every name and default is listed in README.md, Configuration)."""

import os
from dataclasses import dataclass, field
from pathlib import Path

DEFAULT_LOCAL_MODELS = {
    "local/qwen3-asr-1.7b": "Qwen/Qwen3-ASR-1.7B-hf",
    "local/qwen3-asr-0.6b": "Qwen/Qwen3-ASR-0.6B-hf",
}


def _parse_models(value: str) -> dict[str, str]:
    """`id=repo_or_path,id=repo_or_path` -> {id: repo_or_path}; ids get the `local/` prefix when they lack it."""
    models: dict[str, str] = {}
    for item in value.split(","):
        item = item.strip()
        if not item:
            continue
        model_id, sep, source = item.partition("=")
        if not sep or not model_id.strip() or not source.strip():
            raise ValueError(f"LOCAL_ASR_MODELS: expected id=repo, got {item!r}")
        model_id = model_id.strip()
        if not model_id.startswith("local/"):
            model_id = f"local/{model_id}"
        models[model_id] = source.strip()
    if not models:
        raise ValueError("LOCAL_ASR_MODELS names no model")
    return models


@dataclass(frozen=True)
class Settings:
    data_dir: Path = Path("data")
    local_models: dict[str, str] = field(default_factory=lambda: dict(DEFAULT_LOCAL_MODELS))
    default_model: str = "local/qwen3-asr-1.7b"
    aligner: str = "Qwen/Qwen3-ForcedAligner-0.6B-hf"
    device: str = "auto"
    dtype: str = "bfloat16"
    threads: int = 0
    chunk_seconds: float = 120.0
    remote_chunk_seconds: float = 240.0
    max_new_tokens: int = 1536
    remote_workers: int = 3
    remote_timeout: float = 120.0
    openrouter_url: str = "https://openrouter.ai/api/v1"
    openrouter_api_key: str | None = None
    api_key: str | None = None

    @classmethod
    def from_env(cls, env: dict[str, str] | None = None) -> Settings:
        env = dict(os.environ if env is None else env)
        base = cls()

        def get(name: str, default):
            value = env.get(name, "").strip()
            return value if value else default

        local_models = _parse_models(env["LOCAL_ASR_MODELS"]) if env.get("LOCAL_ASR_MODELS") else base.local_models
        default_model = get("LOCAL_ASR_DEFAULT_MODEL", next(iter(local_models)))
        return cls(
            data_dir=Path(get("LOCAL_ASR_DATA", str(base.data_dir))),
            local_models=local_models,
            default_model=default_model,
            aligner=get("LOCAL_ASR_ALIGNER", base.aligner),
            device=get("LOCAL_ASR_DEVICE", base.device),
            dtype=get("LOCAL_ASR_DTYPE", base.dtype),
            threads=int(get("LOCAL_ASR_THREADS", base.threads)),
            chunk_seconds=float(get("LOCAL_ASR_CHUNK_SECONDS", base.chunk_seconds)),
            remote_chunk_seconds=float(get("LOCAL_ASR_REMOTE_CHUNK_SECONDS", base.remote_chunk_seconds)),
            max_new_tokens=int(get("LOCAL_ASR_MAX_NEW_TOKENS", base.max_new_tokens)),
            remote_workers=int(get("LOCAL_ASR_REMOTE_WORKERS", base.remote_workers)),
            remote_timeout=float(get("LOCAL_ASR_REMOTE_TIMEOUT", base.remote_timeout)),
            openrouter_url=get("OPENROUTER_BASE_URL", base.openrouter_url).rstrip("/"),
            openrouter_api_key=get("OPENROUTER_API_KEY", None),
            api_key=get("LOCAL_ASR_API_KEY", None),
        )
