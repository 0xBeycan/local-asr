"""One entry point for every engine: picks the engine by model id, adds word times, assembles the transcript."""

import json
import os
from pathlib import Path

import numpy as np

from .audio import SAMPLE_RATE, duration
from .config import Settings
from .engines.base import EngineError, ModelInfo, Progress, Request
from .engines.openrouter import OpenRouterEngine
from .engines.qwen import LocalEngine
from .languages import can_align
from .transcript import Transcript, assemble


class SettingsStore:
    """Settings changed from the UI, kept in <data>/settings.json (readable by the server user only)."""

    def __init__(self, data_dir: Path, env_key: str | None):
        self.path = data_dir / "settings.json"
        self.env_key = env_key

    def _read(self) -> dict:
        try:
            return json.loads(self.path.read_text())
        except FileNotFoundError, ValueError:
            return {}

    def openrouter_key(self) -> str | None:
        return self.env_key or self._read().get("openrouter_api_key") or None

    def key_source(self) -> str | None:
        if self.env_key:
            return "env"
        return "settings" if self._read().get("openrouter_api_key") else None

    def set_openrouter_key(self, key: str | None) -> None:
        data = self._read()
        if key:
            data["openrouter_api_key"] = key.strip()
        else:
            data.pop("openrouter_api_key", None)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(data))
        os.chmod(tmp, 0o600)
        tmp.replace(self.path)


class Transcriber:
    def __init__(self, settings: Settings, local=None, remote=None, store: SettingsStore | None = None):
        self.settings = settings
        self.store = store or SettingsStore(settings.data_dir, settings.openrouter_api_key)
        self.local = local or LocalEngine(settings)
        self.remote = remote or OpenRouterEngine(settings, self.store.openrouter_key)

    def models(self) -> list[ModelInfo]:
        return self.local.models() + self.remote.models()

    def engine_for(self, model_id: str):
        if self.local.owns(model_id):
            return self.local
        if self.remote.owns(model_id):
            return self.remote
        raise EngineError(f"Unknown model {model_id!r}: use a local/ id or an OpenRouter model id.", 404)

    def is_local(self, model_id: str) -> bool:
        return self.local.owns(model_id)

    def transcribe(self, samples: np.ndarray, request: Request, progress: Progress | None = None) -> Transcript:
        report = progress or (lambda fraction, stage: None)
        engine = self.engine_for(request.model)
        chunks = engine.transcribe(samples, request, report)
        if request.align and engine is not self.local:
            todo = [c for c in chunks if c.text and not c.words and can_align(c.language or request.language)]
            for i, chunk in enumerate(todo):
                report(i / len(todo), "aligning")
                a = round(chunk.offset * SAMPLE_RATE)
                b = a + round(chunk.duration * SAMPLE_RATE)
                chunk.words = self.local.align(samples[a:b], chunk.text, chunk.language or request.language)
        return assemble(chunks, model=request.model, duration=duration(samples), language=request.language)
