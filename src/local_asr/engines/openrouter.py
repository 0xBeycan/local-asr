"""OpenRouter's speech-to-text models, through its /audio/transcriptions endpoint.

Request and response follow https://openrouter.ai/docs/guides/overview/multimodal/stt: base64 audio in JSON,
`verbose_json` for segment and word times where a model offers them. The audio goes up as FLAC in pieces of at most
LOCAL_ASR_REMOTE_CHUNK_SECONDS, which keeps each request under the provider's 60-second processing timeout and lets
the local aligner time each piece.
"""

import base64
import threading
import time
from collections.abc import Callable

import httpx
import numpy as np

from ..audio import SAMPLE_RATE, encode_flac, split
from ..config import Settings
from ..languages import to_code
from ..transcript import Chunk, Segment, Word
from .base import EngineError, ModelInfo, Progress, Request

CATALOG_TTL = 600.0


def _values(params: dict, name: str) -> list[str]:
    spec = params.get(name) or {}
    if "items" in spec:
        spec = spec["items"]
    return list(spec.get("values") or [])


def parse_model(entry: dict) -> ModelInfo | None:
    """A ModelInfo from one entry of OpenRouter's transcription model catalog."""
    model_id = entry.get("id")
    if not isinstance(model_id, str) or not model_id:
        return None
    params: dict = {}
    for modality in entry.get("output_modalities") or []:
        if isinstance(modality, dict) and modality.get("type") == "transcription":
            params = modality.get("supported_parameters") or {}
    verbose = "verbose_json" in _values(params, "response_format")
    granularities = _values(params, "timestamp_granularities")
    pricing = entry.get("pricing") if isinstance(entry.get("pricing"), dict) else {}
    return ModelInfo(
        id=model_id,
        name=entry.get("name") or model_id,
        engine="openrouter",
        description=(entry.get("description") or "").strip(),
        segment_timestamps=verbose and ("segment" in granularities or not granularities),
        word_timestamps=verbose and "word" in granularities,
        pricing=pricing,
    )


class OpenRouterEngine:
    name = "openrouter"

    def __init__(self, settings: Settings, key: Callable[[], str | None], client: httpx.Client | None = None):
        self.settings = settings
        self._key = key
        self.client = client or httpx.Client(timeout=settings.remote_timeout)
        self._catalog: list[ModelInfo] = []
        self._fetched = 0.0
        self.catalog_error: str | None = None
        self._catalog_lock = threading.Lock()

    def owns(self, model_id: str) -> bool:
        return "/" in model_id and not model_id.startswith("local/")

    def models(self) -> list[ModelInfo]:
        """The public catalog, cached for ten minutes; empty, with `catalog_error` set, when OpenRouter is down."""
        with self._catalog_lock:
            if self._catalog and time.monotonic() - self._fetched < CATALOG_TTL:
                return self._catalog
            try:
                r = self.client.get(f"{self.settings.openrouter_url}/audio/transcriptions/models", timeout=20)
                r.raise_for_status()
                payload = r.json()
                entries = payload.get("data", []) if isinstance(payload, dict) else payload
                models = [m for e in entries if isinstance(e, dict) and (m := parse_model(e))]
                self._catalog = sorted(models, key=lambda m: m.id)
                self._fetched = time.monotonic()
                self.catalog_error = None
            except (httpx.HTTPError, ValueError) as exc:
                self.catalog_error = f"OpenRouter model list unavailable: {exc}"
            return self._catalog

    def info(self, model_id: str) -> ModelInfo | None:
        return next((m for m in self.models() if m.id == model_id), None)

    def transcribe(self, samples: np.ndarray, request: Request, progress: Progress) -> list[Chunk]:
        key = request.openrouter_key or self._key()
        if not key:
            raise EngineError("No OpenRouter API key: set OPENROUTER_API_KEY or add one in Settings.", 401)
        info = self.info(request.model)
        ranges = split(samples, self.settings.remote_chunk_seconds)
        chunks = []
        for i, (a, b) in enumerate(ranges):
            progress(i / len(ranges), "transcribing")
            data = self._post(key, self.payload(samples[a:b], request, info))
            chunks.append(self.parse(data, offset=a / SAMPLE_RATE, duration=(b - a) / SAMPLE_RATE))
        progress(1.0, "done")
        return chunks

    def payload(self, piece: np.ndarray, request: Request, info: ModelInfo | None) -> dict:
        body: dict = {
            "model": request.model,
            "input_audio": {"data": base64.b64encode(encode_flac(piece)).decode("ascii"), "format": "flac"},
        }
        if request.language:
            body["language"] = request.language
        if request.prompt:
            body["prompt"] = request.prompt
        if info and (info.segment_timestamps or info.word_timestamps):
            body["response_format"] = "verbose_json"
            body["timestamp_granularities"] = ["segment"] + (["word"] if info.word_timestamps else [])
        return body

    def _post(self, key: str, body: dict) -> dict:
        headers = {"Authorization": f"Bearer {key}", "X-Title": "local-asr"}
        try:
            r = self.client.post(f"{self.settings.openrouter_url}/audio/transcriptions", json=body, headers=headers)
        except httpx.HTTPError as exc:
            raise EngineError(f"OpenRouter request failed: {exc}", 502) from None
        if r.status_code != 200:
            try:
                message = r.json().get("error", {}).get("message") or r.text
            except ValueError:
                message = r.text
            raise EngineError(f"OpenRouter: {message}", r.status_code if r.status_code < 500 else 502)
        try:
            return r.json()
        except ValueError:
            raise EngineError("OpenRouter answered with something that is not JSON", 502) from None

    @staticmethod
    def parse(data: dict, offset: float, duration: float) -> Chunk:
        segments = [
            Segment(float(s["start"]), float(s["end"]), str(s.get("text", "")).strip())
            for s in data.get("segments") or []
            if isinstance(s, dict) and "start" in s and "end" in s
        ]
        words = [
            Word(str(w.get("word", "")).strip(), float(w["start"]), float(w["end"]))
            for w in data.get("words") or []
            if isinstance(w, dict) and "start" in w and "end" in w
        ]
        usage = data.get("usage") or {}
        return Chunk(
            offset=offset,
            duration=duration,
            text=str(data.get("text") or "").strip(),
            language=to_code(data.get("language")),
            segments=segments,
            words=words,
            cost=usage.get("cost") if isinstance(usage.get("cost"), (int, float)) else None,
        )
