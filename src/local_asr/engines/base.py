"""What every engine shares: the model card it lists, the request it takes, the errors it raises."""

from collections.abc import Callable
from dataclasses import dataclass, field

Progress = Callable[[float, str], None]


class EngineError(Exception):
    """A request an engine refused or could not finish; `status` is the HTTP status to answer with."""

    def __init__(self, message: str, status: int = 500):
        super().__init__(message)
        self.status = status


class Canceled(Exception):
    """The job was canceled while it ran."""


@dataclass(frozen=True)
class ModelInfo:
    id: str
    name: str
    engine: str  # "local" or "openrouter"
    description: str = ""
    segment_timestamps: bool = False  # the engine itself returns segment times
    word_timestamps: bool = False  # the engine itself returns word times
    languages: tuple[str, ...] = ()  # codes; empty: the provider decides
    pricing: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        """The entry shape of OpenRouter's /audio/transcriptions/models, plus `engine`."""
        params: dict = {"response_format": {"type": "enum", "values": ["json", "verbose_json"]}}
        params["timestamp_granularities"] = {"type": "array", "items": {"type": "enum", "values": ["word", "segment"]}}
        out = {
            "id": self.id,
            "name": self.name,
            "engine": self.engine,
            "description": self.description,
            "input_modalities": [{"type": "audio"}],
            "output_modalities": [{"type": "transcription", "supported_parameters": params}],
            "native_timestamps": {"segment": self.segment_timestamps, "word": self.word_timestamps},
        }
        if self.languages:
            out["languages"] = list(self.languages)
        if self.pricing:
            out["pricing"] = self.pricing
        return out


@dataclass(frozen=True)
class Request:
    model: str
    language: str | None = None  # a code; None detects it
    prompt: str | None = None
    align: bool = True
    openrouter_key: str | None = field(default=None, repr=False)
