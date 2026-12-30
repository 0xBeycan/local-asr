import io
import wave

import numpy as np
import pytest

from local_asr.config import Settings
from local_asr.engines.base import ModelInfo
from local_asr.transcript import Chunk, Word


def wav_bytes(seconds: float = 1.0, rate: int = 16000) -> bytes:
    """A mono 16-bit WAV of a quiet tone."""
    t = np.arange(int(seconds * rate)) / rate
    pcm = (0.2 * np.sin(2 * np.pi * 440 * t) * 32767).astype("<i2")
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(pcm.tobytes())
    return buf.getvalue()


class FakeLocal:
    """Stands in for LocalEngine: no torch, a fixed transcript, and a record of what it was asked."""

    name = "local"

    def __init__(self, text: str = "Hello there. General Kenobi.", device: str = "cpu"):
        self.text = text
        self.torch_device = device
        self.requests = []
        self.aligned = []

    def models(self):
        return [ModelInfo(id="local/fake", name="Fake", engine="local")]

    def owns(self, model_id):
        return model_id == "local/fake"

    def loaded(self):
        return []

    def device(self):
        return self.torch_device

    def transcribe(self, samples, request, progress):
        self.requests.append(request)
        progress(0.5, "transcribing")
        words = []
        if request.align:
            words = [Word(w, i * 0.2, i * 0.2 + 0.15) for i, w in enumerate(["Hello", "there", "General", "Kenobi"])]
        return [Chunk(0.0, samples.size / 16000, self.text, language=request.language or "en", words=words)]

    def align(self, samples, text, language):
        self.aligned.append((text, language))
        return [Word(w.strip(".,"), i * 0.3, i * 0.3 + 0.2) for i, w in enumerate(text.split())]


@pytest.fixture
def settings(tmp_path):
    return Settings(data_dir=tmp_path, local_models={"local/fake": "fake/repo"}, default_model="local/fake")
