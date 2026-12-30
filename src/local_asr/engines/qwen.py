"""Qwen3-ASR and Qwen3-ForcedAligner, run here through Transformers.

Models load on first use and stay loaded; switching between local ASR models frees the previous one. One lock
serializes every local run: two at once on one CPU or GPU would only slow both and double the memory.
"""

import gc
import threading
from typing import Any

import numpy as np

from ..audio import SAMPLE_RATE, split
from ..config import Settings
from ..languages import CODE_TO_NAME, can_align, to_code
from ..transcript import Chunk, Word
from .base import EngineError, ModelInfo, Progress, Request

NAMES = {
    "local/qwen3-asr-1.7b": ("Qwen3-ASR 1.7B", "Best accuracy of the local models. About 5 GB in bf16."),
    "local/qwen3-asr-0.6b": ("Qwen3-ASR 0.6B", "Faster and lighter. About 2 GB in bf16."),
}


def _torch():
    try:
        import torch
    except ModuleNotFoundError:
        raise EngineError("torch is not installed: sync with `--extra cpu` or `--extra cuda` (README.md)") from None
    return torch


class LocalEngine:
    name = "local"

    def __init__(self, settings: Settings):
        self.settings = settings
        self.lock = threading.Lock()
        self._asr: tuple[str, Any, Any] | None = None  # (model id, processor, model)
        self._aligner: tuple[Any, Any] | None = None  # (processor, model)
        self._device: str | None = None

    # -- catalog ---------------------------------------------------------------------------------------------------

    def models(self) -> list[ModelInfo]:
        out = []
        for model_id, source in self.settings.local_models.items():
            name, description = NAMES.get(model_id, (model_id.removeprefix("local/"), f"Local model from {source}."))
            out.append(
                ModelInfo(
                    id=model_id,
                    name=name,
                    engine="local",
                    description=description,
                    languages=tuple(CODE_TO_NAME),
                    pricing={"per_hour": 0},
                )
            )
        return out

    def owns(self, model_id: str) -> bool:
        return model_id in self.settings.local_models

    def loaded(self) -> list[str]:
        out = [self._asr[0]] if self._asr else []
        return out + (["aligner"] if self._aligner else [])

    # -- torch -----------------------------------------------------------------------------------------------------

    def device(self) -> str:
        """The torch device local models run on: LOCAL_ASR_DEVICE, where `auto` means CUDA, then MPS, then CPU."""
        if self._device is None:
            torch = _torch()
            wanted = self.settings.device
            if wanted == "auto":
                if torch.cuda.is_available():
                    wanted = "cuda"
                elif torch.backends.mps.is_available():
                    wanted = "mps"
                else:
                    wanted = "cpu"
            if self.settings.threads > 0:
                torch.set_num_threads(self.settings.threads)
            self._device = wanted
        return self._device

    def _dtype(self):
        import torch

        try:
            return getattr(torch, self.settings.dtype)
        except AttributeError:
            raise EngineError(f"unknown LOCAL_ASR_DTYPE {self.settings.dtype!r}") from None

    def _load_asr(self, model_id: str):
        if self._asr and self._asr[0] == model_id:
            return self._asr[1], self._asr[2]
        if self._asr:
            self._asr = None
            self._free()
        from transformers import AutoModelForMultimodalLM, AutoProcessor

        source = self.settings.local_models[model_id]
        processor = AutoProcessor.from_pretrained(source)
        model = AutoModelForMultimodalLM.from_pretrained(source, dtype=self._dtype()).to(self.device()).eval()
        self._asr = (model_id, processor, model)
        return processor, model

    def _load_aligner(self):
        if self._aligner is None:
            from transformers import AutoModelForTokenClassification, AutoProcessor

            source = self.settings.aligner
            processor = AutoProcessor.from_pretrained(source)
            model = AutoModelForTokenClassification.from_pretrained(source, dtype=self._dtype())
            self._aligner = (processor, model.to(self.device()).eval())
        return self._aligner

    def _free(self) -> None:
        gc.collect()
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # -- work ------------------------------------------------------------------------------------------------------

    def transcribe(self, samples: np.ndarray, request: Request, progress: Progress) -> list[Chunk]:
        """Pieces of at most LOCAL_ASR_CHUNK_SECONDS, each transcribed (and timed, when asked) on its own."""
        torch = _torch()

        ranges = split(samples, self.settings.chunk_seconds)
        with self.lock:
            progress(0.0, "loading model")
            processor, model = self._load_asr(request.model)
            chunks = []
            for i, (a, b) in enumerate(ranges):
                progress(i / len(ranges), "transcribing")
                piece = samples[a:b]
                inputs = processor.apply_transcription_request(
                    audio=piece, language=request.language, prompt=request.prompt or None
                ).to(model.device, model.dtype)
                with torch.inference_mode():
                    output = model.generate(**inputs, max_new_tokens=self.settings.max_new_tokens, do_sample=False)
                parsed = processor.decode(output[:, inputs["input_ids"].shape[1] :], return_format="parsed")[0]
                language = request.language or to_code(parsed.get("language"))
                text = (parsed.get("transcription") or "").strip()
                chunk = Chunk(offset=a / SAMPLE_RATE, duration=(b - a) / SAMPLE_RATE, text=text, language=language)
                if request.align and text and can_align(language):
                    progress((i + 0.7) / len(ranges), "aligning")
                    chunk.words = self._align_locked(piece, text, language)
                chunks.append(chunk)
            progress(1.0, "done")
        return chunks

    def align(self, samples: np.ndarray, text: str, language: str) -> list[Word]:
        """Word times for a transcript of `samples` (at most five minutes), from any engine."""
        with self.lock:
            return self._align_locked(samples, text, language)

    def _align_locked(self, samples: np.ndarray, text: str, language: str) -> list[Word]:
        torch = _torch()

        processor, model = self._load_aligner()
        inputs, word_lists = processor.prepare_forced_aligner_inputs(
            audio=samples, transcript=text, language=CODE_TO_NAME[language]
        )
        inputs = inputs.to(model.device, model.dtype)
        with torch.inference_mode():
            logits = model(**inputs).logits
        items = processor.decode_forced_alignment(
            logits=logits,
            input_ids=inputs["input_ids"],
            word_lists=word_lists,
            timestamp_token_id=model.config.timestamp_token_id,
        )[0]
        return [Word(it["text"], float(it["start_time"]), float(it["end_time"])) for it in items]
