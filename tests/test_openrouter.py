import base64
import json

import httpx
import numpy as np
import pytest

from local_asr.engines.base import EngineError, Request
from local_asr.engines.openrouter import OpenRouterEngine, parse_model

CATALOG = {
    "data": [
        {
            "id": "openai/whisper-1",
            "name": "OpenAI: Whisper 1",
            "output_modalities": [
                {
                    "type": "transcription",
                    "supported_parameters": {
                        "response_format": {"type": "enum", "values": ["json", "verbose_json"]},
                        "timestamp_granularities": {
                            "type": "array",
                            "items": {"type": "enum", "values": ["word", "segment"]},
                        },
                    },
                }
            ],
        },
        {
            "id": "acme/plain",
            "name": "Plain",
            "output_modalities": [{"type": "transcription", "supported_parameters": {}}],
        },
        {"name": "no id"},
    ]
}


def engine(settings, handler, key="sk-or-test"):
    client = httpx.Client(transport=httpx.MockTransport(handler))
    return OpenRouterEngine(settings, lambda: key, client=client)


def test_catalog_reads_timestamp_support(settings):
    e = engine(settings, lambda r: httpx.Response(200, json=CATALOG))
    models = {m.id: m for m in e.models()}
    assert set(models) == {"openai/whisper-1", "acme/plain"}
    assert models["openai/whisper-1"].word_timestamps and models["openai/whisper-1"].segment_timestamps
    assert not models["acme/plain"].segment_timestamps


def test_catalog_failure_is_reported_not_raised(settings):
    e = engine(settings, lambda r: httpx.Response(503, text="down"))
    assert e.models() == []
    assert "unavailable" in e.catalog_error


def test_transcribe_sends_flac_and_asks_for_times(settings):
    sent = []

    def handler(request: httpx.Request):
        if request.method == "GET":
            return httpx.Response(200, json=CATALOG)
        sent.append((request.headers["authorization"], json.loads(request.content)))
        return httpx.Response(
            200,
            json={
                "text": "Hi there.",
                "language": "english",
                "segments": [{"start": 0.0, "end": 1.0, "text": "Hi there."}],
                "words": [{"word": "Hi", "start": 0.0, "end": 0.4}, {"word": "there.", "start": 0.4, "end": 1.0}],
                "usage": {"seconds": 1.0, "cost": 0.002},
            },
        )

    e = engine(settings, handler)
    req = Request(model="openai/whisper-1", language="en", prompt="names: Kenobi")
    [chunk] = e.transcribe(np.zeros(16000, np.float32), req, lambda f, s: None)
    auth, body = sent[0]
    assert auth == "Bearer sk-or-test"
    assert body["input_audio"]["format"] == "flac"
    assert base64.b64decode(body["input_audio"]["data"])[:4] == b"fLaC"
    assert body["response_format"] == "verbose_json"
    assert body["timestamp_granularities"] == ["segment", "word"]
    assert body["language"] == "en" and body["prompt"] == "names: Kenobi"
    assert chunk.text == "Hi there." and chunk.language == "en" and chunk.cost == 0.002
    assert [w.text for w in chunk.words] == ["Hi", "there."]


def test_plain_model_gets_json_only(settings):
    e = engine(settings, lambda r: httpx.Response(200, json=CATALOG))
    body = e.payload(np.zeros(1600, np.float32), Request(model="acme/plain"), e.info("acme/plain"))
    assert "response_format" not in body


def test_missing_key_is_a_401(settings):
    e = engine(settings, lambda r: httpx.Response(200, json=CATALOG), key=None)
    with pytest.raises(EngineError) as err:
        e.transcribe(np.zeros(1600, np.float32), Request(model="openai/whisper-1"), lambda f, s: None)
    assert err.value.status == 401


def test_provider_error_message_is_passed_on(settings):
    def handler(request):
        if request.method == "GET":
            return httpx.Response(200, json=CATALOG)
        return httpx.Response(402, json={"error": {"code": 402, "message": "Insufficient credits"}})

    e = engine(settings, handler)
    with pytest.raises(EngineError) as err:
        e.transcribe(np.zeros(1600, np.float32), Request(model="openai/whisper-1"), lambda f, s: None)
    assert err.value.status == 402 and "Insufficient credits" in str(err.value)


def test_parse_model_skips_entries_without_id():
    assert parse_model({"name": "x"}) is None
