import base64
import sys
import time
from dataclasses import replace

import httpx
import pytest
from fastapi.testclient import TestClient

from local_asr.engines.openrouter import OpenRouterEngine
from local_asr.engines.qwen import LocalEngine
from local_asr.server import create_app
from local_asr.service import SettingsStore, Transcriber
from tests.conftest import FakeLocal, wav_bytes
from tests.test_openrouter import CATALOG


def remote_handler(request: httpx.Request):
    if request.method == "GET":
        return httpx.Response(200, json=CATALOG)
    return httpx.Response(200, json={"text": "Remote words here.", "language": "en", "usage": {"cost": 0.01}})


def make_client(settings, local=None, start_workers=False):
    local = local or FakeLocal()
    store = SettingsStore(settings.data_dir, settings.openrouter_api_key)
    remote = OpenRouterEngine(
        settings, store.openrouter_key, client=httpx.Client(transport=httpx.MockTransport(remote_handler))
    )
    transcriber = Transcriber(settings, local=local, remote=remote, store=store)
    return TestClient(create_app(settings, transcriber, start_workers=start_workers)), local


def test_models_lists_local_and_openrouter(settings):
    client, _ = make_client(settings)
    ids = [m["id"] for m in client.get("/api/v1/audio/transcriptions/models").json()["data"]]
    assert ids == ["local/fake", "acme/plain", "openai/whisper-1"]
    assert client.get("/api/v1/models").json()["data"][0]["engine"] == "local"


def test_json_request_like_openrouter(settings):
    client, local = make_client(settings)
    body = {
        "model": "local/fake",
        "input_audio": {"data": base64.b64encode(wav_bytes()).decode(), "format": "wav"},
        "language": "en",
    }
    r = client.post("/api/v1/audio/transcriptions", json=body)
    assert r.status_code == 200
    assert r.json()["text"] == "Hello there. General Kenobi."
    assert local.requests[-1].align is False  # plain json needs no word times


def test_multipart_request_like_openai_with_verbose_json(settings):
    client, _ = make_client(settings)
    files = {"file": ("clip.wav", wav_bytes(), "audio/wav")}
    data = {"model": "local/fake", "response_format": "verbose_json", "timestamp_granularities[]": "word"}
    out = client.post("/api/v1/audio/transcriptions", files=files, data=data).json()
    assert [s["text"] for s in out["segments"]] == ["Hello there.", "General Kenobi."]
    assert out["words"][0] == {"word": "Hello", "start": 0.0, "end": 0.15}


def test_srt_response(settings):
    client, _ = make_client(settings)
    files = {"file": ("clip.wav", wav_bytes(), "audio/wav")}
    r = client.post("/api/v1/audio/transcriptions", files=files, data={"model": "local/fake", "response_format": "srt"})
    assert r.text.startswith("1\n00:00:00,000 --> ")


def test_openrouter_model_gets_local_word_times(settings):
    settings = replace(settings, openrouter_api_key="sk-or-env")
    client, local = make_client(settings)
    files = {"file": ("clip.wav", wav_bytes(), "audio/wav")}
    data = {"model": "acme/plain", "response_format": "verbose_json", "language": "en"}
    out = client.post("/api/v1/audio/transcriptions", files=files, data=data).json()
    assert local.aligned == [("Remote words here.", "en")]
    assert out["segments"][0]["text"] == "Remote words here."
    assert out["usage"]["cost"] == 0.01


def test_unknown_model_and_language_are_refused(settings):
    client, _ = make_client(settings)
    files = {"file": ("clip.wav", wav_bytes(), "audio/wav")}
    assert client.post("/api/v1/audio/transcriptions", files=files, data={"model": "nope"}).status_code == 404
    r = client.post("/api/v1/audio/transcriptions", files=files, data={"model": "local/fake", "language": "xx"})
    assert r.status_code == 400


def test_api_key_guards_the_api(settings):
    client, _ = make_client(replace(settings, api_key="secret"))
    assert client.get("/api/jobs").status_code == 401
    assert client.get("/api/jobs", headers={"Authorization": "Bearer secret"}).status_code == 200
    assert client.get("/api/health").status_code == 200


def test_health_reports_the_device_of_the_local_models(settings):
    client, _ = make_client(settings, local=FakeLocal(device="cuda"))
    assert client.get("/api/health").json()["device"] == "cuda"


def test_health_without_torch_reports_no_device(settings, monkeypatch):
    monkeypatch.setitem(sys.modules, "torch", None)  # `import torch` now fails, as in a venv synced without an extra
    client, _ = make_client(settings, local=LocalEngine(settings))
    r = client.get("/api/health")
    assert r.status_code == 200
    assert r.json()["device"] is None


def test_settings_store_the_openrouter_key(settings):
    client, _ = make_client(settings)
    assert client.get("/api/settings").json()["openrouter_key"] is None
    assert client.put("/api/settings", json={"openrouter_api_key": "sk-or-ui"}).json()["openrouter_key"] == "settings"
    assert (settings.data_dir / "settings.json").stat().st_mode & 0o077 == 0


@pytest.mark.parametrize("fmt", ["json", "srt", "vtt", "txt"])
def test_job_life_cycle(settings, fmt):
    client, _ = make_client(settings, start_workers=True)
    with client:
        job = client.post(
            "/api/jobs", files={"file": ("talk.wav", wav_bytes(), "audio/wav")}, data={"model": "local/fake"}
        ).json()
        for _ in range(100):
            job = client.get(f"/api/jobs/{job['id']}").json()
            if job["status"] in ("done", "error"):
                break
            time.sleep(0.05)
        assert job["status"] == "done", job
        assert job["media"] == "audio" and job["duration"] == pytest.approx(1.0, abs=0.01)
        r = client.get(f"/api/jobs/{job['id']}/download/{fmt}")
        assert r.status_code == 200
        assert r.headers["content-disposition"] == f'attachment; filename="talk.{fmt}"'
        assert client.get(f"/api/jobs/{job['id']}/media").content == wav_bytes()
        assert client.delete(f"/api/jobs/{job['id']}").status_code == 204
        assert client.get(f"/api/jobs/{job['id']}").status_code == 404
