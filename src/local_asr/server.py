"""The HTTP server: the web UI, the job API it uses, and an OpenRouter-compatible transcription API for agents.

Routes are listed in README.md (API) and served live at /docs and /openapi.json.
"""

import base64
import binascii
import tempfile
from contextlib import asynccontextmanager
from importlib.resources import files
from pathlib import Path

from fastapi import Depends, FastAPI, File, Form, HTTPException, UploadFile
from fastapi import Request as HttpRequest
from fastapi.responses import FileResponse, JSONResponse, PlainTextResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from starlette.concurrency import run_in_threadpool

from . import __version__
from .audio import AudioError, decode
from .config import Settings
from .engines.base import EngineError, Request
from .jobs import JobRunner, JobStore
from .languages import CODE_TO_NAME, can_align, is_known, to_code
from .service import Transcriber
from .transcript import FORMATS

TEXT_FORMATS = {"text": "txt", "srt": "srt", "vtt": "vtt"}


def _language(value: str | None) -> str | None:
    if value and not is_known(value):
        raise HTTPException(400, f"Unknown language {value!r}: use a code such as 'en' or 'auto'.")
    return to_code(value)


def create_app(settings: Settings, transcriber: Transcriber | None = None, start_workers: bool = True) -> FastAPI:
    transcriber = transcriber or Transcriber(settings)
    store = JobStore(settings.data_dir)
    runner = JobRunner(store, transcriber, settings.remote_workers)

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        if start_workers:
            runner.start()
        yield

    app = FastAPI(title="local-asr", version=__version__, docs_url="/docs", redoc_url=None, lifespan=lifespan)
    app.state.transcriber, app.state.store, app.state.runner = transcriber, store, runner

    def auth(http: HttpRequest) -> None:
        if not settings.api_key:
            return
        header = http.headers.get("authorization", "")
        token = header.removeprefix("Bearer ").strip() if header.startswith("Bearer ") else ""
        if token != settings.api_key and http.headers.get("x-api-key") != settings.api_key:
            raise HTTPException(401, "Missing or wrong API key (LOCAL_ASR_API_KEY).")

    def openrouter_key(http: HttpRequest) -> str | None:
        """A per-request OpenRouter key: X-OpenRouter-Key, or a sk-or- bearer token when the server has no key."""
        explicit = http.headers.get("x-openrouter-key")
        if explicit:
            return explicit.strip()
        header = http.headers.get("authorization", "")
        if not settings.api_key and header.startswith("Bearer sk-or-"):
            return header.removeprefix("Bearer ").strip()
        return None

    protected = [Depends(auth)]

    @app.exception_handler(EngineError)
    def _engine_error(_, exc: EngineError):
        return JSONResponse({"error": {"code": exc.status, "message": str(exc)}}, status_code=exc.status)

    @app.exception_handler(AudioError)
    def _audio_error(_, exc: AudioError):
        return JSONResponse({"error": {"code": 400, "message": f"Unreadable audio: {exc}"}}, status_code=400)

    # -- status ----------------------------------------------------------------------------------------------------

    @app.get("/api/health")
    def health():
        try:
            device = transcriber.local.device()
        except EngineError:
            device = None  # torch is not installed
        return {
            "status": "ok",
            "version": __version__,
            "auth": bool(settings.api_key),
            "default_model": settings.default_model,
            "device": device,
            "local_loaded": transcriber.local.loaded(),
            "openrouter": {"key": transcriber.store.key_source(), "catalog_error": transcriber.remote.catalog_error},
        }

    @app.get("/api/languages", dependencies=protected)
    def languages():
        return {"data": [{"code": c, "name": n, "align": can_align(c)} for c, n in CODE_TO_NAME.items()]}

    # -- settings --------------------------------------------------------------------------------------------------

    class SettingsBody(BaseModel):
        openrouter_api_key: str | None = None

    @app.get("/api/settings", dependencies=protected)
    def get_settings():
        return {"openrouter_key": transcriber.store.key_source(), "default_model": settings.default_model}

    @app.put("/api/settings", dependencies=protected)
    def put_settings(body: SettingsBody):
        if transcriber.store.key_source() == "env":
            raise HTTPException(409, "The OpenRouter key comes from OPENROUTER_API_KEY; change it there.")
        transcriber.store.set_openrouter_key(body.openrouter_api_key)
        return get_settings()

    # -- OpenRouter-compatible API ---------------------------------------------------------------------------------

    @app.get("/api/v1/audio/transcriptions/models", dependencies=protected)
    @app.get("/api/v1/models", dependencies=protected)
    def models():
        return {"data": [m.to_dict() for m in transcriber.models()]}

    @app.post("/api/v1/audio/transcriptions", dependencies=protected)
    async def transcriptions(http: HttpRequest):
        """OpenRouter's /audio/transcriptions: JSON with base64 `input_audio`, or an OpenAI-style multipart upload."""
        ctype = http.headers.get("content-type", "")
        if ctype.startswith("multipart/form-data"):
            form = await http.form()
            upload = form.get("file")
            if upload is None or isinstance(upload, str):
                raise HTTPException(400, "multipart requests need a `file` part")
            audio_bytes, suffix = await upload.read(), Path(upload.filename or "audio").suffix
            fields = {k: v for k, v in form.items() if isinstance(v, str)}
            granularities = [v for k, v in form.multi_items() if k.startswith("timestamp_granularities")]
        else:
            try:
                fields = await http.json()
                audio = fields.get("input_audio") or {}
                audio_bytes = base64.b64decode(audio.get("data") or "", validate=True)
            except ValueError, binascii.Error, AttributeError:
                message = "JSON requests need `input_audio.data` (base64) and `input_audio.format`"
                raise HTTPException(400, message) from None
            suffix = "." + str(audio.get("format") or "wav").lstrip(".")
            granularities = list(fields.get("timestamp_granularities") or [])
        if not audio_bytes:
            raise HTTPException(400, "empty audio")
        model = str(fields.get("model") or settings.default_model)
        response_format = str(fields.get("response_format") or "json")
        if response_format not in ("json", "verbose_json", *TEXT_FORMATS):
            raise HTTPException(400, f"response_format must be json, verbose_json, {', '.join(TEXT_FORMATS)}")
        # Timed formats get word times from the aligner: segments are cut from them.
        request = Request(
            model=model,
            language=_language(fields.get("language")),
            prompt=fields.get("prompt") or None,
            align=response_format in ("verbose_json", "srt", "vtt"),
            openrouter_key=openrouter_key(http),
        )
        transcriber.engine_for(model)  # 404 before decoding
        with tempfile.NamedTemporaryFile(suffix=suffix, dir=settings.data_dir) as tmp:
            tmp.write(audio_bytes)
            tmp.flush()
            samples = decode(Path(tmp.name))
        transcript = await run_in_threadpool(transcriber.transcribe, samples, request)
        if response_format in TEXT_FORMATS:
            render, media = FORMATS[TEXT_FORMATS[response_format]]
            return PlainTextResponse(render(transcript), media_type=media)
        if response_format == "json":
            usage = {"seconds": transcript.duration, **({"cost": transcript.cost} if transcript.cost else {})}
            return {"text": transcript.text, "usage": usage}
        # As OpenAI and OpenRouter do: segments always, words when asked for.
        return transcript.to_dict(words="word" in granularities)

    # -- jobs ------------------------------------------------------------------------------------------------------

    def _job(job_id: str):
        try:
            return store.get(job_id)
        except KeyError:
            raise HTTPException(404, "No such job") from None

    @app.post("/api/jobs", status_code=201, dependencies=protected)
    def create_job(
        file: UploadFile = File(...),
        model: str = Form(""),
        language: str = Form(""),
        prompt: str = Form(""),
        align: bool = Form(True),
    ):
        model = model or settings.default_model
        transcriber.engine_for(model)
        job = store.create(
            file.file, file.filename or "audio", model=model, language=_language(language), prompt=prompt or None,
            align=align,
        )  # fmt: skip
        runner.submit(job)
        return job.to_dict()

    @app.get("/api/jobs", dependencies=protected)
    def list_jobs():
        return {"data": [j.to_dict() for j in store.list()]}

    @app.get("/api/jobs/{job_id}", dependencies=protected)
    def get_job(job_id: str):
        return _job(job_id).to_dict()

    @app.delete("/api/jobs/{job_id}", status_code=204, dependencies=protected)
    def delete_job(job_id: str):
        job = _job(job_id)
        if job.status in ("queued", "running"):
            runner.cancel(job_id)
        store.delete(job_id)
        return Response(status_code=204)

    @app.get("/api/jobs/{job_id}/transcript", dependencies=protected)
    def job_transcript(job_id: str):
        _job(job_id)
        try:
            return store.transcript(job_id).to_dict()
        except KeyError:
            raise HTTPException(409, "The job has no transcript yet") from None

    @app.get("/api/jobs/{job_id}/download/{fmt}", dependencies=protected)
    def job_download(job_id: str, fmt: str):
        job = _job(job_id)
        try:
            transcript = store.transcript(job_id)
        except KeyError:
            raise HTTPException(409, "The job has no transcript yet") from None
        stem = Path(job.filename).stem or job.id
        if fmt == "json":
            body, media = JSONResponse(transcript.to_dict()).body, "application/json"
        elif fmt in FORMATS:
            render, media = FORMATS[fmt]
            body = render(transcript).encode("utf-8")
        else:
            raise HTTPException(404, "Formats: json, srt, vtt, txt")
        headers = {"Content-Disposition": f'attachment; filename="{stem}.{fmt}"'}
        return Response(body, media_type=media, headers=headers)

    @app.get("/api/jobs/{job_id}/media", dependencies=protected)
    def job_media(job_id: str):
        _job(job_id)
        return FileResponse(store.input_path(job_id))

    # -- web UI ----------------------------------------------------------------------------------------------------

    web = files("local_asr") / "web"
    if web.is_dir() and (web / "index.html").is_file():
        app.mount("/", StaticFiles(directory=str(web), html=True), name="web")
    else:

        @app.get("/", include_in_schema=False)
        def no_ui():
            return PlainTextResponse("local-asr API is running. The web UI is not built; see /docs for the API.")

    return app
