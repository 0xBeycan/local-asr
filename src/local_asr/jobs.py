"""Transcription jobs: kept on disk under <data>/jobs/<id>/, run by background workers.

Local-model jobs run one at a time (the engine holds one lock); OpenRouter jobs run on LOCAL_ASR_REMOTE_WORKERS
threads of their own, so a long local job never holds up a remote one. A job left queued or running when the
server stopped is queued again at start.
"""

import json
import queue
import shutil
import threading
import time
import uuid
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import BinaryIO

from .audio import AudioError, decode, duration
from .engines.base import Canceled, EngineError, Request
from .service import Transcriber
from .transcript import Transcript

VIDEO_SUFFIXES = {".mp4", ".mov", ".mkv", ".webm", ".avi", ".m4v", ".mpeg", ".mpg", ".wmv", ".flv", ".3gp"}


@dataclass
class Job:
    id: str
    filename: str
    model: str
    language: str | None = None
    prompt: str | None = None
    align: bool = True
    status: str = "queued"  # queued, running, done, error, canceled
    stage: str = "queued"
    progress: float = 0.0
    error: str | None = None
    media: str = "audio"  # audio or video, for the player
    size: int = 0
    duration: float | None = None
    detected_language: str | None = None
    cost: float | None = None
    created: float = field(default_factory=time.time)
    started: float | None = None
    finished: float | None = None

    def to_dict(self) -> dict:
        return asdict(self)


class JobStore:
    def __init__(self, data_dir: Path):
        self.root = data_dir / "jobs"
        self.root.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()

    def _dir(self, job_id: str) -> Path:
        if not job_id.isalnum():
            raise KeyError(job_id)
        return self.root / job_id

    def create(self, upload: BinaryIO, filename: str, **options) -> Job:
        name = Path(filename or "audio").name
        suffix = Path(name).suffix.lower()
        job = Job(
            id=uuid.uuid4().hex[:12], filename=name, media="video" if suffix in VIDEO_SUFFIXES else "audio", **options
        )
        folder = self._dir(job.id)
        folder.mkdir(parents=True)
        with open(folder / f"input{suffix}", "wb") as out:
            shutil.copyfileobj(upload, out, length=1 << 20)
        job.size = (folder / f"input{suffix}").stat().st_size
        self.save(job)
        return job

    def save(self, job: Job) -> None:
        with self._lock:
            path = self._dir(job.id) / "job.json"
            if not path.parent.exists():
                return  # deleted while it ran
            tmp = path.with_suffix(".tmp")
            tmp.write_text(json.dumps(job.to_dict()))
            tmp.replace(path)

    def get(self, job_id: str) -> Job:
        try:
            data = json.loads((self._dir(job_id) / "job.json").read_text())
        except FileNotFoundError, ValueError:
            raise KeyError(job_id) from None
        return Job(**data)

    def list(self) -> list[Job]:
        jobs = []
        for folder in self.root.iterdir():
            try:
                jobs.append(self.get(folder.name))
            except KeyError:
                continue
        return sorted(jobs, key=lambda j: j.created, reverse=True)

    def input_path(self, job_id: str) -> Path:
        found = sorted(self._dir(job_id).glob("input*"))
        if not found:
            raise KeyError(job_id)
        return found[0]

    def save_transcript(self, job_id: str, transcript: Transcript) -> None:
        (self._dir(job_id) / "transcript.json").write_text(json.dumps(transcript.to_dict(), ensure_ascii=False))

    def transcript(self, job_id: str) -> Transcript:
        try:
            return Transcript.from_dict(json.loads((self._dir(job_id) / "transcript.json").read_text()))
        except FileNotFoundError:
            raise KeyError(job_id) from None

    def delete(self, job_id: str) -> None:
        folder = self._dir(job_id)
        if not folder.exists():
            raise KeyError(job_id)
        shutil.rmtree(folder)


class JobRunner:
    def __init__(self, store: JobStore, transcriber: Transcriber, remote_workers: int = 3):
        self.store = store
        self.transcriber = transcriber
        self.local_queue: queue.Queue[str] = queue.Queue()
        self.remote_queue: queue.Queue[str] = queue.Queue()
        self.canceled: set[str] = set()
        self.threads = [threading.Thread(target=self._work, args=(self.local_queue,), daemon=True)]
        self.threads += [
            threading.Thread(target=self._work, args=(self.remote_queue,), daemon=True)
            for _ in range(max(1, remote_workers))
        ]

    def start(self) -> None:
        for job in sorted(self.store.list(), key=lambda j: j.created):
            if job.status in ("queued", "running"):
                job.status, job.stage, job.progress = "queued", "queued", 0.0
                self.store.save(job)
                self.submit(job)
        for thread in self.threads:
            thread.start()

    def submit(self, job: Job) -> None:
        local = self.transcriber.is_local(job.model)
        (self.local_queue if local else self.remote_queue).put(job.id)

    def cancel(self, job_id: str) -> None:
        self.canceled.add(job_id)

    def _work(self, jobs: queue.Queue) -> None:
        while True:
            job_id = jobs.get()
            try:
                self.run(job_id)
            finally:
                jobs.task_done()

    def run(self, job_id: str) -> None:
        try:
            job = self.store.get(job_id)
        except KeyError:
            return
        if job_id in self.canceled:
            return
        job.status, job.stage, job.started = "running", "decoding", time.time()
        self.store.save(job)

        def progress(fraction: float, stage: str) -> None:
            if job_id in self.canceled:
                raise Canceled()
            job.progress, job.stage = round(min(max(fraction, 0.0), 1.0), 3), stage
            self.store.save(job)

        try:
            samples = decode(self.store.input_path(job_id))
            job.duration = duration(samples)
            request = Request(model=job.model, language=job.language, prompt=job.prompt, align=job.align)
            transcript = self.transcriber.transcribe(samples, request, progress)
            self.store.save_transcript(job_id, transcript)
            job.status, job.stage, job.progress = "done", "done", 1.0
            job.detected_language, job.cost = transcript.language, transcript.cost
        except Canceled:
            job.status, job.stage = "canceled", "canceled"
        except (AudioError, EngineError, KeyError) as exc:
            job.status, job.stage, job.error = "error", "error", str(exc)
        except Exception as exc:  # a model or library failure: keep the server alive, report it on the job
            job.status, job.stage, job.error = "error", "error", f"{type(exc).__name__}: {exc}"
        job.finished = time.time()
        self.canceled.discard(job_id)
        self.store.save(job)
