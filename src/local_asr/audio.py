"""Decode any file ffmpeg reads into 16 kHz mono float32, cut long audio at quiet points, encode pieces for upload."""

import subprocess
from pathlib import Path

import numpy as np

SAMPLE_RATE = 16000


class AudioError(Exception):
    """The file holds no audio ffmpeg can decode."""


def decode(path: Path) -> np.ndarray:
    """The first audio stream of `path` as 16 kHz mono float32 samples."""
    cmd = [
        "ffmpeg", "-nostdin", "-v", "error", "-i", str(path),
        "-map", "0:a:0", "-ac", "1", "-ar", str(SAMPLE_RATE), "-f", "f32le", "pipe:1",
    ]  # fmt: skip
    proc = subprocess.run(cmd, capture_output=True, check=False)
    if proc.returncode != 0:
        detail = proc.stderr.decode("utf-8", "replace").strip().splitlines()
        raise AudioError(detail[-1] if detail else "ffmpeg could not read the file")
    samples = np.frombuffer(proc.stdout, dtype=np.float32).copy()
    if samples.size == 0:
        raise AudioError("the file has no audio")
    return samples


def encode_flac(samples: np.ndarray) -> bytes:
    """16 kHz mono float32 samples as a FLAC file (lossless, about half the size of WAV)."""
    cmd = [
        "ffmpeg", "-nostdin", "-v", "error", "-f", "f32le", "-ar", str(SAMPLE_RATE), "-ac", "1", "-i", "pipe:0",
        "-c:a", "flac", "-f", "flac", "pipe:1",
    ]  # fmt: skip
    proc = subprocess.run(cmd, input=samples.astype(np.float32).tobytes(), capture_output=True, check=False)
    if proc.returncode != 0:
        raise AudioError(proc.stderr.decode("utf-8", "replace").strip() or "ffmpeg could not encode FLAC")
    return proc.stdout


def duration(samples: np.ndarray) -> float:
    return round(samples.size / SAMPLE_RATE, 3)


def split(
    samples: np.ndarray, max_seconds: float, search_seconds: float = 15.0, window_seconds: float = 0.3
) -> list[tuple[int, int]]:
    """Sample ranges no longer than `max_seconds`, each cut at the quietest window of the last `search_seconds`.

    Cutting in a pause keeps words whole, so each piece can be transcribed and timed on its own.
    """
    total = samples.size
    limit = int(max_seconds * SAMPLE_RATE)
    if limit <= 0:
        raise ValueError("max_seconds must be positive")
    if total <= limit:
        return [(0, total)]
    window = max(1, int(window_seconds * SAMPLE_RATE))
    hop = max(1, SAMPLE_RATE // 100)
    search = min(int(search_seconds * SAMPLE_RATE), limit - window)
    energy = np.concatenate([[0.0], np.cumsum(samples.astype(np.float64) ** 2)])
    ranges = []
    start = 0
    while total - start > limit:
        lo, hi = start + limit - search, start + limit - window
        starts = np.arange(lo, hi + 1, hop)
        sums = energy[starts + window] - energy[starts]
        cut = int(starts[int(np.argmin(sums))] + window // 2)
        ranges.append((start, cut))
        start = cut
    ranges.append((start, total))
    return ranges
