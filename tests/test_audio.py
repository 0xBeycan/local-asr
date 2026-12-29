import numpy as np
import pytest

from local_asr.audio import SAMPLE_RATE, AudioError, decode, encode_flac, split
from tests.conftest import wav_bytes


def test_short_audio_is_one_piece():
    assert split(np.zeros(SAMPLE_RATE * 5, np.float32), max_seconds=10) == [(0, SAMPLE_RATE * 5)]


def test_long_audio_is_cut_in_the_quiet_part():
    rng = np.random.default_rng(0)
    samples = rng.normal(0, 0.3, SAMPLE_RATE * 25).astype(np.float32)
    quiet = slice(int(SAMPLE_RATE * 7.0), int(SAMPLE_RATE * 7.6))
    samples[quiet] = 0.0
    ranges = split(samples, max_seconds=10, search_seconds=5)
    cut = ranges[0][1]
    assert quiet.start <= cut <= quiet.stop
    assert ranges[-1][1] == samples.size
    assert all(b - a <= SAMPLE_RATE * 10 for a, b in ranges)
    assert all(ranges[i][1] == ranges[i + 1][0] for i in range(len(ranges) - 1))


def test_decode_and_encode_round_trip(tmp_path):
    path = tmp_path / "tone.wav"
    path.write_bytes(wav_bytes(1.0))
    samples = decode(path)
    assert samples.dtype == np.float32
    assert abs(samples.size - SAMPLE_RATE) < 100
    assert encode_flac(samples)[:4] == b"fLaC"


def test_decode_refuses_a_file_without_audio(tmp_path):
    path = tmp_path / "notes.txt"
    path.write_text("not audio")
    with pytest.raises(AudioError):
        decode(path)
