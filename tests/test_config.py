from pathlib import Path

import pytest

from local_asr.config import DEFAULT_LOCAL_MODELS, Settings
from local_asr.languages import can_align, is_known, to_code


def test_defaults():
    s = Settings.from_env({})
    assert s.local_models == DEFAULT_LOCAL_MODELS
    assert s.default_model == "local/qwen3-asr-1.7b"
    assert s.openrouter_api_key is None and s.api_key is None


def test_env_overrides():
    s = Settings.from_env(
        {
            "LOCAL_ASR_DATA": "/tmp/x",
            "LOCAL_ASR_MODELS": "small=/models/qwen-0.6b, local/big=org/repo",
            "OPENROUTER_API_KEY": "sk-or-1",
            "LOCAL_ASR_THREADS": "6",
        }
    )
    assert s.data_dir == Path("/tmp/x")
    assert s.local_models == {"local/small": "/models/qwen-0.6b", "local/big": "org/repo"}
    assert s.default_model == "local/small"
    assert s.openrouter_api_key == "sk-or-1" and s.threads == 6


def test_bad_models_value():
    with pytest.raises(ValueError):
        Settings.from_env({"LOCAL_ASR_MODELS": "no-equals-sign"})


def test_languages():
    assert to_code("English") == "en" and to_code("zh") == "zh" and to_code("auto") is None
    assert is_known("auto") and is_known("tr") and not is_known("klingon")
    assert can_align("en") and not can_align("tr") and not can_align("ja")
