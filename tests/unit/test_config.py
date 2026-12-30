"""Typed config loading."""

import hashlib
import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from triagelm.config import (
    ChatModelConfig,
    EvalConfig,
    RunSettings,
    load_chat_model_config,
    load_eval_config,
)
from triagelm.schemas import decoding_json_schema

ROOT = Path(__file__).resolve().parents[2]
EVAL_SPEC_RESAMPLES = 1000
EVAL_SPEC_CONFIDENCE = 0.95


def test_eval_config_matches_eval_spec() -> None:
    config = load_eval_config(ROOT / "configs" / "eval.yaml")
    assert (config.n_resamples, config.confidence) == (EVAL_SPEC_RESAMPLES, EVAL_SPEC_CONFIDENCE)
    assert (ROOT / config.kb_dir).is_dir()


@pytest.mark.parametrize(
    "bad", [{"n_resamples": 0}, {"confidence": 1.0}, {"confidence": 0.0}, {"retrieval_k": 0}]
)
def test_eval_config_rejects_bad_values(bad: dict[str, float]) -> None:
    good = {
        "n_resamples": 10,
        "confidence": 0.9,
        "seed": 0,
        "retrieval_k": 1,
        "kb_dir": "data/kb",
        "reports_dir": "reports",
    }
    with pytest.raises(ValidationError):
        EvalConfig.model_validate(good | bad)


GOOD_CHAT: dict[str, object] = {
    "base_url": "https://api.example.com/v1",
    "model": "some-model",
    "route": "frontier",
    "api_key_env": "EXAMPLE_API_KEY",
    "decoding": {"temperature": 0.0, "max_tokens": 512},
    "timeout_s": 30.0,
    "max_retries": 2,
    "backoff_s": 0.5,
    "max_backoff_s": 30.0,
}


def test_chat_model_config_example_loads() -> None:
    config = load_chat_model_config(ROOT / "configs" / "models" / "qwen3-1.7b-vllm.yaml")
    assert (config.model, config.route, config.api_key_env) == ("Qwen/Qwen3-1.7B", "student", None)
    assert config.decoding.enable_thinking is False


def test_chat_model_config_defaults() -> None:
    decoding = ChatModelConfig.model_validate(GOOD_CHAT).decoding
    assert (decoding.seed, decoding.stop, decoding.response_format) == (None, (), "text")
    assert decoding.enable_thinking is None


@pytest.mark.parametrize(
    "bad",
    [
        {"base_url": "file:///etc/passwd"},
        {"base_url": "api.example.com/v1"},
        {"model": ""},
        {"route": "cascade"},
        {"max_retries": -1},
        {"timeout_s": 0},
        {"backoff_s": -1},
        {"api_key": "sk-should-never-be-in-config"},
        {"base_url": "http://api.example.com/v1"},  # the key would travel in cleartext
        {"base_url": "https://user:pass@api.example.com/v1"},
        {"base_url": "https://api.example.com/v1?key=abc"},
        {"base_url": "https:///v1"},
        {"max_backoff_s": 0},
        {"decoding": {"temperature": 0.7, "max_tokens": 9}},  # sampling without top_p
        {"decoding": {"temperature": -0.1, "max_tokens": 512}},
        {"decoding": {"temperature": 0.0, "max_tokens": 0}},
        {"decoding": {"temperature": 0.0, "max_tokens": 9, "response_format": "xml"}},
    ],
)
def test_chat_model_config_rejects_bad_values(bad: dict[str, object]) -> None:
    with pytest.raises(ValidationError):
        ChatModelConfig.model_validate(GOOD_CHAT | bad)


@pytest.mark.parametrize("host", ["localhost", "127.0.0.1", "[::1]"])
def test_plain_http_with_a_key_is_allowed_only_on_loopback(host: str) -> None:
    config = ChatModelConfig.model_validate(GOOD_CHAT | {"base_url": f"http://{host}:8000/v1"})
    assert config.api_key_env == "EXAMPLE_API_KEY"


def test_run_settings_hash_the_schema_only_when_it_is_sent() -> None:
    plain = ChatModelConfig.model_validate(GOOD_CHAT | {"base_url": "https://h.example/v1/"})
    assert RunSettings.of(plain).response_schema_sha256 is None
    assert RunSettings.of(plain).base_url == "https://h.example/v1"
    decoding = {"temperature": 0.0, "max_tokens": 9, "response_format": "json_schema"}
    constrained = ChatModelConfig.model_validate(GOOD_CHAT | {"decoding": decoding})
    schema = json.dumps(decoding_json_schema(), sort_keys=True).encode("utf-8")
    expected = hashlib.sha256(schema).hexdigest()
    assert RunSettings.of(constrained).response_schema_sha256 == expected
