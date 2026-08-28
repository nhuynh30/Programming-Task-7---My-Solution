import json
from pathlib import Path

import pytest

from codex_probe import BackendConfig, ConfigError, ProxyConfig, ProxyRecorder

CONFIG_DIR = Path(__file__).resolve().parents[1] / "configs"


def make(**backend_kwargs):
    defaults = {"base_url": "https://api.openai.com/v1", "wire_api": "responses"}
    return ProxyConfig(backend=BackendConfig(**{**defaults, **backend_kwargs}))


# --- validation -------------------------------------------------------------


def test_rejects_unknown_wire_api():
    with pytest.raises(ConfigError, match="wire_api"):
        make(wire_api="completions")


@pytest.mark.parametrize("bad", ["api.openai.com/v1", "ftp://x/v1", "https://"])
def test_rejects_malformed_base_url(bad):
    with pytest.raises(ConfigError):
        make(base_url=bad)


@pytest.mark.parametrize(
    "bad",
    [
        "https://api.openai.com/v1/responses",
        "http://127.0.0.1:8000/v1/chat/completions",
        "http://127.0.0.1:8000/v1/responses/",  # trailing slash still caught
    ],
)
def test_rejects_base_url_that_already_includes_the_endpoint(bad):
    # Codex appends the endpoint itself; including it here gives /responses/responses.
    with pytest.raises(ConfigError, match="should stop at /v1"):
        make(base_url=bad)


def test_rejects_bad_port():
    with pytest.raises(ConfigError, match="port"):
        ProxyConfig(backend=BackendConfig("https://api.openai.com/v1"), port=99999)


def test_unknown_key_is_an_error_not_ignored():
    # A typo here would silently send a whole run to the wrong backend.
    with pytest.raises(ConfigError, match="wire-api"):
        ProxyConfig.from_dict(
            {"backend": {"base_url": "https://api.openai.com/v1", "wire-api": "chat"}}
        )


def test_missing_backend_section():
    with pytest.raises(ConfigError, match="backend"):
        ProxyConfig.from_dict({"port": 8135})


# --- url building -----------------------------------------------------------


@pytest.mark.parametrize(
    "base, path, expected",
    [
        ("https://api.openai.com/v1", "responses", "https://api.openai.com/v1/responses"),
        ("https://api.openai.com/v1/", "/responses", "https://api.openai.com/v1/responses"),
        ("http://127.0.0.1:8000/v1", "chat/completions", "http://127.0.0.1:8000/v1/chat/completions"),
        ("http://127.0.0.1:8000/v1", "models", "http://127.0.0.1:8000/v1/models"),
    ],
)
def test_upstream_url(base, path, expected):
    wire = "chat" if "chat" in path else "responses"
    assert BackendConfig(base, wire_api=wire).upstream_url(path) == expected


def test_expected_path_matches_wire_api():
    assert BackendConfig("https://x/v1", "responses").expected_path == "responses"
    assert BackendConfig("http://x/v1", "chat").expected_path == "chat/completions"


# --- api key ----------------------------------------------------------------


def test_resolve_api_key_reads_env(monkeypatch):
    monkeypatch.setenv("SOME_KEY", "sk-test")
    assert make(api_key_env="SOME_KEY").backend.resolve_api_key() == "sk-test"


def test_resolve_api_key_missing_env_is_loud(monkeypatch):
    monkeypatch.delenv("SOME_KEY", raising=False)
    with pytest.raises(ConfigError, match="SOME_KEY"):
        make(api_key_env="SOME_KEY").backend.resolve_api_key()


def test_no_api_key_env_means_passthrough():
    assert make().backend.resolve_api_key() is None


# --- round trip -------------------------------------------------------------


def test_to_dict_round_trips():
    cfg = ProxyConfig.from_dict(json.loads((CONFIG_DIR / "qwen-vllm.json").read_text()))
    assert ProxyConfig.from_dict(cfg.to_dict()) == cfg


@pytest.mark.parametrize("name, wire", [("openai.json", "responses"), ("qwen-vllm.json", "chat"), ("qwen-ollama.json", "chat")])
def test_shipped_configs_load(name, wire):
    cfg = ProxyConfig.from_json_file(CONFIG_DIR / name)
    assert cfg.backend.wire_api == wire


def test_the_two_configs_differ_only_in_the_backend():
    a = ProxyConfig.from_json_file(CONFIG_DIR / "openai.json")
    b = ProxyConfig.from_json_file(CONFIG_DIR / "qwen-vllm.json")
    # This is the "config-only swap" requirement, asserted.
    assert a.backend != b.backend
    assert (a.host, a.port, a.log_dir) == (b.host, b.port, b.log_dir)


# --- recorder ---------------------------------------------------------------


def test_recorder_accepts_a_dict():
    r = ProxyRecorder({"backend": {"base_url": "http://127.0.0.1:8000/v1", "wire_api": "chat"}})
    assert r.config.backend.wire_api == "chat"
    assert r.calls == []
