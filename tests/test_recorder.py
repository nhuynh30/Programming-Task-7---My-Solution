"""End-to-end tests of the public API, over real sockets.

These are the tests that exercise what the assignment actually asks for: start
a recorder, make requests to the endpoint it hands back exactly as Codex would,
stop it, and check what came out.
"""

import json

import httpx
import pytest

from codex_probe import ProxyRecorder
from codex_probe.schema import validate_entry

from .live_server import run_server
from .mock_backend import build_mock_backend

SSE_REPLY = (
    b'data: {"id":"c1","choices":[{"index":0,"delta":{"content":"hi"}}]}\n\n'
    b"data: [DONE]\n\n"
)


@pytest.fixture
def backend():
    """A mock LLM server on a real port, torn down after each test."""
    with run_server(build_mock_backend()) as url:
        yield url


@pytest.fixture
def recorder(backend, tmp_path):
    """A started recorder pointed at that server, stopped afterwards."""
    rec = ProxyRecorder({
        "backend": {"base_url": f"{backend}/v1", "wire_api": "chat"},
        # port 0 means "any free port" -- tests must never fight over a number.
        "port": 0,
        "log_dir": str(tmp_path),
    })
    rec.start()
    yield rec
    if rec.endpoint is not None:
        rec.stop()


def call(endpoint, body=b'{"model":"qwen"}', **headers) -> httpx.Response:
    """Do what Codex does: POST to <endpoint>/chat/completions."""
    return httpx.post(f"{endpoint}/chat/completions", content=body,
                      headers=headers, timeout=10)


# --- start() ----------------------------------------------------------------


def test_start_returns_a_usable_endpoint(recorder):
    assert recorder.endpoint.startswith("http://127.0.0.1:")
    assert recorder.endpoint.endswith("/v1")
    # port=0 was in the config; a real port must have been chosen for us.
    assert int(recorder.endpoint.rsplit(":", 1)[1].split("/")[0]) > 0


def test_starting_twice_is_an_error(recorder):
    with pytest.raises(RuntimeError):
        recorder.start()


def test_stop_before_start_is_an_error(tmp_path):
    rec = ProxyRecorder({"backend": {"base_url": "http://x.test/v1"}, "log_dir": str(tmp_path)})
    with pytest.raises(RuntimeError):
        rec.stop()


# --- recording --------------------------------------------------------------


def test_a_call_is_recorded(recorder):
    assert call(recorder.endpoint).status_code == 200

    calls = recorder.stop()
    assert len(calls) == 1
    entry = calls[0]
    validate_entry(entry)
    assert entry["method"] == "POST"
    assert entry["request_path"] == "v1/chat/completions"
    assert entry["status_code"] == 200
    assert json.loads(entry["request"]["body_text"]) == {"model": "qwen"}


def test_calls_are_recorded_in_order(recorder):
    for i in range(3):
        call(recorder.endpoint, body=json.dumps({"n": i}).encode())

    calls = recorder.stop()
    assert [json.loads(c["request"]["body_text"])["n"] for c in calls] == [0, 1, 2]
    assert [c["sequence"] for c in calls] == [0, 1, 2]


def test_a_streamed_call_is_relayed_and_reassembled(recorder):
    response = call(recorder.endpoint, body=SSE_REPLY, **{"x-mock-sse": "1",
                                                          "x-mock-chunk-size": "9"})
    # The client sees the original bytes despite our awkward chunking...
    assert response.content == SSE_REPLY

    (entry,) = recorder.stop()
    # ...and the log has both the raw stream and the folded-up version.
    assert entry["streamed"] is True
    assert entry["response"]["body_text"].encode() == SSE_REPLY
    assert entry["response"]["reassembled"]["choices"][0]["message"]["content"] == "hi"


def test_calls_are_visible_before_stop(recorder):
    call(recorder.endpoint)
    assert len(recorder.calls) == 1  # no need to stop to inspect


def test_an_error_status_is_still_recorded(recorder):
    assert call(recorder.endpoint, **{"x-mock-status": "429"}).status_code == 429
    (entry,) = recorder.stop()
    assert entry["status_code"] == 429


# --- the log file -----------------------------------------------------------


def test_disk_matches_what_stop_returned(recorder, tmp_path):
    call(recorder.endpoint)
    call(recorder.endpoint)
    calls = recorder.stop()

    (path,) = tmp_path.glob("*.jsonl")
    on_disk = [json.loads(line) for line in path.read_text().splitlines() if line]
    assert on_disk == calls


def test_the_log_survives_never_calling_stop(recorder, tmp_path):
    """The realistic failure: Codex crashes, or you Ctrl+C the run.

    Lines are flushed and fsync'd as they happen, so the file is complete even
    though stop() was never reached.
    """
    call(recorder.endpoint)
    (path,) = tmp_path.glob("*.jsonl")
    assert len(path.read_text().strip().split("\n")) == 1


def test_secrets_do_not_reach_the_log(recorder, tmp_path):
    # x-mock-sse makes the backend reply with the bytes we sent, so its reply
    # can't echo our headers back at us the way the default echo route does.
    call(recorder.endpoint, body=SSE_REPLY,
         authorization="Bearer sk-do-not-log-me", **{"x-mock-sse": "1"})
    recorder.stop()

    (path,) = tmp_path.glob("*.jsonl")
    assert "sk-do-not-log-me" not in path.read_text()
    assert json.loads(path.read_text())["request"]["headers"]["authorization"] == "<redacted>"


def test_redaction_does_not_touch_bodies(recorder):
    """Deliberate limitation, worth stating.

    We redact *headers* we record. We never rewrite a body -- doing so would
    break the byte-for-byte passthrough this whole project is built on. If a
    backend echoes a key back inside its response, it lands in the log, and
    that is the backend's bug to fix, not ours to paper over.
    """
    call(recorder.endpoint, authorization="Bearer sk-echoed-back")
    (entry,) = recorder.stop()

    assert entry["request"]["headers"]["authorization"] == "<redacted>"
    assert "sk-echoed-back" in entry["response"]["body_text"]


# --- ergonomics -------------------------------------------------------------


def test_context_manager_starts_and_stops(backend, tmp_path):
    with ProxyRecorder({"backend": {"base_url": f"{backend}/v1", "wire_api": "chat"},
                        "port": 0, "log_dir": str(tmp_path)}) as rec:
        call(rec.endpoint)
        endpoint = rec.endpoint

    assert rec.endpoint is None          # stopped on the way out
    assert len(rec.calls) == 1
    with pytest.raises(httpx.ConnectError):
        call(endpoint)                    # and the port really is closed


def test_config_toml_names_this_session(recorder):
    block = recorder.config_toml(provider="probe_local", model="qwen2.5-coder")
    assert f'base_url = "{recorder.endpoint}"' in block
    assert 'wire_api = "chat"' in block
    assert 'model = "qwen2.5-coder"' in block


# --- the requirement the whole project is about -----------------------------


def test_swapping_backends_is_config_only(backend, tmp_path):
    """Two sessions, two backends, identical code.

    The only difference between these dicts is the `backend` section -- which
    is the acceptance criterion, made executable.
    """
    def run(base_url, wire_api):
        rec = ProxyRecorder({
            "backend": {"base_url": base_url, "wire_api": wire_api},
            "port": 0, "log_dir": str(tmp_path),
        })
        rec.start()
        call(rec.endpoint)
        return rec.stop()

    openai_like = run(f"{backend}/v1", "responses")
    qwen_like = run(f"{backend}/v1", "chat")

    assert openai_like[0]["wire_api"] == "responses"
    assert qwen_like[0]["wire_api"] == "chat"
    # Both real: two sessions, two files, both valid.
    assert len(list(tmp_path.glob("*.jsonl"))) == 2
    for entry in openai_like + qwen_like:
        validate_entry(entry)
