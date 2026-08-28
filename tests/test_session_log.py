"""Tests for the on-disk log: schema, redaction, and byte fidelity."""

import base64
import json

import jsonschema
import pytest

from codex_probe.capture import CapturedCall
from codex_probe.schema import validate_entry
from codex_probe.session_log import SessionLog, encode_body, redact, to_entry


def make_call(**overrides) -> CapturedCall:
    defaults = dict(
        call_id="abc123",
        timestamp=1735000000.5,
        latency_seconds=1.25,
        method="POST",
        request_path="v1/chat/completions",
        upstream_url="http://127.0.0.1:11434/v1/chat/completions",
        request_headers={"authorization": "Bearer sk-secret", "content-type": "application/json"},
        request_body=b'{"model":"qwen"}',
        status_code=200,
        response_headers={"content-type": "text/event-stream"},
        response_body=b"data: {}\n\n",
        wire_api="chat",
        streamed=True,
        reassembled={"choices": []},
    )
    return CapturedCall(**{**defaults, **overrides})


# --- redaction --------------------------------------------------------------


def test_secrets_are_redacted():
    out = redact({"Authorization": "Bearer sk-live-123", "x-api-key": "k"})
    assert out["Authorization"] == "<redacted>"
    assert out["x-api-key"] == "<redacted>"


def test_redaction_is_case_insensitive():
    # HTTP header names are case-insensitive; a check that isn't would leak.
    assert redact({"AUTHORIZATION": "Bearer x"})["AUTHORIZATION"] == "<redacted>"


def test_ordinary_headers_are_untouched():
    assert redact({"content-type": "application/json"})["content-type"] == "application/json"


def test_redaction_can_be_turned_off():
    out = redact({"authorization": "Bearer sk-1"}, enabled=False)
    assert out["authorization"] == "Bearer sk-1"


def test_no_api_key_reaches_the_file(tmp_path):
    log = SessionLog(tmp_path)
    log.append(make_call())
    assert "sk-secret" not in log.path.read_text()


# --- body encoding ----------------------------------------------------------


def test_text_bodies_are_stored_readable():
    out = encode_body(b'{"a": 1}')
    assert out["body_text"] == '{"a": 1}'
    assert out["body_base64"] is None
    assert out["body_bytes"] == 8


def test_non_utf8_bodies_survive_as_base64():
    # A truncated stream, or a server that gzipped despite being asked not to.
    raw = b"\xff\xfe\x00binary"
    out = encode_body(raw)
    assert out["body_text"] is None
    assert base64.b64decode(out["body_base64"]) == raw


def test_unicode_survives_the_round_trip(tmp_path):
    body = "café ☕ 日本語".encode("utf-8")
    log = SessionLog(tmp_path)
    log.append(make_call(request_body=body))
    assert log.read_back()[0]["request"]["body_text"].encode("utf-8") == body


# --- schema -----------------------------------------------------------------


def test_a_real_entry_validates():
    validate_entry(to_entry(make_call(), session_id="s1", sequence=0))


def test_all_null_entry_is_rejected():
    """The check your friend's version passes and shouldn't.

    A schema that only asks "is the key present?" accepts an entry carrying no
    information at all.
    """
    entry = to_entry(make_call(), session_id="s1", sequence=0)
    with pytest.raises(jsonschema.ValidationError):
        validate_entry({k: None for k in entry})


@pytest.mark.parametrize("field, bad", [
    ("status_code", 99),          # not a real HTTP status
    ("wire_api", "grpc"),         # not one of the two we support
    ("latency_seconds", -1),      # time doesn't run backwards
    ("sequence", -1),
    ("upstream_url", "ftp://x"),  # must be http(s)
    ("streamed", "yes"),          # must be a boolean, not a truthy string
])
def test_bad_values_are_rejected(field, bad):
    entry = to_entry(make_call(), session_id="s1", sequence=0)
    entry[field] = bad
    with pytest.raises(jsonschema.ValidationError):
        validate_entry(entry)


def test_missing_field_is_rejected():
    entry = to_entry(make_call(), session_id="s1", sequence=0)
    del entry["response"]
    with pytest.raises(jsonschema.ValidationError):
        validate_entry(entry)


def test_unexpected_field_is_rejected():
    # Catches a typo'd key that would be written and never read.
    entry = to_entry(make_call(), session_id="s1", sequence=0)
    entry["latency"] = 1
    with pytest.raises(jsonschema.ValidationError):
        validate_entry(entry)


# --- the file ---------------------------------------------------------------


def test_file_exists_even_with_zero_calls(tmp_path):
    log = SessionLog(tmp_path)
    assert log.path.exists()
    assert log.read_back() == []


def test_one_line_per_call_in_order(tmp_path):
    log = SessionLog(tmp_path)
    for i in range(3):
        log.append(make_call(call_id=f"c{i}"))

    lines = log.path.read_text().strip().split("\n")
    assert len(lines) == 3
    assert [json.loads(line)["call_id"] for line in lines] == ["c0", "c1", "c2"]
    assert [json.loads(line)["sequence"] for line in lines] == [0, 1, 2]


def test_memory_and_disk_agree(tmp_path):
    log = SessionLog(tmp_path)
    log.append(make_call())
    log.append(make_call(call_id="second"))
    assert log.entries() == log.read_back()


def test_every_written_line_validates(tmp_path):
    log = SessionLog(tmp_path)
    log.append(make_call())
    log.append(make_call(streamed=False, reassembled=None, error="hung up"))
    for entry in log.read_back():
        validate_entry(entry)


def test_meta_file_records_the_backend(tmp_path):
    log = SessionLog(tmp_path)
    log.write_meta({"backend": {"base_url": "http://127.0.0.1:11434/v1"}})
    meta = json.loads((tmp_path / f"{log.session_id}.meta.json").read_text())
    assert meta["config"]["backend"]["base_url"] == "http://127.0.0.1:11434/v1"


def test_sessions_do_not_share_a_file(tmp_path):
    SessionLog(tmp_path).append(make_call())
    SessionLog(tmp_path).append(make_call())
    assert len(list(tmp_path.glob("*.jsonl"))) == 2
