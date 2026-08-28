"""The shape of one line in a session log.

Written as a JSON Schema rather than a checklist of `assert "x" in entry` so
that it validates *types and values*, not just the presence of keys. An entry
where every field is null is not a valid entry.

A reviewer reading our logs needs to know what they can rely on. This file is
that promise, in a form a machine can check.
"""

from __future__ import annotations

from typing import Any

import jsonschema

_BODY = {
    "type": "object",
    "properties": {
        "headers": {
            "type": "object",
            "additionalProperties": {"type": "string"},
        },
        # Exactly one of these is non-null. Text when the body decoded as
        # UTF-8, base64 when it didn't -- we never drop a body just because it
        # wasn't text.
        "body_text": {"type": ["string", "null"]},
        "body_base64": {"type": ["string", "null"]},
        "body_bytes": {"type": "integer", "minimum": 0},
    },
    "required": ["headers", "body_text", "body_base64", "body_bytes"],
}

LOG_ENTRY_SCHEMA: dict[str, Any] = {
    "$schema": "https://json-schema.org/draft/2020-12/schema",
    "title": "codex-probe log entry",
    "type": "object",
    "properties": {
        "call_id": {"type": "string", "minLength": 1},
        "session_id": {"type": "string", "minLength": 1},
        # Position within the session, from 0. Lets a reader order calls even
        # if two land in the same millisecond.
        "sequence": {"type": "integer", "minimum": 0},
        "timestamp": {"type": "number", "exclusiveMinimum": 0},
        "iso_time": {"type": "string", "minLength": 1},
        "latency_seconds": {"type": "number", "minimum": 0},
        "wire_api": {"enum": ["chat", "responses"]},
        "streamed": {"type": "boolean"},
        "method": {"type": "string", "minLength": 1},
        "request_path": {"type": "string"},
        "upstream_url": {"type": "string", "pattern": "^https?://"},
        "status_code": {"type": "integer", "minimum": 100, "maximum": 599},
        # Non-null only when the call didn't finish cleanly.
        "error": {"type": ["string", "null"]},
        "request": _BODY,
        "response": {
            "allOf": [
                _BODY,
                {
                    "type": "object",
                    "properties": {
                        # The streamed fragments folded back into one object.
                        # Null when there was nothing parseable to fold.
                        "reassembled": {"type": ["object", "null"]},
                    },
                    "required": ["reassembled"],
                },
            ]
        },
    },
    "required": [
        "call_id", "session_id", "sequence", "timestamp", "iso_time",
        "latency_seconds", "wire_api", "streamed", "method", "request_path",
        "upstream_url", "status_code", "error", "request", "response",
    ],
    # Catches a typo'd key that would otherwise be written and never read.
    "additionalProperties": False,
}


def validate_entry(entry: dict[str, Any]) -> None:
    """Raise jsonschema.ValidationError if `entry` isn't a valid log line."""
    jsonschema.validate(entry, LOG_ENTRY_SCHEMA)
