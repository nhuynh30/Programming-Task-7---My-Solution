"""Writing captured calls to disk, one session per file.

JSONL ("JSON Lines"): one complete JSON object per line, no enclosing array.
That format is chosen on purpose -- a JSON array would only be valid once the
closing bracket is written, so a Codex run killed with Ctrl+C would leave an
unparseable file. With JSONL every line already written is already readable,
and `jq` / `wc -l` / `grep` all work on it directly.

Each line is flushed and fsync'd as it is written, for the same reason.
"""

from __future__ import annotations

import base64
import json
import os
import threading
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .capture import CapturedCall
from .schema import validate_entry

# Header names whose values are secrets. Lowercase, because HTTP header names
# are case-insensitive and we compare against `.lower()`.
SENSITIVE_HEADERS = frozenset({
    "authorization",
    "api-key",
    "x-api-key",
    "openai-api-key",
    "proxy-authorization",
    "cookie",
    "set-cookie",
})

REDACTED = "<redacted>"


def redact(headers: dict[str, str], enabled: bool = True) -> dict[str, str]:
    """Blank out secret header values.

    On by default. These logs are meant to be read by a professor, committed
    to a repo, pasted into a report -- and an API key that leaks that way is a
    real key someone can spend money with.
    """
    if not enabled:
        return dict(headers)
    return {
        k: (REDACTED if k.lower() in SENSITIVE_HEADERS else v)
        for k, v in headers.items()
    }


def encode_body(raw: bytes) -> dict[str, Any]:
    """Represent a body in a way JSON can hold, losing nothing.

    Almost every body here is UTF-8 JSON or SSE text, so we store it as text --
    readable in the log without decoding. Anything that isn't valid UTF-8
    (a truncated stream, a gzipped reply from a server that ignored our
    accept-encoding) goes in as base64 rather than being mangled or dropped.
    """
    try:
        return {"body_text": raw.decode("utf-8"), "body_base64": None,
                "body_bytes": len(raw)}
    except UnicodeDecodeError:
        return {"body_text": None, "body_base64": base64.b64encode(raw).decode(),
                "body_bytes": len(raw)}


def to_entry(call: CapturedCall, *, session_id: str, sequence: int,
             redact_auth: bool = True) -> dict[str, Any]:
    """Turn an in-memory CapturedCall into the dict we write to disk."""
    return {
        "call_id": call.call_id,
        "session_id": session_id,
        "sequence": sequence,
        "timestamp": call.timestamp,
        # Redundant with `timestamp`, but a human reading the log should not
        # have to convert unix seconds in their head.
        "iso_time": datetime.fromtimestamp(call.timestamp, timezone.utc).isoformat(),
        "latency_seconds": call.latency_seconds,
        "wire_api": call.wire_api,
        "streamed": call.streamed,
        "method": call.method,
        "request_path": call.request_path,
        "upstream_url": call.upstream_url,
        "status_code": call.status_code,
        "error": call.error,
        "request": {
            "headers": redact(call.request_headers, redact_auth),
            **encode_body(call.request_body),
        },
        "response": {
            "headers": redact(call.response_headers, redact_auth),
            **encode_body(call.response_body),
            "reassembled": call.reassembled,
        },
    }


def new_session_id() -> str:
    """Sortable timestamp plus a short random tail, so two runs started in the
    same second still get different files."""
    return f"{time.strftime('%Y%m%dT%H%M%S')}-{uuid.uuid4().hex[:6]}"


class SessionLog:
    """One file, one session. Append-only, thread-safe."""

    def __init__(self, log_dir: str | Path, session_id: str | None = None,
                 redact_auth: bool = True):
        self.session_id = session_id or new_session_id()
        self.redact_auth = redact_auth

        self.dir = Path(log_dir).expanduser()
        self.dir.mkdir(parents=True, exist_ok=True)
        self.path = self.dir / f"{self.session_id}.jsonl"
        # Create it immediately, so "zero calls were made" is visibly different
        # from "the recorder never started".
        self.path.touch(exist_ok=True)

        self._entries: list[dict[str, Any]] = []
        # The proxy writes from the server thread while the test or user reads
        # from the main one. Without this lock two calls finishing at once
        # could interleave halfway through a line and corrupt the file.
        self._lock = threading.Lock()

    def write_meta(self, config: dict[str, Any]) -> Path:
        """Record the config this session ran with, next to the log.

        This is the evidence for the backend-swap requirement: two sessions
        whose meta files differ only in `backend` prove the swap needed no code
        change.
        """
        path = self.dir / f"{self.session_id}.meta.json"
        path.write_text(json.dumps({"session_id": self.session_id,
                                    "config": config}, indent=2))
        return path

    def append(self, call: CapturedCall) -> dict[str, Any]:
        with self._lock:
            entry = to_entry(call, session_id=self.session_id,
                             sequence=len(self._entries),
                             redact_auth=self.redact_auth)
            # Validate before writing, not after. A malformed entry should
            # surface here, while we can still see which call produced it.
            validate_entry(entry)

            with open(self.path, "a", encoding="utf-8") as fh:
                fh.write(json.dumps(entry, ensure_ascii=False) + "\n")
                fh.flush()
                # flush() moves it out of Python; fsync() moves it out of the
                # OS cache onto the disk. Without this a hard crash can lose
                # lines that looked written.
                os.fsync(fh.fileno())

            self._entries.append(entry)
            return entry

    def entries(self) -> list[dict[str, Any]]:
        """A copy, so a caller can't mutate our record of the session."""
        with self._lock:
            return list(self._entries)

    def read_back(self) -> list[dict[str, Any]]:
        """Re-read from disk. Used by tests to prove that what we returned in
        memory is what actually landed in the file."""
        with open(self.path, "r", encoding="utf-8") as fh:
            return [json.loads(line) for line in fh if line.strip()]
