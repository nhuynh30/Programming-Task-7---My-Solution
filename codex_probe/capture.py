"""What one recorded LLM call looks like in memory.

Kept in its own module so both the proxy (which produces these) and the
recorder (which writes them to disk) can import it without importing each
other.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class CapturedCall:
    """One request/response pair, captured whole.

    Bodies are stored as raw bytes rather than parsed objects. The assignment
    asks for the *unabridged* input and output, and bytes are the only
    representation that can't quietly lose something -- key order, float
    formatting, a field we didn't anticipate.
    """

    call_id: str
    timestamp: float          # unix seconds, for ordering across sessions
    latency_seconds: float

    method: str
    request_path: str         # the path Codex asked us for, e.g. "v1/responses"
    upstream_url: str         # the URL we actually forwarded to

    request_headers: dict[str, str]
    request_body: bytes

    status_code: int
    response_headers: dict[str, str]
    response_body: bytes      # exactly the bytes the backend sent, SSE and all

    wire_api: str
    streamed: bool

    # For a streamed call, the SSE chunks folded back into the single object a
    # non-streaming request would have returned. None when we couldn't make
    # sense of the stream; the raw bytes above are still there either way.
    reassembled: dict[str, Any] | None = None

    # Set when the client hung up (or the backend died) before the stream
    # finished, so a short log entry can be told apart from a complete one.
    error: str | None = field(default=None)
