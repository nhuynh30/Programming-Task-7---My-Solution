"""Server-Sent Events parsing.

No networking in here, on purpose. This module turns a sequence of byte chunks
into a sequence of events, and that is all it does -- which means it can be
tested exhaustively without a server, and the proxy can stay simple.

The one thing to understand: chunk boundaries and event boundaries have nothing
to do with each other. TCP hands us whatever happened to arrive. A single
`read()` might give us half an event, three events, or three-and-a-half. So the
parser has to hold a buffer across calls and only emit events once it has seen
the blank line that terminates one.
"""

from __future__ import annotations

import codecs
import json
from dataclasses import dataclass
from typing import Any

DONE_SENTINEL = "[DONE]"


@dataclass(frozen=True)
class SSEEvent:
    """One dispatched event.

    `event` is the value of the `event:` field (None if the stream didn't send
    one -- the Chat Completions API never does; the Responses API always does).
    `data` is every `data:` line joined with newlines, per the spec.
    """

    data: str
    event: str | None = None

    @property
    def is_done(self) -> bool:
        """OpenAI ends a stream with a literal `data: [DONE]` line. It is not
        JSON, so anything parsing the stream has to skip it explicitly."""
        return self.data.strip() == DONE_SENTINEL

    def json(self) -> Any | None:
        """The payload as parsed JSON, or None if it isn't JSON.

        Returning None rather than raising matters: a backend that dies
        mid-stream can leave a half-written line, and we would rather log a
        broken stream than crash the proxy while relaying one.
        """
        if self.is_done:
            return None
        try:
            return json.loads(self.data)
        except json.JSONDecodeError:
            return None


class SSEParser:
    """Feed it bytes, get back completed events.

    Stateful by necessity -- the leftovers from one chunk are the beginning of
    the next. Make one parser per response, never share one between requests.
    """

    def __init__(self) -> None:
        # UTF-8 characters can be up to 4 bytes, and a chunk can end in the
        # middle of one. A plain bytes.decode() would raise (or with
        # errors="replace", silently corrupt the character). An incremental
        # decoder holds those trailing bytes back until the rest arrives.
        self._decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
        self._buf = ""
        # A chunk ending in "\r" is ambiguous: it might be a line ending on its
        # own, or the first half of a "\r\n". We can't tell until more bytes
        # arrive, so we hold it.
        self._pending_cr = ""

    def feed(self, chunk: bytes) -> list[SSEEvent]:
        """Add bytes; return every event that is now complete (often none)."""
        text = self._pending_cr + self._decoder.decode(chunk)
        self._pending_cr = ""

        if text.endswith("\r"):
            text, self._pending_cr = text[:-1], "\r"

        # The spec allows "\n", "\r\n", or a bare "\r" as a line ending. We
        # normalise everything to "\n" so the rest of the parser only has to
        # think about one case. Ordering matters: replace the two-character
        # form first, or "\r\n" becomes two blank lines and every event gets
        # split in half.
        self._buf += text.replace("\r\n", "\n").replace("\r", "\n")
        return self._drain()

    def close(self) -> list[SSEEvent]:
        """Call when the connection ends. Flushes anything still buffered.

        A well-behaved server ends its last event with a blank line, so this
        usually returns []. A server that got killed mid-response does not, and
        we would rather log that partial event than throw it away.
        """
        tail = self._decoder.decode(b"", final=True)
        self._buf += (self._pending_cr + tail).replace("\r\n", "\n").replace("\r", "\n")
        self._pending_cr = ""

        events = self._drain()
        leftover, self._buf = self._buf, ""
        last = _parse_block(leftover)
        if last is not None:
            events.append(last)
        return events

    def _drain(self) -> list[SSEEvent]:
        """Pull every complete event out of the buffer, leaving the remainder.

        A blank line -- i.e. two newlines in a row -- is what separates one
        event from the next.
        """
        events = []
        while "\n\n" in self._buf:
            block, self._buf = self._buf.split("\n\n", 1)
            event = _parse_block(block)
            if event is not None:
                events.append(event)
        return events


def _parse_block(block: str) -> SSEEvent | None:
    """Turn the text of one event into an SSEEvent, or None if there's nothing
    dispatchable in it (an empty block, or comments only)."""
    data_lines: list[str] = []
    event_name: str | None = None

    for line in block.split("\n"):
        if not line:
            continue
        # A line starting with ":" is a comment. Servers send them as keepalive
        # pings so an idle connection doesn't get closed by a middlebox.
        if line.startswith(":"):
            continue

        field, _, value = line.partition(":")
        # "data: x" and "data:x" mean the same thing -- exactly one leading
        # space is part of the syntax, not the value. Two spaces means the
        # value really does start with a space.
        if value.startswith(" "):
            value = value[1:]

        if field == "data":
            data_lines.append(value)
        elif field == "event":
            event_name = value
        # "id" and "retry" exist too; they control reconnection, which we don't
        # do, so ignoring them is correct rather than lazy.

    if not data_lines and event_name is None:
        return None
    return SSEEvent(data="\n".join(data_lines), event=event_name)


def parse_sse_bytes(raw: bytes) -> list[SSEEvent]:
    """Parse a whole stream at once. Convenience for tests and for reassembling
    a response we already captured in full."""
    parser = SSEParser()
    return parser.feed(raw) + parser.close()
