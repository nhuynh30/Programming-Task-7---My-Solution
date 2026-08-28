"""Tests for the SSE parser.

No server involved -- the parser is a pure function of the bytes it's fed, and
that is the whole reason it lives in its own module. It means we can test the
nasty cases (a chunk boundary in the middle of a UTF-8 character) that would be
almost impossible to provoke against a real backend.
"""

import pytest

from codex_probe.sse import SSEParser, parse_sse_bytes

SAMPLE = (
    b'data: {"n": 1}\n\n'
    b'data: {"n": 2}\n\n'
    b"data: [DONE]\n\n"
)


def test_simple_stream():
    events = parse_sse_bytes(SAMPLE)
    assert [e.data for e in events] == ['{"n": 1}', '{"n": 2}', "[DONE]"]
    assert [e.json() for e in events] == [{"n": 1}, {"n": 2}, None]
    assert events[-1].is_done


def test_no_space_after_colon_is_the_same_value():
    # "data:x" and "data: x" both mean x. Exactly one leading space is syntax.
    assert parse_sse_bytes(b"data:hello\n\n")[0].data == "hello"
    assert parse_sse_bytes(b"data:  hello\n\n")[0].data == " hello"


def test_event_field_is_captured():
    raw = b'event: response.completed\ndata: {"ok": true}\n\n'
    (event,) = parse_sse_bytes(raw)
    assert event.event == "response.completed"
    assert event.json() == {"ok": True}


def test_comments_are_ignored():
    # Servers send ": keepalive" pings so idle connections don't get closed.
    raw = b": ping\n\ndata: real\n\n"
    assert [e.data for e in parse_sse_bytes(raw)] == ["real"]


def test_multiline_data_is_joined_with_newlines():
    raw = b"data: line one\ndata: line two\n\n"
    assert parse_sse_bytes(raw)[0].data == "line one\nline two"


def test_crlf_line_endings():
    # The spec allows \r\n. A parser that only splits on "\n\n" finds nothing
    # here and silently logs an empty response.
    raw = b'data: {"n": 1}\r\n\r\ndata: {"n": 2}\r\n\r\n'
    assert [e.json() for e in parse_sse_bytes(raw)] == [{"n": 1}, {"n": 2}]


def test_bare_cr_line_endings():
    raw = b"data: one\r\rdata: two\r\r"
    assert [e.data for e in parse_sse_bytes(raw)] == ["one", "two"]


def test_malformed_json_does_not_raise():
    # A backend can die mid-line. We want a logged broken event, not a crash.
    (event,) = parse_sse_bytes(b'data: {"n": 1\n\n')
    assert event.json() is None
    assert event.data == '{"n": 1'


# --- the incremental part ---------------------------------------------------


@pytest.mark.parametrize("size", [1, 2, 3, 5, 7, 13, 1000])
def test_any_chunk_size_gives_the_same_events(size):
    """The parser must not care where the network split the stream.

    Feeding one byte at a time is the harshest version of this: every event is
    split across dozens of feed() calls, and most calls return nothing.
    """
    parser = SSEParser()
    events = []
    for i in range(0, len(SAMPLE), size):
        events += parser.feed(SAMPLE[i : i + size])
    events += parser.close()

    assert [e.data for e in events] == ['{"n": 1}', '{"n": 2}', "[DONE]"]


def test_split_inside_a_utf8_character():
    # "é" is two bytes in UTF-8. Splitting between them would make a naive
    # decoder either raise or emit a replacement character in its place.
    raw = "data: café\n\n".encode("utf-8")
    cut = raw.index(b"\xc3") + 1

    parser = SSEParser()
    assert parser.feed(raw[:cut]) == []
    events = parser.feed(raw[cut:]) + parser.close()
    assert [e.data for e in events] == ["café"]


def test_split_between_cr_and_lf():
    # The worst boundary: a chunk ending in "\r" is either a line ending or the
    # first half of "\r\n", and we can't know until the next chunk arrives.
    parser = SSEParser()
    events = parser.feed(b"data: one\r")
    events += parser.feed(b"\n\r\n")
    events += parser.close()
    assert [e.data for e in events] == ["one"]


def test_incomplete_final_event_is_flushed_by_close():
    # No trailing blank line: the connection dropped. Keep what we have.
    parser = SSEParser()
    assert parser.feed(b"data: partial") == []
    assert [e.data for e in parser.close()] == ["partial"]


def test_close_on_a_clean_stream_yields_nothing_extra():
    parser = SSEParser()
    assert len(parser.feed(SAMPLE)) == 3
    assert parser.close() == []


def test_blank_input():
    assert parse_sse_bytes(b"") == []
    assert parse_sse_bytes(b"\n\n\n\n") == []
