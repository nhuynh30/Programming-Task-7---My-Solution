"""End-to-end streaming tests: bytes in at the mock, bytes out at the client,
and a complete record in between.
"""

import asyncio
import json
import threading

import httpx
import pytest

from codex_probe.capture import CapturedCall
from codex_probe.config import BackendConfig, ProxyConfig
from codex_probe.proxy import build_app

from .live_server import run_server
from .mock_backend import build_mock_backend

MOCK_BASE_URL = "http://mock.test/v1"


def sse(*chunks: dict) -> bytes:
    """Render dicts as an SSE stream, the way OpenAI does."""
    body = "".join(f"data: {json.dumps(c)}\n\n" for c in chunks)
    return (body + "data: [DONE]\n\n").encode()


CHAT_STREAM = sse(
    {"id": "chatcmpl-1", "model": "qwen", "choices": [
        {"index": 0, "delta": {"role": "assistant", "content": ""}}]},
    {"id": "chatcmpl-1", "choices": [{"index": 0, "delta": {"content": "Hello"}}]},
    {"id": "chatcmpl-1", "choices": [{"index": 0, "delta": {"content": ", world"}}]},
    {"id": "chatcmpl-1", "choices": [{"index": 0, "delta": {"tool_calls": [
        {"index": 0, "id": "call_1", "type": "function",
         "function": {"name": "shell", "arguments": ""}}]}}]},
    {"id": "chatcmpl-1", "choices": [{"index": 0, "delta": {"tool_calls": [
        {"index": 0, "function": {"arguments": '{"cmd":'}}]}}]},
    {"id": "chatcmpl-1", "choices": [{"index": 0, "delta": {"tool_calls": [
        {"index": 0, "function": {"arguments": ' "ls"}'}}]}}]},
    {"id": "chatcmpl-1", "choices": [{"index": 0, "delta": {},
                                      "finish_reason": "tool_calls"}],
     "usage": {"total_tokens": 31}},
)


def make_client(calls: list[CapturedCall], wire_api="chat"):
    config = ProxyConfig(backend=BackendConfig(MOCK_BASE_URL, wire_api=wire_api))
    to_mock = httpx.AsyncClient(transport=httpx.ASGITransport(app=build_mock_backend()))
    app = build_app(config, client=to_mock, on_call=calls.append)
    return httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://probe.test"
    )


async def stream_through(raw: bytes, chunk_size=0, wire_api="chat"):
    """Push `raw` through the proxy as an SSE reply; return (bytes, record)."""
    calls: list[CapturedCall] = []
    async with make_client(calls, wire_api) as client:
        response = await client.post(
            "/v1/chat/completions",
            content=raw,
            headers={"x-mock-sse": "1", "x-mock-chunk-size": str(chunk_size)},
        )
    assert response.status_code == 200
    assert len(calls) == 1
    return response.content, calls[0]


# --- passthrough ------------------------------------------------------------


async def test_stream_reaches_the_client_byte_for_byte():
    received, _ = await stream_through(CHAT_STREAM)
    assert received == CHAT_STREAM


@pytest.mark.parametrize("size", [1, 3, 17, 200])
async def test_chunking_does_not_change_what_the_client_sees(size):
    # The mock splits the stream at deliberately awkward places -- mid-event,
    # mid-JSON, mid-word. None of it may leak through to the client.
    received, _ = await stream_through(CHAT_STREAM, chunk_size=size)
    assert received == CHAT_STREAM


async def test_sse_content_type_survives():
    calls: list[CapturedCall] = []
    async with make_client(calls) as client:
        response = await client.post(
            "/v1/chat/completions", content=CHAT_STREAM, headers={"x-mock-sse": "1"}
        )
    assert "text/event-stream" in response.headers["content-type"]
    # Codex reads the stream to the end; a stale length header would truncate it.
    assert "content-length" not in response.headers


# --- capture ----------------------------------------------------------------


async def test_raw_response_bytes_are_captured_whole():
    _, call = await stream_through(CHAT_STREAM, chunk_size=7)
    assert call.response_body == CHAT_STREAM
    assert call.streamed is True
    assert call.error is None


async def test_request_is_captured_too():
    _, call = await stream_through(CHAT_STREAM)
    assert call.request_body == CHAT_STREAM  # the mock echoes it back as SSE
    assert call.method == "POST"
    assert call.request_path == "v1/chat/completions"
    assert call.upstream_url == "http://mock.test/v1/chat/completions"
    assert call.status_code == 200
    assert call.latency_seconds >= 0


@pytest.mark.parametrize("size", [1, 3, 17, 200])
async def test_reassembly_survives_any_chunking(size):
    """The real payoff: the log entry is identical no matter how the network
    happened to split the stream."""
    _, call = await stream_through(CHAT_STREAM, chunk_size=size)

    message = call.reassembled["choices"][0]["message"]
    assert message["content"] == "Hello, world"
    (tool_call,) = message["tool_calls"]
    assert tool_call["function"]["name"] == "shell"
    assert json.loads(tool_call["function"]["arguments"]) == {"cmd": "ls"}
    assert call.reassembled["choices"][0]["finish_reason"] == "tool_calls"
    assert call.reassembled["usage"] == {"total_tokens": 31}


async def test_responses_api_stream_is_reassembled():
    final = {"id": "resp_1", "status": "completed", "output": [{"type": "message"}]}
    raw = sse(
        {"type": "response.created", "response": {"id": "resp_1"}},
        {"type": "response.output_text.delta", "delta": "hi"},
        {"type": "response.completed", "response": final},
    )
    _, call = await stream_through(raw, chunk_size=5, wire_api="responses")
    assert call.reassembled == final


async def test_non_streaming_json_is_still_recorded():
    # No SSE header, so the mock replies with plain JSON. Same code path.
    calls: list[CapturedCall] = []
    async with make_client(calls) as client:
        await client.post("/v1/chat/completions", content=b'{"stream": false}')

    (call,) = calls
    assert call.streamed is False
    assert call.reassembled["path"] == "v1/chat/completions"


async def test_a_non_json_response_does_not_break_recording():
    # An nginx error page, say. The raw bytes still have to reach the log.
    calls: list[CapturedCall] = []
    async with make_client(calls) as client:
        await client.post(
            "/v1/chat/completions",
            content=b"<html>502 Bad Gateway</html>",
            headers={"x-mock-sse": "1", "x-mock-status": "502"},
        )

    (call,) = calls
    assert call.status_code == 502
    assert call.response_body == b"<html>502 Bad Gateway</html>"
    assert call.reassembled is None


# --- the property the whole design exists for -------------------------------


async def test_chunks_reach_the_client_before_the_stream_ends():
    """Prove the proxy relays live instead of buffering.

    Needs real sockets: httpx's ASGITransport collects the whole body before
    returning, which would mask the very thing we're testing.

    The mock sends its first chunk and then waits for `gate`. The test sets
    `gate` only after it has received a chunk. So:

      - relaying proxy: chunk arrives -> test sets gate -> mock finishes.
      - buffering proxy: proxy waits for the mock, the mock waits for the
        gate, the test waits for the proxy. Nothing moves, and the timeout
        below fails the test.
    """
    gate = threading.Event()

    with run_server(build_mock_backend(gate)) as backend_url:
        config = ProxyConfig(backend=BackendConfig(f"{backend_url}/v1"))
        calls: list[CapturedCall] = []

        with run_server(build_app(config, on_call=calls.append)) as proxy_url:
            async with httpx.AsyncClient(timeout=10) as client:
                async with client.stream(
                    "POST",
                    f"{proxy_url}/v1/chat/completions",
                    content=CHAT_STREAM,
                    headers={"x-mock-sse": "1", "x-mock-chunk-size": "40"},
                ) as response:
                    iterator = response.aiter_raw()

                    first = await asyncio.wait_for(anext(iterator), timeout=3)
                    assert first
                    gate.set()

                    rest = b"".join([chunk async for chunk in iterator])

    assert first + rest == CHAT_STREAM
    assert calls[0].response_body == CHAT_STREAM
