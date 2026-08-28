"""A stand-in for OpenAI / vLLM.

By default it echoes back exactly what it received, so a test can assert that
what came out of the proxy is byte-for-byte what went in. Everything about the
reply is controlled by request headers, so one app covers every case.

    x-mock-status: 429      -> reply with that status code instead of 200
    x-mock-sse: 1           -> reply with text/event-stream, using the request
                               body as the literal bytes to send
    x-mock-chunk-size: 7    -> emit those bytes 7 at a time, so tests can split
                               events at deliberately awkward places
"""

from __future__ import annotations

import asyncio
import base64
import threading
from typing import AsyncIterator

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, StreamingResponse


def build_mock_backend(gate: threading.Event | None = None) -> FastAPI:
    """Build the mock app.

    If `gate` is given, the SSE handler stops after its first chunk and waits
    for the event to be set. That lets a test prove the proxy is relaying
    live: the test can only set the gate once it has received that first
    chunk, so the stream can only finish if the proxy forwarded it early.
    A proxy that buffered would wait for a stream that is waiting for it.

    It's a threading.Event, not an asyncio one, because the test and the
    server may be running on different event loops in different threads.
    """
    app = FastAPI()

    @app.api_route("/{path:path}", methods=["GET", "POST", "PUT", "PATCH", "DELETE"])
    async def echo(path: str, request: Request):
        raw = await request.body()
        status = int(request.headers.get("x-mock-status", 200))

        if request.headers.get("x-mock-sse"):
            size = int(request.headers.get("x-mock-chunk-size", 0)) or len(raw) or 1

            async def emit() -> AsyncIterator[bytes]:
                for i in range(0, len(raw), size):
                    yield raw[i : i + size]
                    if gate is not None and i == 0:
                        # Poll rather than block: this coroutine must not stop
                        # the server's event loop while it waits. The deadline
                        # turns a failing test into a failure, not a hang.
                        deadline = asyncio.get_event_loop().time() + 5
                        while not gate.is_set():
                            if asyncio.get_event_loop().time() > deadline:
                                break
                            await asyncio.sleep(0.005)

            return StreamingResponse(
                emit(), status_code=status, media_type="text/event-stream"
            )

        return JSONResponse(
            status_code=status,
            content={
                "path": path,
                "method": request.method,
                "query": str(request.url.query),
                # base64 so the test compares bytes, not text that JSON might
                # have re-encoded on the way through.
                "body_b64": base64.b64encode(raw).decode(),
                "headers": dict(request.headers),
            },
        )

    return app
