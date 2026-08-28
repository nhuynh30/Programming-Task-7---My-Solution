"""A stand-in for OpenAI / vLLM.

It echoes back exactly what it received, so a test can assert that what came
out of the proxy is byte-for-byte what went in. Everything about the reply is
controlled by request headers, so one app covers every case.

    x-mock-status: 429       -> reply with that status code instead of 200
"""

from __future__ import annotations

import base64

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse


def build_mock_backend() -> FastAPI:
    app = FastAPI()

    @app.api_route("/{path:path}", methods=["GET", "POST", "PUT", "PATCH", "DELETE"])
    async def echo(path: str, request: Request) -> JSONResponse:
        raw = await request.body()
        return JSONResponse(
            status_code=int(request.headers.get("x-mock-status", 200)),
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
