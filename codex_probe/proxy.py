"""The reverse proxy.

Forwards every request to the configured backend and relays the reply back
unchanged, streaming or not, while keeping a copy of both for the log.

The important property is that the copy is free: bytes go out to Codex the
instant they arrive, and only then get appended to our buffer. Nothing waits on
us. If we got that backwards -- buffer the whole reply, then send it -- Codex
would still *work*, but the user would stare at a blank screen for thirty
seconds and then see the entire answer appear at once. Observing something is
supposed to not change it.
"""

from __future__ import annotations

import contextlib
import json
import time
import uuid
from typing import AsyncIterator, Callable

import httpx
from fastapi import FastAPI, Request, Response
from fastapi.responses import JSONResponse, StreamingResponse

from .capture import CapturedCall
from .config import ProxyConfig
from .reassembly import reassemble
from .sse import SSEParser

# We hand Codex an endpoint ending in /v1 because that is the shape it expects
# for base_url. That /v1 is purely our own namespace though -- whatever prefix
# the real backend needs already lives in backend.base_url. So we strip it back
# off before forwarding.
ENDPOINT_PREFIX = "v1"

# Headers that describe THIS connection rather than the message being carried.
# HTTP calls these "hop-by-hop": they are meaningful between two directly
# connected parties and must not be passed on to a third. Forwarding a stale
# Content-Length is the classic way to get a truncated or hung response.
HOP_BY_HOP = frozenset(
    {
        "connection",
        "keep-alive",
        "proxy-authenticate",
        "proxy-authorization",
        "te",
        "trailer",
        "transfer-encoding",
        "upgrade",
    }
)

_DROP_FROM_REQUEST = HOP_BY_HOP | {
    "host",            # must name the upstream host, not us; httpx sets it
    "content-length",  # httpx recomputes from the body we hand it
    "accept-encoding", # we set our own, see below
}

_DROP_FROM_RESPONSE = HOP_BY_HOP | {
    "content-length",   # we stream, so the length isn't known when we reply
    "content-encoding", # we asked for identity, so claiming gzip would lie
}

# Called once per completed call. The recorder supplies one in stage 6; until
# then the tests supply a list-appender and the default does nothing.
OnCall = Callable[[CapturedCall], None]


def strip_endpoint_prefix(path: str) -> str:
    """Turn the path we received into the path to ask the backend for.

        "v1/responses"  -> "responses"
        "v1"            -> ""
        "responses"     -> "responses"   (someone pointed at us without /v1)
    """
    path = path.lstrip("/")
    if path == ENDPOINT_PREFIX:
        return ""
    prefix = ENDPOINT_PREFIX + "/"
    if path.startswith(prefix):
        return path[len(prefix) :]
    return path


def build_request_headers(incoming, config: ProxyConfig) -> dict[str, str]:
    headers = {k: v for k, v in incoming.items() if k.lower() not in _DROP_FROM_REQUEST}

    # If the config names an env var, that key wins over whatever Codex sent.
    # This is what lets Codex hold a dummy key for a local server while we
    # supply the real one (or vice versa).
    key = config.backend.resolve_api_key()
    if key is not None:
        headers["authorization"] = f"Bearer {key}"

    headers.update(config.backend.extra_headers)

    # Ask the backend not to compress. We have to read this body to log it, and
    # a gzipped SSE stream would have to be decompressed before we could parse
    # events out of it -- and then the Content-Encoding header we pass on would
    # be a lie. Asking for identity makes the whole problem go away.
    headers["accept-encoding"] = "identity"
    return headers


def build_response_headers(incoming) -> dict[str, str]:
    return {k: v for k, v in incoming.items() if k.lower() not in _DROP_FROM_RESPONSE}


def build_app(
    config: ProxyConfig,
    client: httpx.AsyncClient | None = None,
    on_call: OnCall | None = None,
) -> FastAPI:
    """Create the proxy application.

    Pass `client` to supply your own HTTP client -- the tests use that to point
    at an in-process mock backend instead of opening a real socket. When it's
    None we make one and close it with the app.

    `on_call` receives a CapturedCall once each request finishes.
    """

    owns_client = client is None
    if client is None:
        # read=None means no read timeout. An agent turn can legitimately take
        # minutes, and a streaming connection can sit idle between tokens;
        # httpx's 5s default would kill it mid-thought.
        timeout = httpx.Timeout(None, connect=15.0)
        client = httpx.AsyncClient(timeout=timeout, follow_redirects=True)

    @contextlib.asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        """Runs on server startup/shutdown. We only need the shutdown half:
        close the client we opened, leave a caller-supplied one alone."""
        try:
            yield
        finally:
            if owns_client:
                await client.aclose()

    app = FastAPI(lifespan=lifespan)
    app.state.config = config
    app.state.client = client
    app.state.on_call = on_call

    @app.api_route("/{path:path}", methods=["GET", "POST", "PUT", "PATCH", "DELETE"])
    async def proxy(path: str, request: Request) -> Response:
        cfg: ProxyConfig = request.app.state.config
        http: httpx.AsyncClient = request.app.state.client
        notify: OnCall | None = request.app.state.on_call

        # Raw bytes. Never json.loads() then json.dumps() -- that would change
        # key order and spacing, and "forward unchanged" means these bytes.
        body = await request.body()
        url = cfg.backend.upstream_url(strip_endpoint_prefix(path))
        headers = build_request_headers(request.headers, cfg)

        call_id = uuid.uuid4().hex
        wall_clock = time.time()
        # monotonic() for the duration: it can't jump backwards if the system
        # clock is adjusted mid-request, which time() can.
        started = time.perf_counter()

        upstream_request = http.build_request(
            request.method,
            url,
            content=body,
            headers=headers,
            params=request.query_params,
        )
        try:
            # stream=True means "give me the headers now, hold the body open".
            # Without it httpx waits for the last byte before returning, which
            # is exactly the buffering we're trying to avoid.
            upstream = await http.send(upstream_request, stream=True)
        except httpx.RequestError as exc:
            # Couldn't reach the backend at all. Codex would otherwise show a
            # bare connection error with no hint about which server we tried.
            return JSONResponse(
                status_code=502,
                content={
                    "error": {
                        "message": f"codex-probe could not reach {url}: {exc}",
                        "type": "upstream_unreachable",
                    }
                },
            )

        response_headers = build_response_headers(upstream.headers)
        content_type = upstream.headers.get("content-type", "")
        is_sse = "text/event-stream" in content_type.lower()

        def record(captured: bytes, error: str | None) -> None:
            if notify is None:
                return
            notify(
                CapturedCall(
                    call_id=call_id,
                    timestamp=wall_clock,
                    latency_seconds=time.perf_counter() - started,
                    method=request.method,
                    request_path=path,
                    upstream_url=str(upstream_request.url),
                    request_headers=headers,
                    request_body=body,
                    status_code=upstream.status_code,
                    response_headers=dict(upstream.headers),
                    response_body=captured,
                    wire_api=cfg.backend.wire_api,
                    streamed=is_sse,
                    reassembled=_summarise(captured, is_sse, cfg.backend.wire_api),
                    error=error,
                )
            )

        async def relay() -> AsyncIterator[bytes]:
            """Pass bytes through, keeping a copy.

            Same code path whether or not this is a stream: a plain JSON reply
            is just a stream that happens to arrive in one or two pieces.
            """
            captured = bytearray()
            error: str | None = None
            try:
                # aiter_raw, not aiter_bytes: raw gives us the bytes exactly as
                # they came off the wire, with no decoding applied.
                async for chunk in upstream.aiter_raw():
                    # Client first, always. The copy is an afterthought and has
                    # to stay one.
                    yield chunk
                    captured.extend(chunk)
            except (httpx.HTTPError, GeneratorExit) as exc:
                # Backend died, or Codex hung up on us mid-stream. Either way
                # we still want the partial capture in the log.
                error = f"{type(exc).__name__}: {exc}"
                raise
            finally:
                with contextlib.suppress(Exception):
                    await upstream.aclose()
                record(bytes(captured), error)

        return StreamingResponse(
            relay(),
            status_code=upstream.status_code,
            headers=response_headers,
        )

    return app


def _summarise(raw: bytes, is_sse: bool, wire_api: str) -> dict | None:
    """Best-effort readable version of the response body.

    Never raises: this is a convenience field on top of the raw bytes, and a
    weird reply from a backend must not be able to break the log.
    """
    if not raw:
        return None
    try:
        if is_sse:
            parser = SSEParser()
            return reassemble(wire_api, parser.feed(raw) + parser.close())
        parsed = json.loads(raw)
        return parsed if isinstance(parsed, dict) else {"_value": parsed}
    except Exception:
        return None
