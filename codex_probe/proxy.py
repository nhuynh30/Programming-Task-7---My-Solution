"""The reverse proxy.

Stage 2 handles ordinary request/response only -- it waits for the whole reply
before sending anything back. That is wrong for Codex, which streams, and gets
fixed in stage 4. Everything else here (URL mapping, header handling, error
handling) is final.
"""

from __future__ import annotations

import contextlib
from typing import AsyncIterator

import httpx
from fastapi import FastAPI, Request, Response
from fastapi.responses import JSONResponse

from .config import ProxyConfig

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
    "content-length",   # our body length may differ; the server recomputes
    "content-encoding", # httpx already decompressed .content, so this would lie
}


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
    # an uncompressed stream is one less thing to get wrong in stage 4.
    headers["accept-encoding"] = "identity"
    return headers


def build_response_headers(incoming) -> dict[str, str]:
    return {k: v for k, v in incoming.items() if k.lower() not in _DROP_FROM_RESPONSE}


def build_app(config: ProxyConfig, client: httpx.AsyncClient | None = None) -> FastAPI:
    """Create the proxy application.

    Pass `client` to supply your own HTTP client -- the tests use that to point
    at an in-process mock backend instead of opening a real socket. When it's
    None we make one and close it with the app.
    """

    owns_client = client is None
    if client is None:
        # read=None means no read timeout. An agent turn can legitimately take
        # minutes; httpx's 5s default would kill it mid-thought.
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

    @app.api_route(
        "/{path:path}", methods=["GET", "POST", "PUT", "PATCH", "DELETE"]
    )
    async def proxy(path: str, request: Request) -> Response:
        cfg: ProxyConfig = request.app.state.config
        http: httpx.AsyncClient = request.app.state.client

        # Raw bytes. Never json.loads() then json.dumps() -- that would change
        # key order and spacing, and "forward unchanged" means these bytes.
        body = await request.body()
        url = cfg.backend.upstream_url(strip_endpoint_prefix(path))

        try:
            upstream = await http.request(
                request.method,
                url,
                content=body,
                headers=build_request_headers(request.headers, cfg),
                params=request.query_params,
            )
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

        return Response(
            content=upstream.content,
            status_code=upstream.status_code,
            headers=build_response_headers(upstream.headers),
        )

    return app
