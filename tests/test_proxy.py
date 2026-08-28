import base64
import json

import httpx
import pytest

from codex_probe.config import BackendConfig, ProxyConfig
from codex_probe.proxy import build_app, strip_endpoint_prefix

from .mock_backend import build_mock_backend

# The mock runs in-process, so the hostname is never resolved -- only the path
# matters. "/v1" here stands in for OpenAI's "/v1".
MOCK_BASE_URL = "http://mock.test/v1"


def make_client(**backend_kwargs) -> httpx.AsyncClient:
    """A client that talks to our proxy, whose own client talks to the mock.

    ASGITransport hands requests straight to an app object instead of going
    over a socket, so both hops are real code but no ports are involved.
    """
    defaults = {"base_url": MOCK_BASE_URL, "wire_api": "responses"}
    config = ProxyConfig(backend=BackendConfig(**{**defaults, **backend_kwargs}))

    to_mock = httpx.AsyncClient(transport=httpx.ASGITransport(app=build_mock_backend()))
    proxy = build_app(config, client=to_mock)
    return httpx.AsyncClient(
        transport=httpx.ASGITransport(app=proxy), base_url="http://probe.test"
    )


async def post(path="/v1/responses", content=b"{}", **kwargs):
    async with make_client(**kwargs.pop("backend", {})) as c:
        r = await c.post(path, content=content, **kwargs)
    assert r.status_code == 200, r.text
    return r.json()


# --- path mapping -----------------------------------------------------------


@pytest.mark.parametrize(
    "given, expected",
    [
        ("v1/responses", "responses"),
        ("/v1/responses", "responses"),
        ("v1/chat/completions", "chat/completions"),
        ("v1", ""),
        ("responses", "responses"),  # pointed at us without the /v1
        ("v1beta/models", "v1beta/models"),  # only an exact "v1" segment is ours
    ],
)
def test_strip_endpoint_prefix(given, expected):
    assert strip_endpoint_prefix(given) == expected


async def test_request_lands_on_the_right_backend_path():
    echoed = await post("/v1/responses")
    # base_url "http://mock.test/v1" + "responses"
    assert echoed["path"] == "v1/responses"


async def test_unknown_paths_are_forwarded_too():
    # We don't hard-code the two endpoints; anything Codex asks for gets through.
    echoed = await post("/v1/models", content=b"")
    assert echoed["path"] == "v1/models"


async def test_query_string_is_preserved():
    echoed = await post("/v1/responses?api-version=2024-05-01")
    assert echoed["query"] == "api-version=2024-05-01"


# --- faithful passthrough ---------------------------------------------------


async def test_body_is_forwarded_byte_for_byte():
    # Deliberately ugly: odd spacing, non-alphabetical keys, unicode, a float
    # that would re-serialize differently. A proxy that parses and re-dumps
    # JSON fails this test; one that forwards bytes passes it.
    payload = b'{"zeta":1,  "alpha":  2,\n"t":1.50,"s":"caf\xc3\xa9 \\u00e9"}'
    echoed = await post(content=payload)
    assert base64.b64decode(echoed["body_b64"]) == payload


async def test_empty_body_is_fine():
    echoed = await post(content=b"")
    assert base64.b64decode(echoed["body_b64"]) == b""


async def test_status_code_is_relayed():
    async with make_client() as c:
        r = await c.post("/v1/responses", content=b"{}", headers={"x-mock-status": "429"})
    assert r.status_code == 429


# --- headers ----------------------------------------------------------------


async def test_normal_headers_pass_through():
    echoed = await post(headers={"x-request-id": "abc123"})
    assert echoed["headers"]["x-request-id"] == "abc123"


async def test_hop_by_hop_headers_are_dropped():
    echoed = await post(headers={"te": "trailers", "upgrade": "h2c"})
    assert "te" not in echoed["headers"]
    assert "upgrade" not in echoed["headers"]


async def test_content_length_is_recomputed_not_copied():
    # A stale Content-Length is how proxies truncate bodies. Ours must reflect
    # the bytes actually sent, whatever the incoming header claimed.
    body = b'{"hello":"world"}'
    echoed = await post(content=body, headers={"content-length": "99999"})
    assert echoed["headers"]["content-length"] == str(len(body))


async def test_api_key_from_env_replaces_whatever_codex_sent(monkeypatch):
    monkeypatch.setenv("PROBE_TEST_KEY", "sk-real")
    echoed = await post(
        headers={"authorization": "Bearer sk-dummy-from-codex"},
        backend={"api_key_env": "PROBE_TEST_KEY"},
    )
    assert echoed["headers"]["authorization"] == "Bearer sk-real"


async def test_authorization_passes_through_when_no_env_configured():
    echoed = await post(headers={"authorization": "Bearer sk-from-codex"})
    assert echoed["headers"]["authorization"] == "Bearer sk-from-codex"


async def test_extra_headers_are_added():
    echoed = await post(backend={"extra_headers": {"x-tenant": "cs101"}})
    assert echoed["headers"]["x-tenant"] == "cs101"


# --- failure handling -------------------------------------------------------


async def test_unreachable_backend_gives_a_useful_502():
    config = ProxyConfig(backend=BackendConfig("http://127.0.0.1:1/v1"))
    app = build_app(config)
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://probe.test"
    ) as c:
        r = await c.post("/v1/responses", content=b"{}")

    assert r.status_code == 502
    message = r.json()["error"]["message"]
    assert "127.0.0.1:1" in message  # tells you which server we tried
