"""Configuration for CodexProbe.

Everything about *which* real backend we forward to lives in this module, as
data. That is deliberate: the assignment requires swapping OpenAI for a local
Qwen server without editing code, so the backend choice has to be a value we
load, not a branch we write.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

# The two wire formats Codex knows how to speak, and the path it appends to
# base_url for each. Codex never sends the full endpoint URL -- it sends
# base_url + one of these -- so we need the mapping in a few places.
WIRE_API_PATHS = {
    "responses": "responses",
    "chat": "chat/completions",
}


class ConfigError(ValueError):
    """Bad config. Subclasses ValueError so a caller can catch either one."""


@dataclass(frozen=True)
class BackendConfig:
    """The real LLM server we forward to.

    Swapping OpenAI -> local Qwen means changing base_url and wire_api here.
    Nothing else in the package should care which one is in use.
    """

    base_url: str
    wire_api: str = "responses"

    # Name of the env var holding the key we forward upstream. Not the key
    # itself -- we don't want secrets sitting in a config file that gets
    # committed. None means "forward whatever Authorization header Codex sent".
    api_key_env: str | None = None

    extra_headers: dict[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.wire_api not in WIRE_API_PATHS:
            raise ConfigError(
                f"wire_api must be one of {sorted(WIRE_API_PATHS)}, got {self.wire_api!r}"
            )

        parsed = urlparse(self.base_url)
        if parsed.scheme not in ("http", "https"):
            raise ConfigError(
                f"base_url needs an http:// or https:// scheme, got {self.base_url!r}"
            )
        if not parsed.netloc:
            raise ConfigError(f"base_url has no host: {self.base_url!r}")

        # Easy mistake: pasting the full endpoint instead of the base. Codex
        # appends "/responses" itself, so base_url ending in it means we'd
        # POST to /v1/responses/responses and get a 404 that looks like an
        # auth problem.
        tail = parsed.path.rstrip("/")
        for suffix in WIRE_API_PATHS.values():
            if tail.endswith("/" + suffix):
                raise ConfigError(
                    f"base_url should stop at /v1, not include /{suffix}: {self.base_url!r}"
                )

    @property
    def expected_path(self) -> str:
        """Path Codex will append, given this wire_api. Used for sanity checks
        and for the quickstart output -- the proxy itself forwards whatever
        path actually arrives rather than assuming this one."""
        return WIRE_API_PATHS[self.wire_api]

    def upstream_url(self, path: str) -> str:
        """Build the real URL for an incoming request path.

        `path` is what our own route captured, e.g. "responses" or
        "chat/completions". We join rather than assume so that anything Codex
        asks for (/models, say) still gets through untouched.
        """
        return f"{self.base_url.rstrip('/')}/{path.lstrip('/')}"

    def resolve_api_key(self) -> str | None:
        """Read the forwarded key out of the environment, if we were told to.

        Missing env var is an error, not a silent None: the whole run would
        otherwise fail later with a confusing 401 from the backend.
        """
        if self.api_key_env is None:
            return None
        try:
            return os.environ[self.api_key_env]
        except KeyError:
            raise ConfigError(
                f"env var {self.api_key_env!r} is not set (api_key_env points at it)"
            ) from None


@dataclass(frozen=True)
class ProxyConfig:
    """Everything the recorder needs: who to forward to, where to listen,
    where to write logs."""

    backend: BackendConfig

    # Loopback only by default. This proxy sees every prompt and the API key,
    # so binding it to 0.0.0.0 should be a deliberate act.
    host: str = "127.0.0.1"

    # 0 means "let the OS pick a free port". start() reads the real port back
    # off the socket, so repeated runs never collide.
    port: int = 0

    log_dir: str = "./codex_probe_logs"

    # Forwarded to the backend if it supports it. We can't *enforce*
    # determinism from out here, we can only pass the request through and
    # record what seed was in play.
    seed: int | None = None

    redact_auth: bool = True

    def __post_init__(self) -> None:
        if not 0 <= self.port <= 65535:
            raise ConfigError(f"port out of range: {self.port}")
        if not self.host:
            raise ConfigError("host must not be empty")

    @property
    def log_path(self) -> Path:
        return Path(self.log_dir).expanduser().resolve()

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ProxyConfig":
        """Build from a plain dict (or parsed JSON).

        Unknown keys are an error rather than being ignored. Since config is
        the *only* way to change backends, a typo like "wire-api" silently
        falling back to a default would send a whole run to the wrong server.
        """
        data = dict(data)

        try:
            backend_data = data.pop("backend")
        except KeyError:
            raise ConfigError("config needs a 'backend' section") from None
        if not isinstance(backend_data, dict):
            raise ConfigError("'backend' must be an object")

        backend = _build(BackendConfig, backend_data, where="backend")
        return _build(cls, data, where="config", backend=backend)

    @classmethod
    def from_json_file(cls, path: str | Path) -> "ProxyConfig":
        with open(path, "r", encoding="utf-8") as fh:
            return cls.from_dict(json.load(fh))

    def to_dict(self) -> dict[str, Any]:
        """Round-trips through from_dict. Written into each session log so a
        reviewer can see exactly what config produced it."""
        return asdict(self)


def _build(cls, data: dict[str, Any], *, where: str, **overrides):
    """Instantiate a config dataclass, rejecting unknown keys with a message
    that names the offender."""
    allowed = {f for f in cls.__dataclass_fields__}
    unknown = set(data) - allowed - set(overrides)
    if unknown:
        raise ConfigError(
            f"unknown key(s) in {where}: {', '.join(sorted(unknown))} "
            f"(allowed: {', '.join(sorted(allowed))})"
        )
    return cls(**{**data, **overrides})
