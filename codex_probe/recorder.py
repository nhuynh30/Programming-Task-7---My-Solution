"""The public API.

    recorder = ProxyRecorder(config)
    endpoint = recorder.start()     # "http://127.0.0.1:8135/v1"
    ...                             # run Codex against `endpoint`
    calls = recorder.stop()

`start()` and `stop()` are ordinary blocking functions, but the server they
control is asynchronous. The bridge is a background thread running its own
event loop: the caller's thread stays free to do whatever it likes (sleep,
prompt, shell out to `codex`) while the proxy serves requests.
"""

from __future__ import annotations

import threading
import time
from typing import Any

import uvicorn

from .capture import CapturedCall
from .config import ProxyConfig
from .proxy import build_app
from .session_log import SessionLog

STARTUP_TIMEOUT = 15.0
SHUTDOWN_TIMEOUT = 15.0


class ProxyRecorder:
    """Records every LLM call Codex makes, and decides which backend serves it."""

    def __init__(self, config: ProxyConfig | dict[str, Any]):
        # Accept either the typed object or a plain dict, so the quickstart can
        # be a literal without importing two extra classes.
        self.config = (
            config if isinstance(config, ProxyConfig) else ProxyConfig.from_dict(config)
        )

        self.log = SessionLog(
            self.config.log_dir, redact_auth=self.config.redact_auth
        )

        self._server: uvicorn.Server | None = None
        self._thread: threading.Thread | None = None
        self._endpoint: str | None = None

    # -- lifecycle -----------------------------------------------------------

    def start(self) -> str:
        """Start the proxy; return the base_url to point Codex at."""
        if self._server is not None:
            raise RuntimeError("already started")

        self.log.write_meta(self.config.to_dict())

        app = build_app(self.config, on_call=self._on_call)
        server = uvicorn.Server(
            uvicorn.Config(
                app,
                host=self.config.host,
                port=self.config.port,
                log_level="warning",  # our own output would otherwise drown in access logs
            )
        )

        # daemon=True so a forgotten stop() can't keep the interpreter alive.
        thread = threading.Thread(target=server.run, daemon=True,
                                  name="codex-probe-server")
        thread.start()

        deadline = time.monotonic() + STARTUP_TIMEOUT
        while not server.started:
            if not thread.is_alive() or time.monotonic() > deadline:
                raise RuntimeError(
                    f"proxy failed to start on {self.config.host}:{self.config.port} "
                    "(port already in use?)"
                )
            time.sleep(0.01)

        # With port=0 the OS picks a free port; the only way to learn which one
        # is to ask the bound socket. This is why start() *returns* the
        # endpoint rather than you constructing it yourself.
        port = server.servers[0].sockets[0].getsockname()[1]

        self._server, self._thread = server, thread
        self._endpoint = f"http://{self.config.host}:{port}/v1"
        return self._endpoint

    def stop(self) -> list[dict[str, Any]]:
        """Stop the proxy; return this session's calls in the order they ran."""
        if self._server is None:
            raise RuntimeError("stop() called before start()")

        # uvicorn polls this flag, finishes in-flight requests, then unwinds
        # its loop -- which triggers the app's lifespan shutdown, which closes
        # the httpx client.
        self._server.should_exit = True
        self._thread.join(timeout=SHUTDOWN_TIMEOUT)

        self._server = self._thread = self._endpoint = None
        return self.log.entries()

    def __enter__(self) -> "ProxyRecorder":
        self.start()
        return self

    def __exit__(self, *exc) -> None:
        self.stop()

    # -- inspection ----------------------------------------------------------

    @property
    def endpoint(self) -> str | None:
        """The URL Codex should use, or None if not running."""
        return self._endpoint

    @property
    def calls(self) -> list[dict[str, Any]]:
        """Calls recorded so far -- readable while the proxy is still running."""
        return self.log.entries()

    @property
    def log_path(self):
        return self.log.path

    def config_toml(self, provider: str = "codex_probe", model: str = "") -> str:
        """The block to paste into ~/.codex/config.toml for this session.

        Generated rather than written by hand because the port can change every
        run, and a stale port is a confusing failure -- Codex reports a
        connection error, not "you edited the wrong number".
        """
        backend = self.config.backend
        return "\n".join([
            f"model = {model or '<your-model-id>'!r}",
            f"model_provider = {provider!r}",
            "",
            f"[model_providers.{provider}]",
            f"name = {provider!r}",
            f"base_url = {self._endpoint or '<call start() first>'!r}",
            f"wire_api = {backend.wire_api!r}",
            f"env_key = {(backend.api_key_env or 'CODEX_PROBE_DUMMY_KEY')!r}",
        ]).replace("'", '"')

    def _on_call(self, call: CapturedCall) -> None:
        """Called by the proxy from the server thread, once per finished call."""
        self.log.append(call)

    def __repr__(self) -> str:
        state = self._endpoint or "stopped"
        return (f"<ProxyRecorder {state} -> {self.config.backend.base_url} "
                f"({self.config.backend.wire_api}) calls={len(self.log.entries())}>")
