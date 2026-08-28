"""The public entry point.

Stage 1 only gets us as far as construction -- start()/stop() land in stage 7,
once there is an actual proxy app to run. The class exists now so the config
work has a real consumer and the import path is settled early.
"""

from __future__ import annotations

from typing import Any

from .config import ProxyConfig


class ProxyRecorder:
    """Records every LLM call Codex makes by standing in for its backend.

        recorder = ProxyRecorder(config)
        endpoint = recorder.start()      # put this in config.toml's base_url
        ...                              # run codex
        calls = recorder.stop()
    """

    def __init__(self, config: ProxyConfig | dict[str, Any]):
        # The spec says config is a dict/JSON, but a ProxyConfig is nicer to
        # build in tests, so take either.
        self.config = (
            config if isinstance(config, ProxyConfig) else ProxyConfig.from_dict(config)
        )
        self._calls: list[dict[str, Any]] = []

    @property
    def calls(self) -> list[dict[str, Any]]:
        """Calls recorded so far. Readable mid-run, unlike stop()'s return."""
        return list(self._calls)

    def start(self) -> str:
        raise NotImplementedError("stage 7")

    def stop(self) -> list[dict[str, Any]]:
        raise NotImplementedError("stage 7")

    def __repr__(self) -> str:
        b = self.config.backend
        return (
            f"<ProxyRecorder backend={b.base_url} wire_api={b.wire_api} "
            f"calls={len(self._calls)}>"
        )
