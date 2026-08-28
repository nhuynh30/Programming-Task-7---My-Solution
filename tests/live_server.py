"""Run an app on a real socket, for the few tests that need one.

Most tests use httpx's ASGITransport, which hands requests straight to an app
object -- fast, and no ports to collide. But ASGITransport collects the whole
response body before returning it, which is exactly the behaviour one of our
tests is trying to rule out. So that test needs a genuine TCP connection.

The same threaded-uvicorn pattern is what ProxyRecorder.start() will use, so
this is a preview of stage 7.
"""

from __future__ import annotations

import contextlib
import threading
import time
from typing import Iterator

import uvicorn


@contextlib.contextmanager
def run_server(app, host: str = "127.0.0.1") -> Iterator[str]:
    """Serve `app` in a background thread; yield its base URL.

    port=0 asks the OS for any free port, which we read back off the socket
    once it's bound. Hard-coding a port number makes tests fail for whoever
    happens to have something else running on it.
    """
    config = uvicorn.Config(app, host=host, port=0, log_level="warning")
    server = uvicorn.Server(config)

    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()

    deadline = time.monotonic() + 10
    while not server.started:
        if time.monotonic() > deadline:
            raise RuntimeError("server did not start within 10s")
        time.sleep(0.01)

    port = server.servers[0].sockets[0].getsockname()[1]
    try:
        yield f"http://{host}:{port}"
    finally:
        server.should_exit = True
        thread.join(timeout=10)
