"""Start the recorder, print the config.toml to paste into Codex, wait.

    python examples/quickstart.py configs/qwen-ollama.json --model qwen2.5-coder

Run it, follow the printed instructions in a second terminal, then Ctrl+C here
to see what was captured. It deliberately does not shell out to `codex` itself:
the point of the exercise is that Codex runs completely normally and has no
idea we exist.
"""

from __future__ import annotations

import argparse
import json
import signal
import sys
import time

from codex_probe import ProxyRecorder, ProxyConfig


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", help="path to a JSON config, e.g. configs/openai.json")
    parser.add_argument("--model", default="", help="model id to put in config.toml")
    parser.add_argument("--provider", default="codex_probe", help="provider name in config.toml")
    args = parser.parse_args()

    recorder = ProxyRecorder(ProxyConfig.from_json_file(args.config))
    endpoint = recorder.start()

    backend = recorder.config.backend
    print(f"\n  recording  {endpoint}")
    print(f"  forwarding {backend.base_url}  (wire_api={backend.wire_api})")
    print(f"  logging    {recorder.log_path}\n")
    print("Put this in ~/.codex/config.toml, then run `codex exec \"...\"` elsewhere:\n")
    print("  " + recorder.config_toml(args.provider, args.model).replace("\n", "\n  "))
    print("\nWaiting for calls. Ctrl+C when the Codex run is done.\n")

    # Ctrl+C raises KeyboardInterrupt here; the log on disk is already complete
    # either way, since every line is fsync'd as it is written.
    try:
        seen = 0
        while True:
            time.sleep(0.5)
            if len(recorder.calls) > seen:
                for entry in recorder.calls[seen:]:
                    print(f"  [{entry['sequence']:>3}] {entry['status_code']} "
                          f"{entry['request_path']} "
                          f"{'stream' if entry['streamed'] else 'plain '} "
                          f"{entry['latency_seconds']:.2f}s")
                seen = len(recorder.calls)
    except KeyboardInterrupt:
        pass

    calls = recorder.stop()
    print(f"\nCaptured {len(calls)} call(s) -> {recorder.log_path}")
    if calls:
        print("\nInspect with:")
        print(f"  jq -r '.response.reassembled | tostring' {recorder.log_path} | head")
        print(f"  jq -r '.upstream_url' {recorder.log_path} | sort -u")
    return 0


if __name__ == "__main__":
    sys.exit(main())
