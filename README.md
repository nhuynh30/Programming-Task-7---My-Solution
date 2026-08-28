# CodexProbe

A recording reverse-proxy that sits between the [Codex CLI](https://github.com/openai/codex)
and its LLM backend.

It does two things with one mechanism:

1. **Records** every LLM call an agent run makes — the complete request and the
   complete response, streaming included — without changing how the run behaves.
2. **Swaps the backend.** The same hook that lets us watch the traffic lets us
   redirect it, so Codex can be pointed at a locally-served Qwen coder model
   instead of OpenAI. That swap is a config change; no code in `codex_probe/`
   differs between the two runs, and Codex itself is untouched.

Codex is a Rust binary and forking it would be a lot of work for a bad result.
We don't. Codex already exposes the seam we need:

```toml
[model_providers.whatever]
base_url = "http://127.0.0.1:8135/v1"
```

Point that at us instead of at OpenAI and everything flows through this proxy.

```
codex  ──HTTP──▶  codex-probe  ──HTTP──▶  OpenAI  /  vLLM  /  Ollama
                       │
                       └──▶  codex_probe_logs/<session>.jsonl
```


## Install

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
pytest -q          # 129 passed
```

Python 3.10+. Runtime deps: `fastapi`, `uvicorn`, `httpx`, `jsonschema`.


## Usage

```python
from codex_probe import ProxyRecorder

recorder = ProxyRecorder({
    "backend": {
        "base_url": "https://api.openai.com/v1",
        "wire_api": "responses",
        "api_key_env": "OPENAI_API_KEY",
    },
    "port": 8135,                   # 0 = let the OS pick a free one
    "log_dir": "./codex_probe_logs",
})

endpoint = recorder.start()         # "http://127.0.0.1:8135/v1"
print(recorder.config_toml("probe", model="gpt-5"))   # paste into config.toml

# ... run Codex normally in another terminal:  codex exec "add type hints"

calls = recorder.stop()             # list[dict], one per call, in order
```

`ProxyRecorder` is also a context manager (`with ProxyRecorder(cfg) as rec:`),
and `recorder.calls` is readable while the run is still going.

Or from the shell:

```bash
python examples/quickstart.py configs/openai.json --model gpt-5
```

### Config

Configs are JSON (see [`configs/`](configs/)) or plain dicts.

| Key | Meaning |
|---|---|
| `backend.base_url` | The real server. Stops at `/v1` — Codex appends the rest. |
| `backend.wire_api` | `"responses"` or `"chat"`. See below. |
| `backend.api_key_env` | Env var holding the upstream key. Omit to forward whatever Codex sent. |
| `backend.extra_headers` | Anything else the backend needs. |
| `host` / `port` | Where we listen. Defaults `127.0.0.1` / `0`. |
| `log_dir` | Where session logs go. |
| `redact_auth` | Blank out `Authorization` in the log. Default `true`. |

Unknown keys are rejected rather than ignored. Since config is the *only* way
to change backends, a typo like `wire-api` silently falling back to a default
would send an entire run to the wrong server.


## The two wire APIs

Codex can speak either of two protocols, and it matters more than it looks.

| | `wire_api = "responses"` | `wire_api = "chat"` |
|---|---|---|
| Endpoint | `{base_url}/responses` | `{base_url}/chat/completions` |
| History sent as | `input` | `messages` |
| System prompt | separate `instructions` field | a message with `role: "system"` |
| Tool schema | flattened | nested under `function` |
| Streaming | typed events (`response.output_text.delta`, `response.completed`) | uniform `chat.completion.chunk` deltas |
| Final object | arrives whole in `response.completed` | you fold the deltas yourself |
| Spoken by | OpenAI | OpenAI, **vLLM, Ollama, LM Studio, llama.cpp** |

**So a local Qwen server needs `wire_api = "chat"`.** vLLM and Ollama do not
implement the Responses API at all.

Watch out: Codex's own documentation includes an Ollama example using
`wire_api = "responses"`. It 404s. This is the single most common way to lose
an afternoon on this task.

The proxy itself is agnostic — it forwards raw bytes and never parses the
format. `wire_api` exists only so the *reassembler* knows which shape of stream
it is folding up.


## Streaming

Codex streams, so the proxy must relay chunks the instant they arrive. If it
buffered the whole reply first, Codex would still work, but the user would
watch a blank screen for thirty seconds and then see everything at once — we'd
have changed the thing we were trying to observe.

[`proxy.py`](codex_probe/proxy.py) opens the upstream request with
`stream=True` and tees each chunk: **out to Codex first, into the capture
buffer second.** When the stream ends, the buffered bytes are parsed
([`sse.py`](codex_probe/sse.py)) and folded into a single response object
([`reassembly.py`](codex_probe/reassembly.py)) for the log.

Two details that are easy to get wrong and are tested explicitly:

- **Chunk boundaries have nothing to do with event boundaries.** The parser
  keeps a buffer across reads, handles `\n` / `\r\n` / bare `\r`, and decodes
  UTF-8 incrementally so a chunk that splits a multi-byte character doesn't
  corrupt it.
- **Tool-call arguments arrive character by character**, as a JSON string
  split across many chunks, keyed only by `index`. They are not valid JSON
  until the last fragment lands. This is the part that actually matters —
  an agent harness does nothing until the model calls a tool.


## Swapping to a local Qwen coder model

**1. Serve it.**

```bash
# Ollama — works on a laptop, quantized, slower
ollama pull qwen2.5-coder            # -> http://127.0.0.1:11434/v1

# vLLM — needs ~24GB VRAM at bf16, or ~10GB for a 4-bit AWQ build
vllm serve Qwen/Qwen2.5-Coder-7B-Instruct \
    --enable-auto-tool-choice --tool-call-parser hermes
```

The two vLLM flags are **not optional**. Without them the model's tool calls
come back as plain text in the message body, Codex sees no tool call, and the
agent loop does nothing while appearing to work.

**2. Point the recorder at it** — the only change:

```bash
python examples/quickstart.py configs/qwen-ollama.json --model qwen2.5-coder
```

```diff
- "base_url": "https://api.openai.com/v1",  "wire_api": "responses"
+ "base_url": "http://127.0.0.1:11434/v1",  "wire_api": "chat"
```

**3. Update `config.toml`** to `wire_api = "chat"` (see
[`examples/config.toml.example`](examples/config.toml.example)), and run a real
task: `codex exec "write a function that reverses a linked list"`.

**4. Prove where the calls went:**

```bash
jq -r '.upstream_url' codex_probe_logs/<session>.jsonl | sort -u
# http://127.0.0.1:11434/v1/chat/completions
```

Each session also writes `<session>.meta.json` containing the config it ran
with. Diff two of those and the only difference is the `backend` block — which
is the backend-swap requirement, as evidence rather than a claim.


## The log

One JSONL file per session in `log_dir` — one complete JSON object per line.
JSONL rather than a JSON array on purpose: an array is only parseable once its
closing bracket is written, so a Ctrl+C'd run would leave an unreadable file.
Every line is flushed and `fsync`'d as it happens, so a crashed run still
leaves a complete log. `recorder.stop()` is a convenience, not the source of
truth.

```jsonc
{
  "call_id": "3f2a…", "session_id": "20260828T…", "sequence": 0,
  "timestamp": 1772…, "iso_time": "2026-08-28T…", "latency_seconds": 1.84,
  "wire_api": "chat", "streamed": true,
  "method": "POST", "request_path": "v1/chat/completions",
  "upstream_url": "http://127.0.0.1:11434/v1/chat/completions",
  "status_code": 200, "error": null,

  "request":  { "headers": {"authorization": "<redacted>", …},
                "body_text": "{\"model\":…}", "body_base64": null, "body_bytes": 8123 },

  "response": { "headers": {…},
                "body_text": "data: {…}\n\ndata: [DONE]\n\n",   // the raw stream
                "body_base64": null, "body_bytes": 40311,
                "reassembled": { … } }                          // folded up
}
```

- **Both bodies are stored whole** — the entire system prompt, the full running
  message history, the complete tool schema, the raw SSE stream. Nothing is
  truncated or summarised.
- **`body_text` / `body_base64`**: text when the body decoded as UTF-8, base64
  when it didn't. A body is never dropped for not being text.
- **`reassembled`** is the streamed fragments folded into the single object a
  non-streaming request would have returned. It sits *alongside* the raw bytes,
  never instead of them.
- **Redaction** covers recorded headers. Bodies are never rewritten — that
  would break the byte-for-byte passthrough this is built on.

The schema is a real JSON Schema ([`schema.py`](codex_probe/schema.py)),
checked before each line is written, and it validates types and ranges rather
than just key presence. `validate_entry` is exported for use in your own checks.


## Tests

```bash
pytest -q      # 129 passed
```

| File | What it pins down |
|---|---|
| [`test_config.py`](tests/test_config.py) | Validation, URL building, key resolution; that the two shipped configs differ only in `backend`. |
| [`test_proxy.py`](tests/test_proxy.py) | Byte-for-byte forwarding against a mock backend — body, method, query, status, headers. Hop-by-hop headers dropped, `Content-Length` recomputed, unreachable backend gives a useful 502. |
| [`test_sse.py`](tests/test_sse.py) | The parser, fed at every chunk size from 1 byte up; CRLF and bare-CR streams; a split mid-UTF-8-character; a split between `\r` and `\n`; truncated final events. |
| [`test_reassembly.py`](tests/test_reassembly.py) | Delta folding, tool-call arguments rebuilt from fragments, parallel tool calls kept apart and ordered, both Responses-API paths. |
| [`test_streaming.py`](tests/test_streaming.py) | End-to-end streaming, and — over real sockets — that chunks reach the client *before the stream ends*. |
| [`test_session_log.py`](tests/test_session_log.py) | Schema accepts real entries and rejects malformed ones; redaction; non-UTF-8 bodies; disk matches memory. |
| [`test_recorder.py`](tests/test_recorder.py) | `start()`/`stop()`, ordering, a log that survives never calling `stop()`, config-only backend swap. |

Most tests use `httpx.ASGITransport`, which hands requests straight to an app
object — no ports, no network, no API key. The liveness test can't: that
transport buffers the response body, which is precisely what it's checking for.
So that one runs both apps under uvicorn on real sockets.

The liveness test was verified by sabotage — rewriting the tee to buffer makes
it fail with a timeout. A test that has never failed isn't a test yet.


## Layout

```
codex_probe/
  config.py       backend selection, as validated data
  proxy.py        the reverse proxy and the streaming tee
  sse.py          incremental Server-Sent Events parser
  reassembly.py   folding a stream into one response object
  capture.py      what one recorded call looks like in memory
  session_log.py  JSONL writer, redaction
  schema.py       JSON Schema for a log line
  recorder.py     ProxyRecorder — the public API
configs/          openai.json, qwen-ollama.json, qwen-vllm.json
examples/         quickstart.py, config.toml.example
tests/
```


## Known limits

- **Non-streaming replies are buffered in memory** before the log entry is
  built. Fine for chat traffic; not a general-purpose proxy for large files.
- **`seed` is recorded, not enforced.** We pass the request through unchanged;
  whether a backend honours a seed is up to the backend. Byte-identical replays
  are not promised, and claiming otherwise would be false.
- **Redaction is header-only**, by design (see above).
- **The `/v1` prefix is ours**, stripped before forwarding. A backend whose
  base URL has a deeper path (`https://openrouter.ai/api/v1`) works, because we
  join onto the configured base rather than discarding it — but a backend that
  wants *no* prefix at all needs `base_url` without one.
- **One `wire_api` per session.** Codex uses one per provider, so this has not
  been a limitation in practice.
