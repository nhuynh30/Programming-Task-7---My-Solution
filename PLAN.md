# CodexProbe — Staged Build Plan

A 13-stage path from empty repo to a working LLM call recorder + backend swap.
Each stage is small enough to write by hand and explain line by line.

---

## Part 0 — The mental model (read this before any code)

### What Codex actually does over the wire

Codex CLI is a Rust binary. Every "turn" of the agent loop is **one HTTP POST** to an
OpenAI-compatible endpoint. The body carries:

- the system/developer instructions (Codex's big built-in prompt),
- the entire running conversation so far (user msg, assistant msgs, tool calls, tool results),
- the tool schemas (`shell`, `apply_patch`, etc.),
- `stream: true`.

The response is an **SSE stream** of deltas. Codex folds those deltas into an assistant
message and/or tool calls, executes any tools locally, appends the results to the history,
and POSTs again. Loop until the model stops asking for tools.

**The whole request/response is invisible to you.** Codex has `log_dir` and OTEL tracing, but
neither dumps verbatim bodies. That is the gap.

### Where we insert ourselves

Codex lets you declare a backend in `~/.codex/config.toml`:

```toml
[model_providers.foo]
name     = "Foo"
base_url = "http://host/v1"
wire_api = "responses"   # or "chat"
env_key  = "SOME_ENV_VAR"
```

Codex appends a fixed path to `base_url`:

| `wire_api`  | Codex POSTs to            |
| ----------- | ------------------------- |
| `responses` | `{base_url}/responses`         |
| `chat`      | `{base_url}/chat/completions`  |

`env_key` names an environment variable; Codex sends its value as `Authorization: Bearer <value>`.
If the variable is unset, Codex refuses to start — so even for a local server with no auth you
must export a dummy value.

So: **point `base_url` at our own process, and every LLM call flows through our code.**
No Rust patching, no forking Codex.

### Architecture

```
                         ┌──────────────────────────────────────┐
                         │            CodexProbe                │
  ┌────────────┐         │                                      │        ┌──────────────┐
  │ Codex CLI  │──①─────▶│  catch-all route  /{path:path}       │──②────▶│ Real backend │
  │            │         │        │                             │        │  OpenAI  or  │
  │ base_url = │◀───④────│        ├─ forward raw bytes upstream │◀──③────│  vLLM/Qwen   │
  │ 127.0.0.1  │         │        ├─ relay SSE chunk-by-chunk   │        └──────────────┘
  │  :8135/v1  │         │        └─ tee a copy into a buffer   │
  └────────────┘         │                    │                 │
                         └────────────────────┼─────────────────┘
                                              ▼
                                   logs/session-<ts>.jsonl
                                   one JSON object per LLM call
```

① Codex → proxy: raw request bytes.
② proxy → backend: **the same bytes**, headers minus hop-by-hop ones.
③ backend → proxy: SSE stream.
④ proxy → Codex: each chunk forwarded **the instant it arrives** (yield first, buffer second).

The tee is the whole trick: we get a full transcript without adding latency or changing
a single byte Codex sees.

### Responses API vs Chat Completions — know this cold

This is the #1 thing you'll be quizzed on.

|                     | **Chat Completions** (`/v1/chat/completions`)                  | **Responses** (`/v1/responses`)                                            |
| ------------------- | -------------------------------------------------------------- | -------------------------------------------------------------------------- |
| History field       | `messages: [{role, content}]`                                   | `input: [...]` — typed items, not just roles                                |
| System prompt       | a `{role:"system"}` message inside `messages`                   | top-level `instructions` field, separate from `input`                       |
| Tool schema shape   | `{type:"function", function:{name, description, parameters}}`   | flattened: `{type:"function", name, description, parameters}`               |
| Tool call in output | `choices[0].message.tool_calls[]`                               | an `output` item of `type:"function_call"`                                  |
| Tool result         | a `{role:"tool", tool_call_id}` message                         | an input item of `type:"function_call_output"`                              |
| Statefulness        | stateless — you resend everything every turn                    | can be stateful via `store:true` + `previous_response_id`                   |
| Reasoning           | not represented                                                 | first-class `reasoning` items (incl. encrypted reasoning for o-series/gpt-5)|
| Stream shape        | uniform chunks: `data: {choices:[{delta:{...}}]}`, then `[DONE]`| **typed events**: `response.created`, `response.output_text.delta`, `response.function_call_arguments.delta`, `response.output_item.done`, `response.completed` |
| Reassembly          | you must fold every delta yourself                              | `response.completed` carries the entire final object — folding is a fallback |

**Why it matters here:** local OSS servers (vLLM, Ollama, llama.cpp, LM Studio) implement
**Chat Completions only**. So swapping to Qwen is not just a URL change — it's
`wire_api = "chat"`, and your reassembler needs both code paths.

> Note the trap in the task text: the Codex docs' Ollama example shows `wire_api = "responses"`.
> Ollama does not serve `/v1/responses`. In practice you want `wire_api = "chat"`. Being able
> to say *why* is a free point in the quiz.

---

## Part 1 — The stages

Rule for every stage: **it ends with something you can run and see.** Never write two stages
of code before testing one.

---

### Stage 0 — Recon (no code, ~1 hour)

**Goal:** prove to yourself the extension point exists, from the source.

```bash
git clone https://github.com/openai/codex
cd codex
# where does base_url turn into a real URL?
rg -n "chat/completions|/responses" codex-rs/
# how is a provider config parsed?
rg -n "wire_api|env_key|base_url" codex-rs/core/src/
```

Read `docs/config.md` and `docs/getting-started.md`.

**Write down in `NOTES.md`:** the struct that holds provider config, the function that builds
the request URL, and the line that attaches the `Authorization` header.

**Quiz:** *"Why is a proxy the right insertion point rather than patching Codex?"*
→ Because `base_url` is a supported, documented, stable config surface; patching Rust means
maintaining a fork against upstream, and the capture would be tied to one Codex version.
The proxy is model-agnostic and version-agnostic.

---

### Stage 1 — Package skeleton + config object

**Goal:** `pip install -e .` works; `ProxyRecorder(config)` constructs.

```
codex_probe/
  __init__.py        # exports ProxyRecorder
  config.py
pyproject.toml
```

`config.py` — a dataclass, not a bare dict, so mistakes fail loudly:

```python
@dataclass(frozen=True)
class BackendConfig:
    base_url: str        # e.g. "https://api.openai.com/v1"
    wire_api: str        # "responses" | "chat"
    api_key_env: str | None = None   # env var to read the forwarded key from
    extra_headers: dict[str, str] = field(default_factory=dict)

@dataclass(frozen=True)
class ProxyConfig:
    backend: BackendConfig
    host: str = "127.0.0.1"
    port: int = 0            # 0 = let the OS pick a free port
    log_dir: str = "./codex_probe_logs"
    seed: int | None = None
    redact_auth: bool = True

    @classmethod
    def from_dict(cls, d: dict) -> "ProxyConfig": ...
```

**Concepts to be able to explain:**
- `frozen=True` → config can't drift mid-session, so every logged call is attributable to one config.
- `port=0` → OS assigns; you read the real port back from the socket. Avoids "port already in use".
- **Backend selection lives here, in data.** This is the requirement "config-only, not code".

**Checkpoint:** `python -c "from codex_probe import ProxyRecorder; print(ProxyRecorder)"`

---

### Stage 2 — Non-streaming passthrough

**Goal:** a reverse proxy that forwards one JSON POST and returns the answer, unchanged.

Stack: **FastAPI + uvicorn** (ASGI, native streaming) + **httpx** (async, streaming client).

```python
app = FastAPI()

HOP_BY_HOP = {"connection", "keep-alive", "transfer-encoding", "te",
              "trailer", "upgrade", "proxy-authorization", "proxy-authenticate",
              "host", "content-length"}

@app.api_route("/{path:path}", methods=["GET", "POST"])
async def proxy(path: str, request: Request):
    raw = await request.body()                 # bytes, untouched
    headers = {k: v for k, v in request.headers.items()
               if k.lower() not in HOP_BY_HOP}
    url = f"{cfg.backend.base_url.rstrip('/')}/{path}"
    r = await client.post(url, content=raw, headers=headers)
    return Response(r.content, status_code=r.status_code,
                    headers=strip(r.headers))
```

**The three things people get wrong here — know each:**

1. **Never `json.loads()` then `json.dumps()` the body to forward it.** That changes key order,
   whitespace, and float formatting. "Faithful passthrough" means *the same bytes*.
   Parse a **copy** for logging only.
2. **Strip hop-by-hop headers.** `Content-Length` and `Transfer-Encoding` describe *this*
   connection; forwarding stale ones causes truncation or protocol errors. `Host` must be
   rewritten to the upstream host (httpx does this if you don't pass it).
3. **Catch-all route.** `/{path:path}` means the same proxy serves `/responses`,
   `/chat/completions`, and `/models` — you don't hard-code the wire format into routing.

**Checkpoint:** point it at `https://api.openai.com/v1`, `curl` a non-streaming request through
it, get a real completion back.

---

### Stage 3 — SSE parser as a pure function (test-first)

**Goal:** turn a sequence of arbitrary byte chunks into a list of SSE events. **No network.**

This is the highest-value stage. Write the tests first.

SSE wire format:
```
event: response.output_text.delta\n
data: {"delta":"Hel"}\n
\n
data: {"delta":"lo"}\n
\n
: this is a comment/heartbeat\n
\n
data: [DONE]\n
\n
```

Rules: events are separated by a **blank line**; a field is `name: value`; `data:` may appear
multiple times in one event and the values are joined with `\n`; a line starting with `:` is a
comment; `\r\n` is legal.

```python
class SSEParser:
    def __init__(self):
        self._buf = b""

    def feed(self, chunk: bytes) -> list[SSEEvent]:
        """Return every COMPLETE event in the buffer; keep the remainder."""
        self._buf += chunk
        events = []
        while b"\n\n" in self._buf:          # also handle \r\n\r\n
            block, self._buf = self._buf.split(b"\n\n", 1)
            ev = self._parse_block(block)
            if ev is not None:
                events.append(ev)
            return events   # <- careful: this belongs OUTSIDE the loop
```

**The bug this stage exists to teach:** TCP/HTTP chunk boundaries have *nothing* to do with SSE
event boundaries. One chunk can carry three events; one event can be split across four chunks,
even mid-word inside `data:`. A parser that does `chunk.decode().split("\n\n")` per chunk is
silently wrong — it will drop or corrupt the tail. Hence the persistent `self._buf`.

```
wire chunks:  [ ....data: {"del ][ ta":"Hel"}\n\ndata: ][ [DONE]\n\n ]
SSE events:   [      event 1        ][   event 2   ]     ← boundaries don't line up
```

**Tests to write now:**
- one event arriving in one chunk
- one event split across 2, 3, and N chunks (parametrize over every split index — a loop over
  `range(len(payload))` that re-feeds the stream byte-by-byte)
- multiple events in one chunk
- multi-line `data:` joined with `\n`
- comment/heartbeat lines ignored
- `[DONE]` recognized as terminal
- trailing partial data left in buffer, not emitted

**Quiz:** *"Why can't you just decode each chunk and split on blank lines?"* — answer above.

---

### Stage 4 — Streaming tee

**Goal:** relay the SSE stream to Codex live, while capturing every byte.

```python
async def stream_and_capture(upstream, sink):
    async with upstream as r:
        async for chunk in r.aiter_bytes():
            yield chunk            # ① forward FIRST — Codex is waiting
            sink.append(chunk)     # ② capture SECOND — never blocks the client
```

served as `StreamingResponse(stream_and_capture(...), media_type="text/event-stream")`.

**Things to understand and be able to defend:**

- **Ordering.** `yield` before `append`. Capture must never sit in front of delivery. This is
  literally the sentence that answers "how does the proxy stream without changing Codex's
  behavior?"
- **`aiter_bytes()` vs `aiter_raw()`.** `aiter_raw()` gives you the *encoded* body — if the
  upstream gzips the stream, raw bytes are compressed and your parser sees garbage.
  `aiter_bytes()` decodes. Safest: send `Accept-Encoding: identity` upstream so there is nothing
  to decode, and forward raw. Pick one, and know why.
- **No buffering anywhere.** Don't use `Response`, don't collect into a list and return at the
  end, and make sure nothing upstream in your stack (a middleware, a `GZipMiddleware`) buffers.
  If you accidentally buffer, Codex still *works* — it just goes silent until the turn ends.
  That's a behavior change, so it fails the requirement.
- **Client disconnect.** If Codex is Ctrl-C'd mid-turn, the generator is closed. Log the call as
  `truncated: true` rather than losing it. Wrap the loop and record in a `finally`.
- **Timeouts.** `httpx.Timeout(connect=10, read=None)` — an agent turn can think for minutes;
  a default read timeout will kill long streams.

**Checkpoint:** run a real streamed request through it and watch tokens appear in `curl -N`
at the same rate as hitting the backend directly.

---

### Stage 5 — Reassembly (both wire formats)

**Goal:** from the captured events, rebuild the response as if it had never been streamed.

Two strategies, because the two APIs are shaped differently:

**Chat Completions — fold the deltas.**
```python
text = ""
tool_calls = {}            # keyed by the `index` field, NOT by position
for ev in events:
    if ev.data == "[DONE]": break
    d = json.loads(ev.data)["choices"][0]
    text += d["delta"].get("content") or ""
    for tc in d["delta"].get("tool_calls", []):
        slot = tool_calls.setdefault(tc["index"], {"name": "", "arguments": ""})
        if fn := tc.get("function"):
            slot["name"]      += fn.get("name") or ""
            slot["arguments"] += fn.get("arguments") or ""
    finish = d.get("finish_reason") or finish
```
The subtle part: **tool call arguments arrive as a stream of JSON string fragments**, e.g.
`{"comm`, `and":"ls`, ` -la"}`. You concatenate the fragments and parse *once at the end*.
Parsing per-chunk always fails.

**Responses — prefer the terminal event.**
```python
for ev in events:
    if ev.event == "response.completed":
        return json.loads(ev.data)["response"]   # the whole object, already assembled
```
Fall back to folding `response.output_text.delta` + `response.function_call_arguments.delta`
if `response.completed` never arrives (error mid-stream).

Emit a **normalized view** alongside the raw capture so logs are comparable across backends:
```python
{"text": ..., "tool_calls": [{"name":..., "arguments":...}], "usage": ..., "finish_reason": ...}
```

**Quiz:** *"Why is reassembly easier on the Responses API?"* → because it emits a terminal
`response.completed` event containing the complete response object; Chat Completions only ever
emits deltas, so the client is obligated to fold them.

---

### Stage 6 — Recorder: session log + schema

**Goal:** one JSONL file per Codex invocation, one line per LLM call.

Record shape:
```json
{
  "seq": 3,
  "session_id": "20260827-141233-a1b2",
  "started_at": "2026-08-27T14:12:33.482Z",
  "latency_ms": 4211,
  "ttfb_ms": 380,
  "backend": {"base_url": "http://127.0.0.1:8000/v1", "wire_api": "chat",
              "resolved_url": "http://127.0.0.1:8000/v1/chat/completions"},
  "request": {"method": "POST", "path": "chat/completions",
              "headers": {"authorization": "<redacted len=51>"},
              "body": { ...full verbatim payload... }},
  "response": {"status": 200, "headers": {...}, "streamed": true,
               "sse_events": [ ...every event... ],
               "reassembled": { ...full response object... },
               "normalized": {"text": "...", "tool_calls": [...]}},
  "truncated": false,
  "error": null
}
```

**Design points:**
- `seq` + `session_id` gives turn-by-turn replay — the "session-organized" requirement.
- `resolved_url` is the evidence that calls hit Qwen and not OpenAI. This is what you show your
  professor for acceptance criterion #2.
- **Redaction:** never write the API key. Write its length and a hash prefix so you can still
  prove *an* auth header was present and which one.
- **Unabridged:** no truncation, no `...`, no summarization. If a body is 400 KB, the line is
  400 KB. JSONL handles that fine.
- Ship a `schema.json` (JSON Schema) and validate in tests.

Session boundaries: simplest correct rule is **one file per `ProxyRecorder.start()`**. Codex
doesn't send a session id, so inferring "runs" from traffic is guesswork — don't.

---

### Stage 7 — The public API

**Goal:** the exact surface the task specifies.

```python
recorder = ProxyRecorder(config)
endpoint = recorder.start()    # "http://127.0.0.1:8135/v1"
...                            # run codex
calls = recorder.stop()        # list[dict]
```

`start()` must be **non-blocking** — it runs uvicorn on a background thread with its own event
loop, then waits until the server is actually accepting connections before returning:

```python
def start(self) -> str:
    config = uvicorn.Config(self._app, host=..., port=..., log_level="warning")
    self._server = uvicorn.Server(config)
    self._thread = threading.Thread(target=self._server.run, daemon=True)
    self._thread.start()
    while not self._server.started:          # spin until bound
        time.sleep(0.01)
    port = self._server.servers[0].sockets[0].getsockname()[1]   # real port when port=0
    return f"http://{host}:{port}/v1"
```

Note the endpoint ends in `/v1` because Codex appends `/responses` or `/chat/completions`. So
your catch-all sees `path = "v1/responses"` — strip the `v1/` prefix when building the upstream
URL, or mount the app under `/v1`. Decide which and be consistent.

`stop()` sets `self._server.should_exit = True`, joins the thread, flushes and closes the JSONL
file, and returns the in-memory list. Also implement `__enter__`/`__exit__` so a crash still
flushes.

**Quiz:** *"Why a thread and not asyncio in the main loop?"* → so `start()` returns control to a
plain synchronous script; the caller then shells out to `codex` and blocks on it. The proxy must
keep serving during that block.

---

### Stage 8 — Mock backend + test suite

**Goal:** prove correctness without touching a real LLM or spending money.

Build `tests/mock_backend.py`: a second FastAPI app that
- echoes the received request body back in its response (so you can assert round-trip equality),
- can emit a **canned SSE stream** from a fixture file,
- can emit that stream in **adversarial chunk sizes** (1 byte at a time, or random splits),
- can return errors and mid-stream disconnects.

Tests required by the task:

1. **Passthrough correctness** — `assert echoed_body_bytes == sent_body_bytes` (bytes, not
   parsed dicts). Also assert headers forwarded and hop-by-hop ones dropped.
2. **Streaming reassembly** — feed a fixture stream, assert `reassembled` equals the known-good
   final object, for both `chat` and `responses` fixtures. Parametrize over chunk-split index.
3. **Log schema validation** — `jsonschema.validate(record, SCHEMA)` for every record produced.

Add for your own confidence: latency sanity (proxied TTFB ≈ direct TTFB, proving no buffering),
and redaction (assert the raw key string appears nowhere in the log file).

Capture real fixtures once from OpenAI and once from vLLM, commit them, and your tests never
need a network again.

---

### Stage 9 — Run A: real Codex → OpenAI, through the probe

**Goal:** first acceptance criterion.

```toml
# ~/.codex/config.toml
model          = "gpt-5"
model_provider = "probe_openai"

[model_providers.probe_openai]
name     = "OpenAI via CodexProbe"
base_url = "http://127.0.0.1:8135/v1"
wire_api = "responses"
env_key  = "OPENAI_API_KEY"
```

```bash
export OPENAI_API_KEY=sk-...
python -c "from codex_probe import ProxyRecorder; ..."   # or examples/quickstart.py
codex exec "add a docstring to every function in utils.py"
```

Then read the log: how many calls, what the tool-call sequence was, how the history grows each
turn. **Spend real time reading this file** — it's the payoff, and it's what a professor will
ask you to walk through.

Look for: the giant `instructions` block, the `tools` array, and how turn N+1's `input` is
turn N's `input` plus the assistant's output plus the tool result.

---

### Stage 10 — Run B: swap to a local Qwen, config only

**Goal:** second acceptance criterion, with **zero code changed**.

Serve the model:
```bash
pip install vllm
vllm serve Qwen/Qwen2.5-Coder-7B-Instruct \
  --served-model-name qwen-coder \
  --enable-auto-tool-choice \
  --tool-call-parser hermes \
  --max-model-len 32768
```

`--enable-auto-tool-choice --tool-call-parser hermes` is **not optional**. Without it vLLM
returns the model's tool call as plain text in `content`, Codex sees no `tool_calls`, and the
agent does nothing. Knowing this flag is a strong quiz answer.

**Hardware:** 7B at bf16 ≈ 15 GB of weights, so ~24 GB VRAM in practice (RTX 3090/4090, A10G,
L4 at reduced context). A 4-bit AWQ/GPTQ build fits in ~8-10 GB. No GPU? use
`ollama pull qwen2.5-coder:7b` (`http://localhost:11434/v1`) — slower, and its tool-calling is
weaker, which is itself a finding worth writing up.

Change **only** the recorder config (`backend.base_url` → `http://127.0.0.1:8000/v1`,
`wire_api` → `"chat"`) and add a Codex profile:

```toml
[model_providers.probe_qwen]
name     = "Qwen via CodexProbe"
base_url = "http://127.0.0.1:8135/v1"   # same probe endpoint!
wire_api = "chat"
env_key  = "LOCAL_API_KEY"

[profiles.qwen]
model          = "qwen-coder"
model_provider = "probe_qwen"
```

```bash
export LOCAL_API_KEY=dummy
codex --profile qwen exec "write a function that reverses a string in utils.py"
```

**Prove it in the logs:** `resolved_url` says `127.0.0.1:8000`, not `api.openai.com`. That single
field is your evidence.

---

### Stage 11 — Compare the two runs, and report honestly

**Goal:** the write-up. This is graded, and "it broke" is an accepted result.

Write a small script that diffs run A vs run B: number of turns, tool calls per turn,
malformed-argument rate, whether the task completed.

Expect to find some of these:
- Qwen emits a tool call as prose instead of a structured `tool_calls` entry.
- `apply_patch` payloads come back malformed (Codex's patch format is fiddly; a 7B model
  frequently gets the context lines wrong).
- The model loops, re-issuing the same `shell` call because it doesn't attend to tool output.
- Context overflow — Codex's instructions plus a few turns of history can exceed a short
  `--max-model-len`.
- Fields Codex sends that the local server rejects (unknown params in the chat body).

Document what you saw, with a log line number as evidence for each. That is a better deliverable
than a lucky green run.

---

### Stage 12 — Deliverables polish

- `examples/quickstart.py` — starts the recorder, prints the config.toml fragment, shells out to
  `codex exec`, calls `stop()`, prints a per-call summary table.
- `README.md` — install, the usage snippet, how to serve Qwen (command + hardware), the exact
  config.toml changes, and "what a captured call looks like" with a trimmed real example.
- `pyproject.toml` — proper deps (`fastapi`, `uvicorn`, `httpx`, `jsonschema`; `pytest`,
  `pytest-asyncio` as dev extras).
- Reproducibility: record the `seed` in every log record; note that a proxy can only *forward* a
  seed, not enforce determinism the backend doesn't offer.

---

## Part 2 — Quiz bank

Be able to answer each in 2–3 sentences without notes.

1. How does the proxy stream without changing Codex's behavior?
2. What is the difference between `wire_api = "responses"` and `wire_api = "chat"` — request
   shape, response shape, and stream shape?
3. Why must you forward raw bytes instead of re-serializing the parsed JSON?
4. Which HTTP headers must be stripped when proxying, and why?
5. Why does the SSE parser need a persistent buffer across chunks?
6. How do you reassemble a streamed tool call, and why can't you parse arguments incrementally?
7. Why is reassembly easier on the Responses API than on Chat Completions?
8. What makes the backend swap "config-only"? Point at the exact line that changes.
9. How do you prove from the logs that a call hit local Qwen and not OpenAI?
10. Why does `start()` need a background thread?
11. What does `--enable-auto-tool-choice --tool-call-parser hermes` do, and what breaks without it?
12. Why is `env_key` still required for a local server with no authentication?
13. What are the limits of this approach — what can a proxy *not* observe about Codex?
    (Local tool execution, sandbox decisions, retry logic, anything Codex does between calls.)

---

## Suggested pacing

| Sitting | Stages | Output |
| --- | --- | --- |
| 1 | 0–1 | notes + installable package |
| 2 | 2 | forwards a real non-streaming call |
| 3 | 3 | SSE parser + its tests, all green |
| 4 | 4–5 | live streaming + reassembly both formats |
| 5 | 6–7 | logs on disk, public API works |
| 6 | 8 | full test suite |
| 7 | 9 | real Codex run against OpenAI, logs read end to end |
| 8 | 10–11 | Qwen served, swapped, compared, written up |
| 9 | 12 | README, example, polish |
