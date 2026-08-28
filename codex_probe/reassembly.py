"""Folding a stream of SSE events back into one response object.

Why bother? Because a streamed reply arrives as a few hundred tiny fragments,
and "the model said X and called tool Y" is not readable from them. The raw
bytes go in the log regardless; this produces the human-readable version
alongside.

The two wire formats need completely different code here, which is the real
reason `wire_api` exists in the config:

  chat      -- every event is a fragment. We have to add them up ourselves.
  responses -- the server sends the finished object at the end. We just take it.
"""

from __future__ import annotations

from typing import Any

from .sse import SSEEvent


def reassemble(wire_api: str, events: list[SSEEvent]) -> dict[str, Any] | None:
    payloads = [p for e in events if (p := e.json()) is not None and isinstance(p, dict)]
    if not payloads:
        return None
    if wire_api == "responses":
        return reassemble_responses(payloads)
    return reassemble_chat(payloads)


# --- Chat Completions -------------------------------------------------------


def reassemble_chat(chunks: list[dict[str, Any]]) -> dict[str, Any]:
    """Fold `chat.completion.chunk` events into a `chat.completion` object.

    The shape of a chunk:

        {"id": ..., "choices": [{"index": 0,
                                 "delta": {"content": "Hel"},
                                 "finish_reason": null}]}

    Each one carries a *delta* -- the next few characters, not the text so far.
    So content is built by concatenation, and every field is optional in every
    chunk. Nothing here may assume a key is present.
    """
    envelope: dict[str, Any] = {"object": "chat.completion"}
    # choice index -> the choice we're building. A response can have several
    # (n>1), and their chunks are interleaved, so we can't just use a variable.
    choices: dict[int, dict[str, Any]] = {}
    # choice index -> tool call index -> the tool call we're building.
    tool_calls: dict[int, dict[int, dict[str, Any]]] = {}

    for chunk in chunks:
        # These repeat identically on every chunk; first one wins. `usage`
        # is the exception -- it only appears on the final chunk, if at all.
        for key in ("id", "model", "created", "system_fingerprint"):
            if key not in envelope and chunk.get(key) is not None:
                envelope[key] = chunk[key]
        if chunk.get("usage"):
            envelope["usage"] = chunk["usage"]

        for choice in chunk.get("choices") or []:
            index = choice.get("index", 0)
            slot = choices.setdefault(
                index,
                {
                    "index": index,
                    "message": {"role": "assistant", "content": ""},
                    "finish_reason": None,
                },
            )

            if choice.get("finish_reason"):
                slot["finish_reason"] = choice["finish_reason"]

            delta = choice.get("delta") or {}
            if delta.get("role"):
                slot["message"]["role"] = delta["role"]
            if delta.get("content"):
                slot["message"]["content"] += delta["content"]
            # Some servers stream reasoning separately from the answer.
            if delta.get("reasoning_content"):
                slot["message"]["reasoning_content"] = (
                    slot["message"].get("reasoning_content", "")
                    + delta["reasoning_content"]
                )

            for fragment in delta.get("tool_calls") or []:
                _merge_tool_call(tool_calls.setdefault(index, {}), fragment)

    for index, calls in tool_calls.items():
        if index in choices:
            # `index` on a tool-call fragment is its position in the list, and
            # dict order is insertion order, not that. Sort so call 0 is first.
            choices[index]["message"]["tool_calls"] = [calls[i] for i in sorted(calls)]

    envelope["choices"] = [choices[i] for i in sorted(choices)]
    return envelope


def _merge_tool_call(calls: dict[int, dict[str, Any]], fragment: dict[str, Any]) -> None:
    """Apply one tool-call fragment to the call it belongs to.

    This is the part that catches people out. A tool call is not delivered
    whole -- its JSON arguments are streamed character by character, like text:

        {"index":0,"id":"call_x","function":{"name":"shell","arguments":""}}
        {"index":0,"function":{"arguments":"{\\"cm"}}
        {"index":0,"function":{"arguments":"d\\":\\"ls\\"}"}}

    Only `index` is on every fragment, so it's the only thing that can tell us
    which call a fragment belongs to. Note that `arguments` is a *string* the
    whole way through -- it is JSON-inside-JSON, and it is only valid JSON once
    the last fragment has landed. Never try to parse it early.
    """
    index = fragment.get("index", 0)
    call = calls.setdefault(
        index,
        {"index": index, "id": None, "type": "function",
         "function": {"name": "", "arguments": ""}},
    )

    if fragment.get("id"):
        call["id"] = fragment["id"]
    if fragment.get("type"):
        call["type"] = fragment["type"]

    function = fragment.get("function") or {}
    # The name is usually sent whole in the first fragment, but it is allowed to
    # be split too, so concatenate it rather than assigning.
    if function.get("name"):
        call["function"]["name"] += function["name"]
    if function.get("arguments"):
        call["function"]["arguments"] += function["arguments"]


# --- Responses API ----------------------------------------------------------


def reassemble_responses(events: list[dict[str, Any]]) -> dict[str, Any]:
    """Reassemble a Responses API stream.

    Much less work than the chat path, because the Responses API sends typed
    events and the last one, `response.completed`, carries the entire finished
    response object. So the happy path is "find it and return it".

    We search backwards because `response.completed` is the terminal event; if
    a stream somehow contained two, the later one is the real answer.
    """
    for event in reversed(events):
        if event.get("type") in ("response.completed", "response.incomplete"):
            if isinstance(event.get("response"), dict):
                return event["response"]

    # No terminal event: the stream was cut short, or the server errored
    # partway. Fold the text deltas we did get so the log still shows what the
    # model had produced, and say plainly that it's partial.
    text = "".join(
        e.get("delta", "")
        for e in events
        if e.get("type") == "response.output_text.delta" and isinstance(e.get("delta"), str)
    )
    failed = [e for e in events if e.get("type") in ("response.failed", "error")]

    return {
        "object": "response",
        "status": "incomplete",
        "_partial": True,
        "_reason": "stream ended without a response.completed event",
        "output_text": text,
        "_errors": failed,
        "_event_types": [e.get("type") for e in events],
    }
