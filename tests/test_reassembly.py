"""Tests for folding a stream back into one response object.

Also pure functions -- these take a list of parsed events and return a dict.
"""

import json

from codex_probe.reassembly import reassemble, reassemble_chat, reassemble_responses
from codex_probe.sse import SSEEvent


def chunk(**choice) -> dict:
    """One chat.completion.chunk with a single choice."""
    return {
        "id": "chatcmpl-1",
        "object": "chat.completion.chunk",
        "model": "qwen2.5-coder",
        "choices": [{"index": 0, **choice}],
    }


# --- Chat Completions -------------------------------------------------------


def test_content_deltas_are_concatenated():
    result = reassemble_chat([
        chunk(delta={"role": "assistant", "content": ""}),
        chunk(delta={"content": "Hello"}),
        chunk(delta={"content": ", world"}),
        chunk(delta={}, finish_reason="stop"),
    ])

    message = result["choices"][0]["message"]
    assert message["role"] == "assistant"
    assert message["content"] == "Hello, world"
    assert result["choices"][0]["finish_reason"] == "stop"
    assert result["object"] == "chat.completion"
    assert result["id"] == "chatcmpl-1"


def test_tool_call_arguments_are_concatenated():
    """The one that matters for an agent.

    Codex only does anything if the model calls a tool, and a tool call's
    arguments arrive as a JSON string split across many chunks. Getting this
    wrong means every logged tool call looks like a syntax error.
    """
    result = reassemble_chat([
        chunk(delta={"tool_calls": [{
            "index": 0, "id": "call_x", "type": "function",
            "function": {"name": "shell", "arguments": ""},
        }]}),
        chunk(delta={"tool_calls": [{"index": 0, "function": {"arguments": '{"cm'}}]}),
        chunk(delta={"tool_calls": [{"index": 0, "function": {"arguments": 'd": "l'}}]}),
        chunk(delta={"tool_calls": [{"index": 0, "function": {"arguments": 's -la"}'}}]}),
        chunk(delta={}, finish_reason="tool_calls"),
    ])

    (call,) = result["choices"][0]["message"]["tool_calls"]
    assert call["id"] == "call_x"
    assert call["function"]["name"] == "shell"
    # Only valid JSON once every fragment has landed -- which is the point.
    assert json.loads(call["function"]["arguments"]) == {"cmd": "ls -la"}


def test_a_split_tool_name_is_concatenated_too():
    result = reassemble_chat([
        chunk(delta={"tool_calls": [{"index": 0, "id": "c1", "function": {"name": "app"}}]}),
        chunk(delta={"tool_calls": [{"index": 0, "function": {"name": "ly_patch"}}]}),
    ])
    (call,) = result["choices"][0]["message"]["tool_calls"]
    assert call["function"]["name"] == "apply_patch"


def test_parallel_tool_calls_stay_separate_and_ordered():
    # Two calls in one turn. Their fragments interleave, and `index` is the
    # only thing saying which is which.
    result = reassemble_chat([
        chunk(delta={"tool_calls": [{"index": 1, "id": "b", "function": {"name": "write"}}]}),
        chunk(delta={"tool_calls": [{"index": 0, "id": "a", "function": {"name": "read"}}]}),
        chunk(delta={"tool_calls": [{"index": 1, "function": {"arguments": "{}"}}]}),
        chunk(delta={"tool_calls": [{"index": 0, "function": {"arguments": "{}"}}]}),
    ])

    calls = result["choices"][0]["message"]["tool_calls"]
    # Sorted by index, not by which one we happened to see first.
    assert [c["id"] for c in calls] == ["a", "b"]
    assert [c["function"]["name"] for c in calls] == ["read", "write"]


def test_multiple_choices_are_kept_apart():
    result = reassemble_chat([
        {"id": "x", "choices": [
            {"index": 0, "delta": {"content": "first"}},
            {"index": 1, "delta": {"content": "second"}},
        ]},
    ])
    assert [c["message"]["content"] for c in result["choices"]] == ["first", "second"]


def test_usage_from_the_final_chunk_is_kept():
    result = reassemble_chat([
        chunk(delta={"content": "hi"}),
        {"id": "chatcmpl-1", "choices": [], "usage": {"total_tokens": 42}},
    ])
    assert result["usage"] == {"total_tokens": 42}


def test_missing_keys_never_raise():
    # Real servers omit whatever they feel like. Nothing here may assume a key.
    assert reassemble_chat([{}, {"choices": None}, {"choices": [{}]}])["choices"]


# --- Responses API ----------------------------------------------------------


def test_responses_prefers_the_completed_event():
    final = {"id": "resp_1", "status": "completed", "output": [{"type": "message"}]}
    result = reassemble_responses([
        {"type": "response.created", "response": {"id": "resp_1", "status": "in_progress"}},
        {"type": "response.output_text.delta", "delta": "Hel"},
        {"type": "response.output_text.delta", "delta": "lo"},
        {"type": "response.completed", "response": final},
    ])
    # The server already did the folding for us; we just take its answer.
    assert result == final


def test_responses_falls_back_when_the_stream_is_cut_short():
    result = reassemble_responses([
        {"type": "response.created", "response": {"id": "resp_1"}},
        {"type": "response.output_text.delta", "delta": "half a "},
        {"type": "response.output_text.delta", "delta": "thought"},
    ])
    assert result["_partial"] is True
    assert result["output_text"] == "half a thought"
    assert "response.output_text.delta" in result["_event_types"]


# --- the dispatcher ---------------------------------------------------------


def test_reassemble_routes_on_wire_api():
    events = [SSEEvent(data=json.dumps(chunk(delta={"content": "hi"})))]
    assert reassemble("chat", events)["choices"][0]["message"]["content"] == "hi"


def test_done_sentinel_is_skipped():
    events = [
        SSEEvent(data=json.dumps(chunk(delta={"content": "hi"}))),
        SSEEvent(data="[DONE]"),
    ]
    assert reassemble("chat", events)["choices"][0]["message"]["content"] == "hi"


def test_nothing_parseable_gives_none():
    assert reassemble("chat", [SSEEvent(data="[DONE]")]) is None
    assert reassemble("chat", []) is None
