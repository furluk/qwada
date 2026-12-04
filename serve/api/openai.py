"""OpenAI chat completion chunks, and their non-streaming collection.

`stream_options.include_usage` ends a stream with OpenAI's usage-only chunk (empty `choices`); a request without it
also gets `usage` on its finish chunk, which OpenAI does not send.
"""
from __future__ import annotations

import json
import time
import uuid

from serve.frontend import Event
from serve.service import Service


def checked_stream_options(req: dict) -> bool:
    """`stream_options.include_usage`: True when the stream ends with OpenAI's usage-only chunk. ValueError (a 400
    before streaming) for a bad value. Other stream_options keys are ignored."""
    options = req.get("stream_options")
    if options is None:
        return False
    if not isinstance(options, dict):
        raise ValueError("stream_options: expected an object")
    usage = options.get("include_usage")
    if usage is None:
        return False
    if not isinstance(usage, bool):
        raise ValueError("stream_options.include_usage: expected a boolean")
    return usage


def openai_chunks(svc: Service, req: dict, ids, thinking, tools, max_new, cancel, force=None,
                  include_usage: bool = False):
    cid, created = "chatcmpl-" + uuid.uuid4().hex[:24], int(time.time())
    model = svc.model

    def chunk(delta, finish=None):
        return {"id": cid, "object": "chat.completion.chunk", "created": created, "model": model,
                "choices": [{"index": 0, "delta": delta, "finish_reason": finish}]}

    yield chunk({"role": "assistant", "content": ""})
    calls = 0
    streamed = {}                                  # tool call id -> index, for calls sent piece by piece
    finished = set()                               # ... and the ones whose final tool_call came
    for kind, x in svc.run(ids, thinking, tools, max_new, req, cancel, force=force):
        if kind == "ping":
            yield None
        elif kind == "event":
            ev: Event = x
            if ev.kind == "reasoning" and ev.text:
                yield chunk({"reasoning_content": ev.text})
            elif ev.kind == "content" and ev.text:
                yield chunk({"content": ev.text})
            elif ev.kind == "tool_start":
                streamed[ev.call.id] = calls
                calls += 1
                yield chunk({"tool_calls": [{"index": streamed[ev.call.id], "id": ev.call.id, "type": "function",
                                             "function": {"name": ev.call.name, "arguments": ""}}]})
            elif ev.kind == "tool_args":
                yield chunk({"tool_calls": [{"index": streamed[ev.call.id], "function": {"arguments": ev.text}}]})
            elif ev.kind == "tool_call" and ev.call.id in streamed:
                finished.add(ev.call.id)
            elif ev.kind == "tool_call":
                yield chunk({"tool_calls": [{"index": calls, "id": ev.call.id, "type": "function",
                                             "function": {"name": ev.call.name,
                                                          "arguments": json.dumps(ev.call.arguments, ensure_ascii=False)}}]})
                calls += 1
        else:
            # a call whose final tool_call never came was cut off: not "tool_calls"
            whole = calls and streamed.keys() <= finished
            finish = "tool_calls" if whole and x["finish"] == "stop" else {"cancel": "stop"}.get(x["finish"], x["finish"])
            usage = {"prompt_tokens": len(ids), "completion_tokens": x["completion_tokens"],
                     "total_tokens": len(ids) + x["completion_tokens"],
                     # prompt tokens served from the conversation cache
                     "prompt_tokens_details": {"cached_tokens": min(x.get("reused") or 0, len(ids))}}
            last = chunk({}, finish)
            last["usage"] = None if include_usage else usage
            if x.get("timings"):
                last["timings"] = x["timings"]          # llama.cpp's field: the speed its clients show
            yield last
            if include_usage:                          # OpenAI's shape: the counts in a chunk of their own
                yield {"id": cid, "object": "chat.completion.chunk", "created": created, "model": model,
                       "choices": [], "usage": usage}


def _is_json(text: str) -> bool:
    try:
        json.loads(text)
        return True
    except ValueError:
        return False


def openai_collect(chunks) -> dict:
    content, reasoning, by_index, last = [], [], {}, None
    usage = None                                   # stream_options.include_usage's own chunk carries them
    for c in chunks:
        if c is None:                              # a heartbeat
            continue
        if not c.get("choices"):                   # the usage-only chunk, which has no choice to read
            usage = c.get("usage") or usage
            continue
        d = c["choices"][0]["delta"]
        content.append(d.get("content") or "")
        reasoning.append(d.get("reasoning_content") or "")
        for tc in d.get("tool_calls") or []:       # streamed calls arrive in pieces: merge them by index
            cur = by_index.setdefault(tc.get("index", len(by_index)), {"id": None, "type": "function",
                                                                        "function": {"name": "", "arguments": ""}})
            cur["id"] = tc.get("id") or cur["id"]
            fn = tc.get("function") or {}
            cur["function"]["name"] += fn.get("name") or ""
            cur["function"]["arguments"] += fn.get("arguments") or ""
        last = c
    calls = [by_index[i] for i in sorted(by_index)]
    if last["choices"][0]["finish_reason"] != "tool_calls":
        calls = [c for c in calls if _is_json(c["function"]["arguments"])]   # a call the output ended inside
    text = "".join(content)
    # null is OpenAI's marker for "no text here, the answer is the tool call", so it goes with a call that carried no
    # text of its own. Text beside a call is still sent (dropping it would lose what the model said), and a reply with
    # no text and no call - a reasoning model that spent max_tokens thinking - is a truncation, which answers "".
    msg = {"role": "assistant", "content": None if (calls and not text) else text}
    if "".join(reasoning):
        msg["reasoning_content"] = "".join(reasoning)
    if calls:
        msg["tool_calls"] = calls
    out = {"id": last["id"], "object": "chat.completion", "created": last["created"], "model": last["model"],
           "choices": [{"index": 0, "message": msg, "finish_reason": last["choices"][0]["finish_reason"]}],
           "usage": usage or last["usage"]}
    if last.get("timings"):
        out["timings"] = last["timings"]
    return out
