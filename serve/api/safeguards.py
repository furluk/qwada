"""Bind PermiVox to QwAda's inference loop and Anthropic event stream."""
from contextlib import closing
from functools import partial

from serve.api.grammar import REQUEST_KEY


def require_permivox():
    """Load the optional reviewer only when local review is enabled."""
    try:
        import permivox
    except ImportError as exc:
        raise RuntimeError("--local-tool-review requires PermiVox installed in the server Python environment") from exc
    if (getattr(permivox, "KIND", None) != "dangerous_tool_use"
            or not all(callable(getattr(permivox, name, None)) for name in ("review", "review_context"))):
        raise RuntimeError("--local-tool-review requires a compatible PermiVox installation")
    return permivox


def _infer(svc, messages, schema, limit, cancel):
    ids, thinking, limit = svc.prepare(messages, None, {"enable_thinking": False}, limit)
    sampling = {"temperature": 0, REQUEST_KEY: svc.grammar_for(None, None, None, schema)}
    text = []
    with closing(svc.run(ids, thinking, None, limit, sampling, cancel)) as review:
        for kind, value in review:
            if kind == "ping":
                yield None
            elif kind == "event" and value.kind == "content":
                text.append(value.text)
            elif kind == "done" and value["finish"] == "stop":
                return "".join(text)
            else:
                return None
    return None


def review_events(events, svc, req, ctx, cancel):
    """Review the exact JSON fragments sent to the client before the final delta."""
    reviewer = require_permivox()
    calls = {}
    with closing(events):
        for item in events:
            if item:
                name, data = item
                if name == "content_block_start" and data["content_block"]["type"] == "tool_use":
                    block = data["content_block"]
                    calls[data["index"]] = (block["id"], block["name"], [])
                elif name == "content_block_delta" and data["delta"]["type"] == "input_json_delta":
                    calls[data["index"]][2].append(data["delta"]["partial_json"])
                elif name == "message_delta":
                    delta = data["delta"]
                    verdicts = yield from reviewer.review(partial(_infer, svc), req, ctx, calls,
                                                          delta["stop_reason"], cancel)
                    # Claude transcripts use this prefix to match a previous refusal.
                    for verdict in verdicts.values():
                        if verdict["outcome"] == "flagged":
                            verdict["explanation"] = "QwAda local review: " + verdict["explanation"]
                    delta["safeguard_results"] = [{"type": reviewer.KIND,
                                                   "status": {"type": "available", "tool_uses": verdicts}}]
            yield item
