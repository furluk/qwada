"""Bind PermiVox to QwAda's inference loop and Anthropic event stream."""
from contextlib import closing
from functools import lru_cache, partial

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


@lru_cache
def permivox_problem() -> str | None:
    """Why the page cannot offer local tool review; None: it can."""
    try:
        require_permivox()
    except RuntimeError as e:
        return "PermiVox is not installed for this server." if isinstance(e.__cause__, ImportError) else \
            "The installed PermiVox version does not work with this server."
    return None


def review_backend(options):
    """Select once per server. Only auto delegates selection to the environment."""
    if not options.local_tool_review:
        if options.permivox_dashboard or options.permivox_backend != "auto":
            raise ValueError("PermiVox options require --local-tool-review")
        return None
    reviewer = require_permivox()
    if options.permivox_backend == "auto" and not options.permivox_dashboard:
        return None
    if options.permivox_backend == "classic":
        if options.permivox_dashboard:
            raise ValueError("--permivox-dashboard requires the embedded backend")
        return False
    if options.permivox_backend == "auto":
        backend = reviewer.runtime.configured()
        if backend is not None:
            if not isinstance(backend, reviewer.Engine):
                raise ValueError("--permivox-dashboard cannot manage a remote service")
            return backend
    return reviewer.Engine(reviewer.Store(reviewer.runtime.data_dir() / "preferences.db"))


def start_dashboard(backend):
    """Keep the dashboard optional when another application owns the port."""
    try:
        from permivox.desktop import Dashboard
        dashboard = Dashboard(backend.store)
        dashboard.start()
    except Exception as exc:
        print(f"[server] warning: PermiVox dashboard unavailable ({type(exc).__name__})", flush=True)
        return None
    print(f"[server] permivox dashboard=http://127.0.0.1:{dashboard.port}/", flush=True)
    return dashboard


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
                    options = {} if svc.review_backend is None else {"backend": svc.review_backend}
                    verdicts = yield from reviewer.review(partial(_infer, svc), req, ctx, calls,
                                                          delta["stop_reason"], cancel, **options)
                    # Claude transcripts use this prefix to match a previous refusal.
                    for verdict in verdicts.values():
                        if verdict["outcome"] == "flagged":
                            verdict["explanation"] = "QwAda local review: " + verdict["explanation"]
                    delta["safeguard_results"] = [{"type": reviewer.KIND,
                                                   "status": {"type": "available", "tool_uses": verdicts}}]
            yield item
