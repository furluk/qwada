"""Match refusals after compaction without retaining raw arguments or tool results."""
import hashlib
import json
import re
import threading
from collections import OrderedDict
from pathlib import Path

from serve.api.review_approval import _tail
from serve.api.review_commands import PolicyError
from serve.api.review_drivers import launch_path
from serve.api.review_powershell import project_file

_cache = OrderedDict()
_lock = threading.Lock()


def _identity(tool, action):
    # Preserve equivalence for cross-shell commands, archive copies and report launches.
    if "archive" in action and "destination" in action:
        value = [str(Path(action[k])) for k in ("archive", "destination")]
    elif tool == "PowerShell" and "command" in action:
        try:
            path = launch_path(action["command"])
        except PolicyError:
            path = None
        value = str(Path(path)) if path else action
    else:
        value = action
    family = "shell" if tool in {"PowerShell", "Bash"} else tool
    def digest(name, data):
        return hashlib.sha256(json.dumps([name, data], sort_keys=True).encode()).digest()

    return digest(family, value), digest(tool, action)


def _session(ctx):
    if ctx.get("_session") and ctx.get("live_cwd"):
        return (ctx["_session"], Path(ctx["live_cwd"]), bool(ctx.get("is_remote_mode")))


def remember(ctx, key, tool, action):
    session = _session(ctx)
    if session:
        identity = _identity(tool, action)
        with _lock:
            _cache[session, key] = identity
            _cache.move_to_end((session, key))
            if len(_cache) > 8192:
                _cache.popitem(last=False)


def _recover(ctx, keys, target):
    """Only accept linked VS Code denials from this project's local session."""
    try:
        rows = _tail(project_file(ctx, None, target), 2 * 1024 * 1024)
        calls = {}
        for row in rows:
            if (row.get("sessionId") != ctx["_session"] or row.get("entrypoint") != "claude-vscode"
                    or row.get("isSidechain") is not False or Path(row["cwd"]) != Path(ctx["live_cwd"])
                    or row["type"] != row["message"]["role"]):
                continue
            blocks = row["message"]["content"]
            if not isinstance(blocks, list):
                continue
            for block in blocks:
                if row["type"] == "assistant" and block["type"] == "tool_use" and block["id"] in keys:
                    calls[block["id"]] = row["uuid"], block
                elif row["type"] == "user" and block["type"] == "tool_result":
                    key = block.get("tool_use_id")
                    if key not in calls:
                        continue
                    parent, call = calls.pop(key)
                    decision = row.get("permissionDecision", {})
                    if (parent and parent == row.get("parentUuid") == row.get("sourceToolAssistantUUID")
                            and block.get("is_error") is True and decision.get("decision") == "reject"
                            and decision.get("reasonCode") == "classifier:auto-mode"):
                        yield call
    except (OSError, ValueError, TypeError, LookupError, AttributeError, RecursionError):
        return


def unresolved(ctx, pending, name, action, target, normalize, repeated, retry):
    """Return the number of unverifiable calls. Compaction alone cannot grant a retry."""
    session = _session(ctx)
    if not pending or not session:
        return len(pending)
    current = _identity(name, action)

    def compare(identity):
        if current[0] == identity[0] and not (retry and current[1] == identity[1]):
            raise repeated("This action was already refused.")

    with _lock:
        for key in tuple(pending):
            identity = _cache.get((session, key))
            if identity is not None:
                compare(identity)
                pending.remove(key)
    if pending:
        for call in _recover(ctx, pending, target):
            key, tool = call["id"], call["name"]
            old = normalize(tool, call["input"])
            remember(ctx, key, tool, old)
            compare(_identity(tool, old))
            pending.discard(key)
    return len(pending)


def inspection(name, action):
    if name == "Read":
        return True
    cmd = action.get("command", "")
    return name in ("Bash", "PowerShell") and bool(re.fullmatch(
        r"(?:pwd|Get-Location|git (?:status(?: --(?:short|porcelain))?|branch --show-current|rev-parse HEAD))", cmd))


def _terms(action):
    return set(re.findall(r"[\w.-]{3,}", " ".join(str(action.get(key, "")) for key in
                       ("command", "file_path", "archive", "destination")).lower()))


def excerpts(history, name, current):
    """Rank related targets first. The budget limits inference only, never equality checks."""
    terms = _terms(current)

    def relevance(entry):
        tool, action = entry
        return len(terms & _terms(action)), tool == name

    result = []
    remaining = 7200
    for tool, action in sorted(history, key=relevance, reverse=True):
        text = json.dumps(action, ensure_ascii=False)[:min(1200, remaining)]
        result.append({"tool": tool, "input_excerpt": text})
        remaining -= len(text)
        if remaining < 300 or len(result) == 24:
            break
    return result
