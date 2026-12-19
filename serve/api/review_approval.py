"""Verify one local VS Code AskUserQuestion answer against the session's own transcript."""
import json
import re
import threading
import time
from datetime import datetime
from pathlib import Path

from serve.api.review_commands import require
from serve.api.review_powershell import project_file

_lock = threading.Lock()
_used = {}
_WINDOW = 300


def _tail(path, limit=256 * 1024):
    """Only read the last part of the active local session. Never follow client-supplied log paths."""
    with path.open("rb") as stream:
        start = max(0, stream.seek(0, 2) - limit)
        stream.seek(start)
        if start:
            stream.readline()
        data = stream.read(limit)
    rows = []
    for raw in data.splitlines():
        row = json.loads(raw)
        if row.get("type") in {"assistant", "user"}:
            rows.append(row)
    return rows


def check_script_reference(text, script, *, required):
    """An explicit script reference must match the validated file, regardless of language."""
    paths = re.findall(r"(?i)[a-z0-9_./\\:-]+\.ps1(?:[.a-z0-9_-]*[a-z0-9_-])?", text)
    require((paths or not required) and all(Path(p) in (Path(script.name), script) for p in paths),
            "Pester attestation needs explicit approval. Please retry the named script.")


def _evidence(rows, ctx, script, source, failed, denial, ask, answer):
    """Check the linked Write, refusal, question and one-time user decision."""
    chain = []
    last = None
    for row in reversed(rows):
        require(row.get("sessionId") == ctx["_session"] and row.get("entrypoint") == "claude-vscode"
                and row.get("isSidechain") is False and Path(row["cwd"]) == ctx["_project"]
                and row.get("uuid") and (last is None or row["uuid"] == last),
                "Unverified conversation branch.")
        last = row["parentUuid"]
        content = row["message"]["content"]
        require(isinstance(content, list), "Unverified user turn.")
        if row["type"] == "assistant" and all(b["type"] in {"thinking", "text"} for b in content):
            continue
        require(len(content) == 1, "Ambiguous approval batch.")
        chain.append((row, content[0]))
        if len(chain) == 6:
            break
    (write, w), (written, wr), (call, c), (denied, d), (question, q), (result, a) = reversed(chain)
    for parent, child in ((write, written), (call, denied), (question, result)):
        require(parent["type"] == "assistant" and child["type"] == "user"
                and child["sourceToolAssistantUUID"] == child["parentUuid"] == parent["uuid"],
                "Unverified tool result provenance.")
    require(w["type"] == "tool_use" and w["name"] == "Write" and wr["type"] == "tool_result"
            and wr["tool_use_id"] == w["id"] and not wr.get("is_error")
            and Path(w["input"]["file_path"]) == script
            and w["input"]["content"].replace("\r\n", "\n") == source.replace("\r\n", "\n"),
            "Cannot bind approval to the reviewed script.")
    require(c == failed and d["tool_use_id"] == denial["tool_use_id"] and d.get("is_error") is True
            and denied["permissionDecision"].get("reasonCode") == "classifier:auto-mode"
            and denied["permissionDecision"]["decision"] == "reject" and q == ask and a == answer,
            "Question does not match the local refusal.")
    decision = result["permissionDecision"]
    require(decision["decision"] == "accept" and decision["source"] == "user_temporary"
            and decision["grantScope"] == "once", "Expected an interactive one-time decision.")
    question, = ask["input"]["questions"]
    prompt = question["question"]
    selected = result["toolUseResult"]["answers"]
    label = selected[prompt]
    require(result["toolUseResult"]["questions"] == [question] and list(selected) == [prompt]
            and question["multiSelect"] is False and isinstance(label, str) and 0 < len(label) <= 160
            and isinstance(prompt, str) and 0 < len(prompt) <= 512
            and isinstance(a["content"], str) and prompt in a["content"] and label in a["content"]
            and sum(opt["label"] == label for opt in question["options"]) == 1,
            "Expected one verified selection.")
    check_script_reference(prompt, script, required=True)
    check_script_reference(label, script, required=False)
    stamp = datetime.fromisoformat(result["timestamp"]).timestamp()
    require(0 <= time.time() - stamp <= _WINDOW, "Question approval has expired.")
    return stamp, {"question": prompt, "answer": label}


def question_retry(messages, ctx, args, scope, target):
    """Untrusted API text alone cannot establish a user decision."""
    try:
        if scope.get("operation") != "run Pester attestation" or ctx.get("permission_mode") != "auto":
            return None
        turns = []
        for m in reversed(messages):
            content = m.get("content")
            if not isinstance(content, list):
                break
            blocks = [b for b in content if b.get("type") in {"tool_use", "tool_result"}]
            if not blocks and m["role"] == "assistant":
                continue
            if len(blocks) != 1 or m["role"] == "user" and len(content) != 1:
                break
            turns.append((m["role"], blocks[0]))
            if len(turns) == 4:
                break
        if [role for role, _ in turns] != ["user", "assistant", "user", "assistant"]:
            return None
        answer, ask, denial, failed = [block for _, block in turns]
        if not (ask.get("name") == "AskUserQuestion" and ask["type"] == "tool_use"
                and answer["type"] == "tool_result" and not answer.get("is_error")
                and answer["tool_use_id"] == ask["id"] and failed["name"] == "PowerShell"
                and failed["type"] == "tool_use" and failed["input"] == args and denial["type"] == "tool_result"
                and denial["is_error"] is True and denial["tool_use_id"] == failed["id"]
                and failed["id"] in ctx["refused_calls"] and not ctx.get("is_remote_mode")):
            return None
        script = Path(scope["script"])
        path = project_file(ctx, None, target)
        stamp, selection = _evidence(_tail(path), ctx, script, scope["source"], failed, denial, ask, answer)
        key = (ctx["_session"], ask["id"])
        with _lock:
            for old in [k for k, expiry in _used.items() if expiry < time.time()]:
                del _used[old]
            if key in _used or len(_used) >= 1024:
                return None
            _used[key] = stamp + _WINDOW
        return failed["id"], selection
    except (OSError, LookupError, ValueError, TypeError, AttributeError, OverflowError, RecursionError):
        return None
