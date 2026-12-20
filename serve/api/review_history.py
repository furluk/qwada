"""Verify earlier policy refusals and reconstruct corrected session reports."""
import re
from pathlib import Path

from serve.api.review_commands import PolicyError, require
from serve.api.review_powershell import REPORT_EXISTS, SCRIPT_EXISTS
from serve.api.review_reports import LOOP_REASSIGNED, MISSING_OUTPUT, Report

_DENIAL = "Permission for this action was denied by the Claude Code auto mode classifier. Reason: QwAda local review: "
_REASONS = (LOOP_REASSIGNED, REPORT_EXISTS, MISSING_OUTPUT, SCRIPT_EXISTS)


def _reason(result, reasons=_REASONS):
    text = result.get("content")
    if isinstance(text, list) and len(text) == 1 and text[0].get("type") == "text":
        text = text[0].get("text")
    if result.get("is_error") is True and isinstance(text, str):
        for reason in reasons:
            if text == _DENIAL + reason or text.startswith((_DENIAL + reason + ". ", _DENIAL + reason + " ")):
                return reason
    return None


def named_retry(messages, scope, key, tool, command, direct_text):
    """An older syntax rejection can be reconsidered once for a freshly named target."""
    if not isinstance(scope, dict) or tool != "PowerShell":
        return False
    if scope.get("operation") == "create project archive":
        target = scope["archive"]
        reason = "Protected Claude configuration directory."
    elif scope.get("operation") == "inspect project history":
        target = Path(scope["file"]).name
        reason = "Unsupported Git operation."
    else:
        return False
    target_pattern = re.compile(r"(?<![\w.-])" + re.escape(target) + r"(?![\w-]|\.\w)", re.I)
    requested = denied = False
    for message in reversed(messages):
        content = message.get("content")
        blocks = content if isinstance(content, list) else []
        if message.get("role") == "user":
            text = direct_text(message)
            if text:
                if requested or not target or not target_pattern.search(text):
                    return False
                requested = True
            for block in blocks:
                if block.get("type") == "tool_result" and block.get("tool_use_id") == key:
                    if not requested or denied or len(blocks) != 1 or not _reason(block, (reason,)):
                        return False
                    denied = True
        elif message.get("role") == "assistant":
            for block in blocks:
                if block.get("type") != "tool_use":
                    continue
                if block.get("id") == key:
                    return denied
                if block.get("input", {}).get("command", "").strip() == command:
                    return False
    return False


def _versions(messages, script, refused):
    """Require ordered, unambiguous results and a known base for every edit."""
    pending = None
    seen = set()
    versions = {}
    source = None
    for message in messages:
        blocks = message.get("content")
        if not isinstance(blocks, list):
            continue
        for block in blocks:
            if message.get("role") == "assistant" and block.get("type") == "tool_use":
                key = block.get("id")
                args = block.get("input", {})
                if key not in refused and not (block.get("name") in ("Write", "Edit")
                        and isinstance(args.get("file_path"), str) and Path(args["file_path"]) == script):
                    continue
                require(key and key not in seen and not pending, "Ambiguous report history.")
                seen.add(key)
                pending = block
            elif message.get("role") == "user" and block.get("type") == "tool_result":
                key = block.get("tool_use_id")
                if key not in seen:
                    continue
                require(pending and pending["id"] == key, "Ambiguous report result.")
                call, pending = pending, None
                if key in refused:
                    reason = _reason(block)
                    require(reason and source, "Unverified report refusal.")
                    versions[key] = (source, reason)
                    continue
                if block.get("is_error", False) is not False:
                    continue
                args = call["input"]
                if call["name"] == "Write":
                    source = args["content"]
                elif source is not None:
                    old = args["old_string"].replace("\r\n", "\n")
                    new = args["new_string"]
                    require(not args.get("replace_all") and old and source.count(old) == 1,
                            "Ambiguous report edit.")
                    source = source.replace(old, new, 1)
                if source is not None:
                    require(len(source.encode()) <= 16000, "Report history exceeds the review limit.")
                    source = source.replace("\r\n", "\n")
    require(not pending and versions.keys() == refused, "Incomplete report history.")
    return source, versions


def _output_template(scope):
    """Replace only validated output operands, including each generated runner's paired launch."""
    source = scope["source"].replace("\r\n", "\n")
    runners = {run["script"] for run in scope["pester"]}
    names = set(scope["new_files"])
    slots = {}

    def replace(match):
        name = match[2]
        if name not in names:
            return match[0]
        slot, count = slots.get(name, (len(slots), 0))
        slots[name] = (slot, count + 1)
        return match[1] + f"<output{slot}>" + Path(name).suffix + '"'

    template = re.sub(r'("\$sp[/\\])([\w.-]+)"', replace, source)
    require(slots.keys() == names and all(count == (2 if name in runners else 1)
                                         for name, (_, count) in slots.items()), "Ambiguous output history.")
    return template


def _corrected_attestation(script, old, reason, scope, check_path, external):
    """Reproduce the collision without relaxing any checks on the proposed launch."""
    from serve.api.review_attest import inspect
    if reason not in (SCRIPT_EXISTS, REPORT_EXISTS):
        return False
    collisions = []

    def historical(raw, role):
        try:
            return external(raw, role)
        except PolicyError as exc:
            if str(exc) != {"new_script": SCRIPT_EXISTS, "report": REPORT_EXISTS}.get(role):
                raise
            collisions.append(str(exc))
            return external(raw, "script" if role == "new_script" else "result")

    before = inspect(script, old, check_path, historical)
    return (collisions and collisions[0] == reason and before["_snapshot"] == scope["_snapshot"]
            and _output_template(before) == _output_template(scope))


def _script_events(messages, script, refused):
    """Select only relevant writes, edits and refused calls, with their paired results."""
    ids = set(refused)
    for i, message in enumerate(messages):
        blocks = message.get("content")
        if not isinstance(blocks, list):
            continue
        for block in blocks:
            args = block.get("input", {})
            if message.get("role") == "assistant" and block.get("type") == "tool_use" and (
                    block["id"] in refused or block.get("name") in {"Write", "Edit"}
                    and isinstance(args.get("file_path"), str) and Path(args["file_path"]) == script):
                ids.add(block["id"])
                yield i, block
            elif (message.get("role") == "user" and block.get("type") == "tool_result"
                  and block.get("tool_use_id") in ids):
                yield i, block


def _before_compaction(messages, script, refused, ctx, target):
    """Recover a missing Write only when local VS Code records corroborate the retained suffix."""
    from serve.api.review_approval import _tail
    from serve.api.review_powershell import project_file
    incoming = [b for _, b in _script_events(messages, script, refused)]
    if not incoming or any(b.get("name") == "Write" for b in incoming):
        return messages
    rows = _tail(project_file(ctx, None, target), 2 * 1024 * 1024)
    local = [row["message"] for row in rows]
    events = list(_script_events(local, script, refused))
    require(len(events) > len(incoming), "Incomplete attestation history.")
    parent = None
    for index, block in events:
        row = rows[index]
        require(row["sessionId"] == ctx["_session"] and Path(row["cwd"]) == ctx["_project"]
                and row["entrypoint"] == "claude-vscode" and row["isSidechain"] is False
                and row["type"] == row["message"]["role"], "Unverified attestation history.")
        if block["type"] == "tool_use":
            parent = row["uuid"]
        else:
            require(parent and row["sourceToolAssistantUUID"] == row["parentUuid"] == parent,
                    "Unverified attestation result.")
            if block["tool_use_id"] in refused:
                decision = row["permissionDecision"]
                require(decision["reasonCode"] == "classifier:auto-mode" and decision["decision"] == "reject",
                        "Unverified attestation refusal.")
            elif not block.get("is_error"):
                require(row["toolUseResult"]["userModified"] is False, "Unverified edit.")
            parent = None
    for (_, recorded), sent in zip(events[-len(incoming):], incoming, strict=True):
        if sent["type"] == "tool_result":
            require(recorded["type"] == "tool_result" and recorded["tool_use_id"] == sent["tool_use_id"]
                    and recorded.get("is_error", False) == sent.get("is_error", False)
                    and _reason(recorded) == _reason(sent), "Different attestation result.")
        else:
            require(recorded == sent, "Different attestation request.")
    return local


def corrected_reports(messages, scope, refused, check_path, external, ctx=None, target=None):
    """A correction is evidence for fresh review, never user authorization."""
    if len(refused) > 3:
        return []
    script = Path(scope["script"])
    try:
        if scope["operation"] == "run Pester attestation" and ctx:
            messages = _before_compaction(messages, script, refused, ctx, target)
        source, versions = _versions(messages, script, refused)
        if source != scope["source"].replace("\r\n", "\n"):
            return []
        for old, reason in versions.values():
            if old == source:
                return []
            if scope["operation"] == "run Pester attestation":
                if not _corrected_attestation(script, old, reason, scope, check_path, external):
                    return []
            elif not Report(script, check_path, external, launch=True).compare_refused(old, reason, scope["report"]):
                return []
        return [reason for _, reason in versions.values()]
    except (OSError, LookupError, ValueError, TypeError, AttributeError, RecursionError):
        return []
