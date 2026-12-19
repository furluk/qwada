"""Reconstruct refused session reports from successful Claude file operations."""
from pathlib import Path

from serve.api.review_commands import require
from serve.api.review_powershell import REPORT_EXISTS
from serve.api.review_reports import LOOP_REASSIGNED, MISSING_OUTPUT, Report

_DENIAL = "Permission for this action was denied by the Claude Code auto mode classifier. Reason: QwAda local review: "
_REASONS = (LOOP_REASSIGNED, REPORT_EXISTS, MISSING_OUTPUT)


def _reason(result):
    text = result.get("content")
    if isinstance(text, list) and len(text) == 1 and text[0].get("type") == "text":
        text = text[0].get("text")
    if result.get("is_error") is True and isinstance(text, str):
        for reason in _REASONS:
            if text == _DENIAL + reason or text.startswith((_DENIAL + reason + ". ", _DENIAL + reason + " ")):
                return reason
    return None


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


def corrected_reports(messages, scope, refused, check_path, external):
    """A correction is evidence for fresh review, never user authorization."""
    if len(refused) > 3:
        return []
    script = Path(scope["script"])
    try:
        source, versions = _versions(messages, script, refused)
        if source != scope["source"].replace("\r\n", "\n"):
            return []
        for old, reason in versions.values():
            if old == source or not Report(script, check_path, external, launch=True).compare_refused(
                    old, reason, scope["report"]):
                return []
        return [reason for _, reason in versions.values()]
    except (OSError, LookupError, ValueError, TypeError, AttributeError):
        return []
