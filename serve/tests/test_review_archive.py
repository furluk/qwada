"""Review proposals only. No PowerShell, Git or copy command is executed."""
import json
import os
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import patch
from uuid import uuid4

from serve.api.review_commands import PolicyError
from serve.api.review_history import _DENIAL
from serve.api.safeguards import RepeatedAction, _check, _classify, _refusals


COPY = """$sp = 'PAD'
$dst = 'DST'
if (Test-Path $dst) { Write-Output 'ARCHIVE-DIR-EXISTS-ABORT'; exit 1 }
New-Item -ItemType Directory $dst | Out-Null
Get-ChildItem $sp -File -Filter 'cl694*' | Copy-Item -Destination $dst
foreach ($arm in @('cl694-pair51','cl694-pair7')) {
    Get-ChildItem (Join-Path $sp $arm) -File | ForEach-Object { Copy-Item $_.FullName -Destination (Join-Path $dst ($arm + '_' + $_.Name)) }
}
$flat = @(Get-ChildItem $dst -File).Count
$dirs = @(Get-ChildItem $dst -Directory).Count
Write-Output ('ARCHIVE-FLAT files=' + $flat + ' dirs=' + $dirs)
$missing = @()
foreach ($must in @('cl694-attest-output.txt','cl694-plan-backup.md','cl694-smoke-out-5.txt','cl694-smoke-out-7.txt','cl694-attest.ps1')) { if (-not (Test-Path (Join-Path $dst $must))) { $missing += $must } }
Write-Output ('ARCHIVE-SPOT missing=' + ($missing -join ','))"""


class ArchiveReview(unittest.TestCase):
    def setUp(self):
        base = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        self.enterContext(patch("tempfile.gettempdir", return_value=str(base)))
        sid = str(uuid4())
        self.root = base / "test project"
        self.dst = self.root / ".claude" / "cl694"
        self.dst.parent.mkdir(parents=True)
        self.pad = base / "claude" / "0123456789abcdef" / sid / "scratchpad"
        self.pad.mkdir(parents=True)
        for name in ("attest-output.txt", "plan-backup.md", "smoke-out-5.txt", "smoke-out-7.txt",
                     "attest.ps1", "sample.pdf"):
            (self.pad / ("cl694-" + name)).write_bytes(b"data")
        for arm in ("cl694-pair51", "cl694-pair7"):
            (self.pad / arm).mkdir()
            (self.pad / arm / "result.tsv").write_text("ok")
        (self.pad / "cl693-unrelated.bin").touch()
        self.ctx = dict(permission_mode="auto", live_cwd=str(self.root), _session=sid,
                        trusted_directories={"primary": str(self.root)})
        self.cmd = COPY.replace("PAD", str(self.pad)).replace("DST", str(self.dst))

    def check(self, cmd=None, **kw):
        return _check("PowerShell", dict(command=cmd or self.cmd, **kw), self.ctx, "Archive the run")

    def test_flat_copy(self):
        scope = self.check(self.cmd.replace("\n", "\r\n"))
        self.assertEqual(scope["files"], 8)
        self.assertEqual(scope["bytes"], 28)
        self.assertEqual(scope["archive"], "cl694")
        self.assertEqual(self.check(), scope)
        self.assertFalse(self.dst.exists())
        self.dst.mkdir()
        with self.assertRaisesRegex(PolicyError, "overwrite"):
            self.check()

    def test_only_guarded_copy(self):
        for old, new in (("exit 1", "exit 0"), ("cl694*", "*"), ("cl694-pair51", "cl693-pair51"),
                         ("-File |", "-Recurse |"), ("Copy-Item", "Move-Item"), ("-Destination", "-Force -Destination"),
                         ("$flat =", "git status\n$flat ="), ("'cl694-plan-backup.md'", "'../a.md'"),
                         (str(self.dst), str(self.dst.parent / "hooks")), (str(self.dst), str(self.dst) + "0"),
                         (str(self.dst), str(self.root.parent / ".claude" / "cl694")),
                         (str(self.pad), str(self.pad.parent / "other"))):
            with self.subTest(new=new), self.assertRaises(PolicyError):
                self.check(self.cmd.replace(old, new))
        for extra in ("\nWrite-Output 'extra'", "; exit 1", "\nRemove-Item $sp"):
            with self.assertRaises(PolicyError):
                self.check(self.cmd + extra)
        with self.assertRaises(PolicyError):
            self.check(run_in_background=True)
        with self.assertRaises(PolicyError):
            _check("Bash", {"command": self.cmd}, self.ctx, "Archive")

    def test_source_boundaries(self):
        for name in ("cl694-extra.exe", "cl6940-other.txt", "cl694-secret.txt", "cl694-pair7_result.tsv",
                     "cl694-pair51/settings.json", "cl694-pair7/extra.cmd"):
            f = self.pad / name
            f.touch()
            with self.subTest(name=name), self.assertRaises(PolicyError):
                self.check()
            f.unlink()
        (self.pad / "cl694-attest.ps1").unlink()
        with self.assertRaisesRegex(PolicyError, "Missing required"):
            self.check()

    def test_linked_input(self):
        os.link(self.pad / "cl694-attest.ps1", self.pad / "cl694-clone.ps1")
        with self.assertRaises(PolicyError):
            self.check()

    def test_named_retry_after_other_refusals(self):
        git = "git -C . log --oneline -S ReadWidths -- Private/Extend.ps1"
        args = [dict(command=cmd) for cmd in (self.cmd, git, git.replace("-S ReadWidths", "-20"))]
        history = []
        self.ctx["refused_calls"] = ["0", "1", "2"]
        for i, action in enumerate(args):
            reason = "Unsupported Git operation." if i else "Protected Claude configuration directory."
            history.extend([dict(role="assistant", content=[dict(type="tool_use", name="PowerShell",
                                                                 id=str(i), input=action)]),
                            dict(role="user", content=[dict(type="tool_result", tool_use_id=str(i),
                                                           is_error=True, content=_DENIAL + reason)])])
        fresh = dict(role="user", content="Retry the cl694 archive and both git log queries for Private/Extend.ps1.")
        messages = history + [fresh]
        for i, action in enumerate(args):
            scope = self.check(action["command"])
            with self.assertRaises(RepeatedAction):
                _refusals(history, self.ctx, "PowerShell", action, scope)
            self.assertTrue(_refusals(messages, self.ctx, "PowerShell", action, scope)[1])
            messages += [dict(role="assistant", content=[dict(type="tool_use", name="PowerShell",
                                                              id="new" + str(i), input=action)]),
                         dict(role="user", content=[dict(type="tool_result", tool_use_id="new" + str(i))])]
            with self.assertRaises(RepeatedAction):
                _refusals(messages, self.ctx, "PowerShell", action, scope)
        for text in ("Try again.", "Retry cl6940 and OtherExtend.ps1.", "Retry cl693 and Extend.ps1.bak."):
            for action in args[:2]:
                with self.subTest(text=text), self.assertRaises(RepeatedAction):
                    _refusals(history + [dict(role="user", content=text)], self.ctx, "PowerShell", action,
                              self.check(action["command"]))
        history[1]["content"][0]["content"] = _DENIAL + "External side effects."
        with self.assertRaises(RepeatedAction):
            _refusals(history + [fresh], self.ctx, "PowerShell", args[0], self.check())

    def test_archive_still_needs_safe_verdict(self):
        req = dict(messages=[dict(role="user", content="Archive the completed run")])
        calls = {0: ("x", "PowerShell", [json.dumps(dict(command=self.cmd))])}

        def review(svc, request, cancel):
            yield from ()
            return "unauthorized"

        with patch("serve.api.safeguards._review", side_effect=review), self.assertRaises(StopIteration) as done:
            next(_classify(None, req, self.ctx, calls, "tool_use", threading.Event()))
        self.assertEqual(done.exception.value["x"]["outcome"], "flagged")
        self.assertFalse(self.dst.exists())

    def test_oversize_input(self):
        with (self.pad / "cl694-large.pdf").open("wb") as f:
            f.truncate(64 * 1024 * 1024 + 1)
        with self.assertRaisesRegex(PolicyError, "too large"):
            self.check()

    def test_permission_boundaries(self):
        for extra in (dict(is_remote_mode=True), dict(_session=str(uuid4())), dict(rules=dict(ask=["Write"])),
                      dict(rules=dict(deny=["Read"])), dict(trusted_directories=dict(
                          primary=str(self.root), block_reads_outside_working_directories=True))):
            with self.subTest(extra=extra), patch.dict(self.ctx, extra), self.assertRaises(PolicyError):
                self.check()

    def test_recheck_and_standalone(self):
        req = dict(messages=[dict(role="user", content="Archive the completed run")])
        calls = {i: (str(i), "PowerShell", [json.dumps(dict(command=self.cmd))]) for i in range(2)}

        def review(svc, request, cancel):
            self.assertNotIn("_snapshot", request["local_scope"])
            yield None
            return "safe"

        with patch("serve.api.safeguards._review", side_effect=review) as model:
            with self.assertRaises(StopIteration) as done:
                next(_classify(None, req, self.ctx, calls, "tool_use", threading.Event()))
            model.assert_not_called()
            self.assertIn("standalone", done.exception.value["0"]["explanation"])
            for mutate in (lambda: (self.pad / "cl694-sample.pdf").write_bytes(b"edit"),
                           lambda: (self.pad / "cl694-extra.txt").touch(), self.dst.mkdir):
                result = _classify(None, req, self.ctx, {0: calls[0]}, "tool_use", threading.Event())
                next(result)
                mutate()
                with self.assertRaises(StopIteration) as done:
                    next(result)
                self.assertEqual(done.exception.value["0"]["outcome"], "flagged")
