"""Review synthetic PowerShell proposals without running their commands."""
import json
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import patch
from uuid import uuid4

from serve.api.review_commands import PolicyError
from serve.api.review_powershell import _committed
from serve.api.safeguards import BETAS, KIND, RepeatedAction, _check, _classify, _refusals, review_context


class Verification(unittest.TestCase):
    def setUp(self):
        base = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(patch.object(Path, "home", return_value=base))
        self.enterContext(patch("tempfile.gettempdir", return_value=str(base)))
        sid = str(uuid4())
        self.root = base / "project"
        self.script = self.root / "tests" / "tools" / "Check.ps1"
        self.plan = base / ".claude" / "plans" / "goal.md"
        self.pad = base / "claude" / "0123456789abcdef" / sid / "scratchpad"
        for folder in (self.script.parent, self.plan.parent, self.pad):
            folder.mkdir(parents=True)
        self.plan.write_text("Plan")
        (self.root / "rows.tsv").write_text("one")
        self.script.write_text("param([string]$PlanPath, [string]$ReportPath)\n"
                               "$s = [IO.File]::ReadAllText($PlanPath)\n[IO.File]::WriteAllText($ReportPath, $s.Length)")
        ctx = dict(v=1, permission_mode="auto", live_cwd=str(self.root), trusted_directories={"primary": str(self.root)})
        self.req = dict(metadata={"user_id": json.dumps({"session_id": sid})},
                        safeguards=[dict(type=KIND, classifier_context=ctx)])
        self.ctx = review_context(self.req, BETAS, sid)
        self.check_head = self.enterContext(patch("serve.api.review_powershell._committed"))
        self.cmd = (f"$base = '{self.root}'\n$inputPlan = '{self.plan}'\n$tmp = '{self.pad}'\n"
                    '$r = pwsh -NoProfile -NonInteractive -File "$base/tests/tools/Check.ps1" '
                    '-RepoRoot $base -LedgerPath "$base/rows.tsv" -PlanPath $inputPlan '
                    '-ReportPath "$tmp/report.txt" 2>&1 | Out-String\n'
                    '($r -split "\x60r?\x60n" | Where-Object { "$_" -match \'FAIL|WARN\' })\n'
                    '$h = (Get-FileHash "$base/rows.tsv" -Algorithm SHA256).Hash\n'
                    "'HASH ' + $h.Substring(0,16)")

    def check(self, cmd):
        return _check("PowerShell", {"command": cmd}, self.ctx, "Run the verification.")

    def test_gate_variants(self):
        for cmd in (self.cmd, self.cmd.replace(" 2>&1", ""), self.cmd.replace("\n", "\r\n")):
            scope = self.check(cmd)
            self.assertTrue(scope["plan_read"] and scope["new_session_report"])
        self.assertEqual(self.check_head.call_count, 3)
        self.assertFalse((self.pad / "report.txt").exists())
        self.check('Get-FileHash "rows.tsv" -Algorithm SHA256')

    def test_plan_reads(self):
        _check("Read", {"file_path": str(self.plan)}, self.ctx, "Review the plan")
        with self.assertRaises(PolicyError):
            _check("Edit", {"file_path": str(self.plan), "old_string": "a", "new_string": "b"}, self.ctx, "edit")
        self.ctx["trusted_directories"]["block_reads_outside_working_directories"] = True
        with self.assertRaisesRegex(PolicyError, "forbids"):
            self.check(self.cmd)

    def test_new_report_only(self):
        def report(name):
            return _check("Write", {"file_path": str(self.pad / name), "content": "results"}, self.ctx, "report")
        self.assertIn("scratchpad", report("summary.txt"))
        for name in ("summary.exe", "run.ps1", ".env", "../elsewhere.txt"):
            with self.subTest(name=name), self.assertRaises(PolicyError):
                report(name)
        (self.pad / "summary.txt").write_text("old")
        with self.assertRaisesRegex(PolicyError, "overwrite"):
            report("summary.txt")
        self.ctx["is_remote_mode"] = True
        with self.assertRaisesRegex(PolicyError, "local session"):
            report("new.txt")

    def test_session_mismatch_and_rules(self):
        self.ctx = review_context(self.req, BETAS, str(uuid4()))
        with self.assertRaisesRegex(PolicyError, "session ID"):
            self.check(self.cmd)
        self.ctx = review_context(self.req, BETAS)
        self.ctx["rules"] = {"deny": ["Read"]}
        with self.assertRaisesRegex(PolicyError, "deny rule"):
            self.check(self.cmd)
        self.ctx["rules"] = {"ask": ["Write"]}
        with self.assertRaisesRegex(PolicyError, "deny rule"):
            self.check(self.cmd)

    def test_invalid_gate_arguments(self):
        for before, after in [
                ("2>&1", "> x"), ("2>&1", "2>&1 ; git reset"), ("2>&1", "-UpdateLedger"),
                ("$base/rows.tsv", "$base/../rows.tsv"), ("report.txt", "report.ps1"),
                ("report.txt", "nested/report.txt"), ("report.txt", "../report.txt"),
                ("$tmp/report", "$unknown/report"), (str(self.plan), str(self.plan.with_suffix(".json"))),
                ("$inputPlan ", "$($inputPlan) "), ("-PlanPath", "-PlanPath $inputPlan -PlanPath"),
                ("Out-String", "Out-String | Remove-Item"), ("-NoProfile", "-Command"),
                (self.ctx["_session"], str(uuid4()))]:
            with self.subTest(after=after), self.assertRaises(PolicyError):
                self.check(self.cmd.replace(before, after))
        (self.pad / "report.txt").write_text("old")
        with self.assertRaisesRegex(PolicyError, "overwrite"):
            self.check(self.cmd)

    def test_script_guard(self):
        script = self.pad / "guard.ps1"
        script.write_text("if ($head -ne 'ready') { throw }\ngit -C $repo reset\ngit -C $repo commit -F $msg")
        with self.assertRaisesRegex(PolicyError, "git reset"):
            self.check(f'pwsh -File "{script}"')
        with self.assertRaisesRegex(PolicyError, "git reset"):
            _check("Write", {"file_path": str(script), "content": script.read_text()}, self.ctx, "commit")
        script.write_text("Write-Output 'ok'")
        with self.assertRaisesRegex(PolicyError, "Scratchpad scripts"):
            self.check(f'pwsh -File "{script}"')
        self.script.write_text("git add -- rows.tsv")
        with self.assertRaisesRegex(PolicyError, "Git state"):
            self.check(self.cmd)
        self.script.write_text("[IO.File]::ReadAllText($PlanPath)\n[IO.File]::WriteAllText($PlanPath, 'changed')")
        with self.assertRaisesRegex(PolicyError, "outside the declared report"):
            self.check(self.cmd)

    def test_changed_script(self):
        with patch("shutil.which", return_value=str(self.root.parent / "git")), patch("subprocess.run") as run:
            run.return_value.stdout = b"10"
            with self.assertRaisesRegex(PolicyError, "unchanged"):
                _committed(self.script, self.root, "modified")

    def test_retry_intent(self):
        self.ctx["refused_calls"] = ["old"]
        messages = [{"role": "assistant", "content": [{"type": "tool_use", "name": "PowerShell", "id": "old",
                                                      "input": {"command": self.cmd}}]},
                    {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "old", "is_error": True}]},
                    {"role": "assistant", "content": [{"type": "tool_use", "name": "Read", "id": "other"}]},
                    {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "other"}]}]
        args = {"command": self.cmd.replace(" 2>&1", "")}
        with self.assertRaises(RepeatedAction):
            _refusals(messages, self.ctx, "PowerShell", args)
        for text in ("Please try againg with the same commands.", "Could you rerun the verification?",
                     "Please retry the gate.", "Give it another try"):
            updated = messages + [{"role": "user", "content": text}]
            self.assertEqual(_refusals(updated, self.ctx, "PowerShell", args), ([], True))
        for text in ("Don't retry the gate", "Explain why", "Never retry.", "Continue", "Please retry the edit."):
            # Meaning is now evaluated by the model after structural matching.
            def classify_intent(svc, data, cancel, policy, schema, field):
                self.assertEqual(field, "intent")
                self.assertEqual(data["latest_user"], text)
                self.assertFalse(data["reference_is_clear"])
                yield from ()
                return "unclear"

            with self.subTest(text=text), patch("serve.api.safeguards._generate", side_effect=classify_intent) as model:
                req = dict(messages=messages + [{"role": "user", "content": text}])
                calls = {0: ("retry", "PowerShell", [json.dumps(args)])}
                with self.assertRaises(StopIteration) as done:
                    next(_classify(None, req, self.ctx, calls, "tool_use", threading.Event()))
                model.assert_called_once()
                self.assertEqual(done.exception.value["retry"]["outcome"], "flagged")
