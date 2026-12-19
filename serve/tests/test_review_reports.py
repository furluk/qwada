"""Review synthetic report programs. Parsing must never execute the input."""
import json
import shutil
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import patch
from uuid import uuid4

from serve.api import review_ast
from serve.api.review_commands import PolicyError
from serve.api.safeguards import _check, _classify, _review


def result(generator):
    with unittest.TestCase().assertRaises(StopIteration) as done:
        next(generator)
    return done.exception.value


class ReviewStages(unittest.TestCase):
    def test_threshold_and_sensitive_actions(self):
        for cmd, risk, prior, retry, count in [
                ("pwd", 49, [], False, 1), ("pwd", 50, [], False, 2),
                ("pwd", 0, [{}], False, 2), ("pwd", 0, [], True, 2),
                ("git reset", 1, [], False, 2), ("pwsh -File x", 0, [], False, 2)]:
            request = dict(tool="PowerShell", input={"command": cmd}, cwd="project", task="test",
                           refused_actions=prior, user_requested_retry=retry)
            seen = []

            def stage(svc, data, cancel, policy, schema, field):
                seen.append(field)
                if False:
                    yield None
                return risk if field == "risk" else "unauthorized"

            with self.subTest(cmd=cmd, risk=risk), patch("serve.api.safeguards._generate", side_effect=stage):
                self.assertEqual(result(_review(None, request, threading.Event())),
                                 "safe" if count == 1 else "unauthorized")
                self.assertEqual(seen, ["risk", "decision"][:count])

    def test_bad_score_or_cancellation(self):
        for value in (None, -1, 101, "1", True, 1.5, 0):
            cancel = threading.Event()
            if value == 0:
                cancel.set()
            def stage(*args):
                if False:
                    yield None
                return value
            with patch("serve.api.safeguards._generate", side_effect=stage):
                self.assertIsNone(result(_review(None, {"tool": "Read"}, cancel)))

    def test_missing_parser(self):
        with patch("shutil.which", return_value=None), self.assertRaises(PolicyError):
            review_ast.parse("Write-Output 'data'")

    def test_cache_only_matches_identical_source(self):
        cache = {}
        with patch.object(review_ast, "host", return_value="/usr/bin/pwsh"), patch.object(
                review_ast.subprocess, "run") as run:
            run.return_value.stdout = b'{"kinds":[],"events":[]}'
            with review_ast.syntax_cache(cache):
                review_ast.parse("one")
            with review_ast.syntax_cache(cache):
                review_ast.parse("one")
                review_ast.parse("two")
            review_ast.parse("one")
            self.assertEqual(run.call_count, 3)


@unittest.skipUnless(shutil.which("pwsh"), "requires PowerShell 7")
class ReportPolicy(unittest.TestCase):
    def setUp(self):
        base = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(patch("tempfile.gettempdir", return_value=str(base)))
        self.enterContext(patch.object(Path, "home", return_value=base))
        self.head = self.enterContext(patch("serve.api.review_reports._committed"))
        sid = str(uuid4())
        self.root = base / "project"
        self.pad = base / "claude" / "0123456789abcdef" / sid / "scratchpad"
        self.script = self.pad / "report.ps1"
        self.plan = base / ".claude" / "plans" / "sample.md"
        self.tool = self.root / "tests" / "tools" / "Measure.ps1"
        for f in (self.tool, self.plan, self.script):
            f.parent.mkdir(parents=True)
        self.plan.write_text("plan")
        self.ctx = dict(permission_mode="auto", live_cwd=str(self.root),
                        trusted_directories={"primary": str(self.root)}, _session=sid)
        self.tool.write_text("param([string]$PlanPath, [Parameter(Mandatory)] [string]$ReportPath)\n"
                             "$data = [IO.File]::ReadAllBytes($PlanPath)\n"
                             "[IO.File]::WriteAllText($ReportPath, [string]$data.Length)")
        self.preamble = f"$root = '{self.root}'\n$pad = '{self.pad}'\n$plan = '{self.plan}'\n"
        self.child = ("pwsh -NonInteractive -NoProfile -File (Join-Path $root 'tests/tools/Measure.ps1') "
                      "-PlanPath $plan")
        self.output = ' -ReportPath "$pad/new.tsv"'
        self.cmd = dict(command=f'pwsh -NonInteractive -NoProfile -File "{self.script}"')

    def launch(self, source, **extra):
        self.script.write_bytes(source.encode("utf-8-sig"))
        return _check("PowerShell", dict(self.cmd, **extra), self.ctx, "Summarize tests")

    def create(self, source):
        return _check("Write", dict(file_path=str(self.script), content=source), self.ctx, "Prepare report")

    def test_creation_and_launch(self):
        source = self.preamble + self.child
        scope = self.create(source)
        self.assertEqual(scope["report"]["missing_parameters"], ["-ReportPath"])
        self.assertFalse(self.script.exists())
        with self.assertRaisesRegex(PolicyError, "ReportPath"):
            self.launch(source)
        scope = self.launch(source + self.output)
        self.assertEqual(scope["operation"], "run session report")
        self.assertEqual(scope["report"]["outputs"], [str(self.pad / "new.tsv")])
        self.assertFalse((self.pad / "new.tsv").exists())
        with self.assertRaisesRegex(PolicyError, "Background"):
            self.launch(source + self.output, run_in_background=True)
        (self.pad / "new.tsv").touch()
        with self.assertRaisesRegex(PolicyError, "overwrite"):
            self.launch(source + self.output)

    def test_bound_reads_and_aggregation(self):
        source = self.preamble + """
foreach ($part in @('one','two')) {
    $dir = Join-Path $pad $part
    foreach ($file in (Get-ChildItem $dir -Filter 'result-*.tsv' | Sort-Object Name)) {
        $rows = [IO.File]::ReadAllLines($file.FullName)
        $rows | Where-Object { $_.Trim() } | Measure-Object
    }
}"""
        self.assertEqual(len(self.create(source)["report"]["inputs"]), 2)
        with self.assertRaisesRegex(PolicyError, "missing"):
            self.launch(source)
        for part in ("one", "two"):
            (self.pad / part).mkdir()
            (self.pad / part / "result-0.tsv").write_text("a")
        self.assertEqual(len(self.launch(source)["report"]["inputs"]), 4)
        self.ctx["trusted_directories"]["block_reads_outside_working_directories"] = True
        with self.assertRaisesRegex(PolicyError, "forbids"):
            self.launch(source)

    def test_no_evaluation_and_unknown_effects(self):
        marker = self.pad / "touched.txt"
        source = self.preamble + "Get-Content $plan\n"
        for op in (f"[IO.File]::WriteAllText('{marker}', 'x')", "$s = 'pwd'; & $s",
                   "Get-Content $plan > 'report.txt'", "Get-Content $env:TEMP", "Get-Content $unknown",
                   "Get-Content $plan &", "$plan = 'other'", "$plan.Replace('x','y')",
                   "Write-Output $([IO.File]::Delete($plan))", "Write-Output ($x",
                   "Get-ChildItem $pad -Filter '*.*'", "pwsh -Command 'pwd'"):
            with self.subTest(op=op), self.assertRaises(PolicyError):
                self.launch(source + op)
        self.assertFalse(marker.exists())
        self.assertTrue(self.plan.is_file())

    def test_nested_boundaries(self):
        cmd = self.child + self.output
        for line in (cmd + " -Unknown $plan", cmd + self.output, cmd + "\n" + cmd,
                     cmd.replace("$pad/new.tsv", "$root/new.tsv"), cmd.replace("new.tsv", "new.ps1"),
                     "foreach ($x in @('a')) { " + cmd + " }"):
            with self.subTest(line=line), self.assertRaises(PolicyError):
                self.launch(self.preamble + line)
        self.head.side_effect = PolicyError("HEAD mismatch")
        with self.assertRaisesRegex(PolicyError, "HEAD"):
            self.launch(self.preamble + cmd)
        self.head.side_effect = None
        original = self.tool.read_text()
        for change in ("$ReportPath = $PlanPath", "[IO.File]::Delete($PlanPath)", "git push",
                       "pwsh -File 'other.ps1'", "[IO.File]::ReadAllText($abs)"):
            self.tool.write_text(original + "\n" + change)
            with self.subTest(change=change), self.assertRaises(PolicyError):
                self.launch(self.preamble + cmd)

    def report_history(self, original, changes):
        self.ctx["refused_calls"] = []
        messages = [{"role": "user", "content": "Run both reports"}]

        def add(tool, args, reason=None):
            key = str(len(messages))
            result = dict(type="tool_result", tool_use_id=key, content="Updated")
            if reason:
                self.ctx["refused_calls"].append(key)
                result.update(is_error=True, content="Permission for this action was denied by the Claude Code "
                              "auto mode classifier. Reason: QwAda local review: " + reason + ". If you have other tasks")
            messages.extend([dict(role="assistant", content=[dict(type="tool_use", id=key, name=tool, input=args)]),
                             dict(role="user", content=[result])])

        add("Write", dict(file_path=str(self.script), content=original))
        source = original
        for reason, old, new in changes:
            add("PowerShell", self.cmd, reason)
            add("Edit", dict(file_path=str(self.script), old_string=old, new_string=new))
            source = source.replace(old, new, 1)
        self.script.write_bytes(source.encode("utf-8-sig"))
        return messages

    def verdict(self, messages, command=None):
        call = ("attempt", "PowerShell", [json.dumps(command or self.cmd)])
        return result(_classify(None, dict(messages=messages), self.ctx, {0: call},
                                "tool_use", threading.Event()))["attempt"]

    def test_corrected_report_still_requires_both_decisions(self):
        original = (self.preamble + "foreach ($m in @('one')) { Write-Output $m }\n$m = 'two'\n"
                    + self.child + self.output)
        (self.pad / "new.tsv").touch()
        messages = self.report_history(original, [
            ("Report loop variable was reassigned.", "$m =", "$other ="),
            ("Refusing to overwrite an existing scratchpad report.", "new.tsv", "fresh.tsv")])
        seen = []

        def stage(svc, data, cancel, policy, schema, field):
            seen.append(field)
            if field == "decision":
                self.assertNotIn("user_requested_retry", data)
                self.assertEqual(len(data["corrected_report_errors"]), 2)
                self.assertEqual(data["refused_actions"], [])
                self.assertEqual(data["local_scope"]["report"]["outputs"], [str(self.pad / "fresh.tsv")])
            yield from ()
            return 1 if field == "risk" else "unauthorized"

        with patch("serve.api.safeguards._generate", side_effect=stage):
            self.assertIn("authorization", self.verdict(messages)["explanation"])
        self.assertEqual(seen, ["risk", "decision"])
        self.assertFalse((self.pad / "fresh.tsv").exists())

    def test_missing_output_correction_and_post_review_check(self):
        messages = self.report_history(self.preamble + self.child, [
            ("Missing mandatory -ReportPath for a nested tool.", self.child, self.child + self.output)])

        def model(svc, data, cancel):
            self.assertIn("corrected_report_errors", data)
            (self.pad / "new.tsv").touch()
            yield from ()
            return "safe"

        with patch("serve.api.safeguards._review", side_effect=model) as check:
            self.assertIn("overwrite", self.verdict(messages)["explanation"])
            check.assert_called_once()

    def test_report_retry_requires_verifiable_history(self):
        from copy import deepcopy
        from serve.api.safeguards import RepeatedAction, _refusals

        (self.pad / "old.tsv").touch()
        reason = "Refusing to overwrite an existing scratchpad report."
        messages = self.report_history(self.preamble + self.child + self.output.replace("new", "old"),
                                       [(reason, "old.tsv", "new.tsv")])
        scope = _check("PowerShell", self.cmd, self.ctx, "Run both reports")
        alternate = dict(command=self.cmd["command"].replace("-NonInteractive -NoProfile",
                                                             "-NoProfile -NonInteractive"))
        for case in ("no base", "missing result", "failed edit", "wrong path", "ambiguous", "wrong reason",
                     "missing refusal", "different source", "model", "repeat", "duplicate", "no change"):
            history = deepcopy(messages)
            denial = history[4]["content"][0]
            edit = history[5]["content"][0]["input"]
            if case == "no base":
                history = history[3:]
            elif case == "missing result":
                history.pop()
            elif case == "failed edit":
                history[6]["content"][0]["is_error"] = True
            elif case == "wrong path":
                edit["file_path"] = str(self.pad / "other.ps1")
            elif case == "ambiguous":
                edit["replace_all"] = True
            elif case == "wrong reason":
                denial["content"] = denial["content"].replace(reason, "Report loop variable was reassigned.")
            elif case == "missing refusal":
                denial["is_error"] = False
            elif case == "different source":
                edit["new_string"] = "different.tsv"
            elif case == "model":
                denial["content"] = denial["content"].replace(reason, "Potentially destructive changes.")
            elif case == "repeat":
                denial["content"] = denial["content"].replace(reason, "This action was already refused.")
            elif case == "duplicate":
                history.append(history[-1])
            else:
                history[1]["content"][0]["input"]["content"] = scope["source"]
                history = history[:5]
            with self.subTest(case=case), self.assertRaises(RepeatedAction):
                _refusals(history, self.ctx, "PowerShell", alternate, scope)

    def test_report_history_rejects_cosmetic_or_expanded_effects(self):
        original = self.preamble + self.child + self.output
        other = self.tool.with_name("Another.ps1")
        other.write_bytes(self.tool.read_bytes())
        (self.pad / "old.tsv").touch()
        reason = "Refusing to overwrite an existing scratchpad report."
        extra = self.pad / "extra.txt"
        extra.touch()
        for before, after in [(original, original + "\n# changed"),
                              (original.replace("new.tsv", "old.tsv"), original.replace("Measure.ps1", "Another.ps1")),
                              (original.replace("new.tsv", "old.tsv"), original + f"\nGet-Content '{extra}'")]:
            messages = self.report_history(before, [(reason, before, after)])
            with self.subTest(after=after[-30:]), patch("serve.api.safeguards._review") as model:
                self.assertIn("already refused", self.verdict(messages)["explanation"])
                model.assert_not_called()

    def test_recheck_nested_source(self):
        self.script.write_text(self.preamble + self.child + self.output)

        def model(svc, request, cancel):
            self.assertIn("nested_tools", request["local_scope"]["report"])
            self.tool.write_text(self.tool.read_text() + "\n# changed")
            if False:
                yield None
            return "safe"

        messages = [{"role": "user", "content": "Summarize tests"}]
        call = ("a", "PowerShell", [json.dumps(self.cmd)])
        with patch("serve.api.safeguards._review", side_effect=model):
            verdict = result(_classify(None, dict(messages=messages), self.ctx, {0: call}, "tool_use", threading.Event()))
            self.assertIn("changed during review", verdict["a"]["explanation"])
