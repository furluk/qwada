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
