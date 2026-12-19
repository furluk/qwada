"""Synthetic local review proposals. No PowerShell or child processes run here."""
import json
import os
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import patch
from uuid import uuid4

from serve.api import review_drivers
from serve.api.review_commands import PolicyError
from serve.api.safeguards import RepeatedAction, _check, _classify, _refusals


class DriverReview(unittest.TestCase):
    def setUp(self):
        base = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(patch("tempfile.gettempdir", return_value=str(base)))
        sid = str(uuid4())
        self.root = base / "project"
        self.pad = base / "claude" / "0123456789abcdef" / sid / "scratchpad"
        self.archive = self.root / ".claude" / "cl1" / "runner.ps1"
        self.script = self.pad / "test.ps1"
        self.suite = self.root / "scripts" / "Invoke-Suite.ps1"
        self.timing = self.root / "tests" / "tools" / "suite-timings.tsv"
        for f in self.script, self.archive, self.suite, self.timing:
            f.parent.mkdir(parents=True)
        self.suite.write_text("# suite")
        self.timing.write_text("sample")
        self.ctx = dict(permission_mode="auto", live_cwd=str(self.root),
                        trusted_directories={"primary": str(self.root)}, _session=sid)
        self.head = self.enterContext(patch.object(review_drivers, "_committed"))
        self.hosts = self.enterContext(patch.object(review_drivers, "_hosts", return_value=["legacy", "modern"]))
        self.prefix = f"$sp = '{self.pad}'\n"
        self.clone = (self.prefix + f"$src = [IO.File]::ReadAllText('{self.archive}')\n"
                      "$d = $src -replace 'old', 'new'\n$d = $d -replace 'test A', 'test B'\n"
                      '[IO.File]::WriteAllText("$sp/test.ps1", $d, (New-Object Text.UTF8Encoding($true)))\n')
        counts = "'old: ' + ([regex]::Matches($d,'old').Count) + ' new: ' + ([regex]::Matches($d,'new').Count)"
        self.first = self.clone + counts + """ + ' header ' + (($d -split "`n")[1].Trim())"""
        self.second = self.clone + counts + """\n'header ' + (Get-Content "$sp/test.ps1" -TotalCount 2 | Select-Object -Last 1)"""
        self.launch = self.prefix + 'pwsh -NonInteractive -NoProfile -File "$sp/test.ps1"'
        self.driver = (
            "# test A\n$ErrorActionPreference = 'Continue'\n"
            f"$repo = '{self.root}'\n" + self.prefix +
            "$ps51 = 'host.exe'\n$pwsh = (Get-Command pwsh).Source\n"
            "$suite = Join-Path $repo 'scripts\\Invoke-Suite.ps1'\n"
            "foreach ($d in @('old51', 'old7')) { New-Item -ItemType Directory -Force (Join-Path $sp $d) | Out-Null }\n"
            + review_drivers._WALK.replace("-PassThru ", "-PassThru `\n    ") + "\n"
            + review_drivers._TIMING.replace("PHASE", "PRE") + "\n"
            "$e1 = Walk 'old51' $ps51 @()\n"
            + review_drivers._SUMMARY.replace("'OUTPUT'", "'old51'") + "\n"
            "$e3 = Walk 'old7' $pwsh @()\n"
            + review_drivers._TIMING.replace("PHASE", "POST") + "\nWrite-Output 'DONE'\n")
        self.archive.write_bytes(self.driver.replace("\n", "\r\n").encode("utf-8-sig"))

    def command(self, command, **extra):
        return _check("PowerShell", dict(command=command, **extra), self.ctx, "Run both test suites")

    def write(self, source):
        return _check("Write", dict(file_path=str(self.script), content=source), self.ctx, "Prepare tests")

    def test_archive_boundaries(self):
        _check("Read", {"file_path": str(self.archive)}, self.ctx, "inspect")
        self.command("Get-Content '.claude/cl1/runner.ps1' -Raw")
        self.command(f"[IO.File]::ReadAllText('{self.archive}')")
        for rel in ("settings.json", "hooks/a.ps1", "cl1/settings.local.json", "cl1/hooks/run.ps1",
                    "cl1/credentials.json", "cl1/.git/key.txt", "cl1/secret.txt", "cl1/tools.exe"):
            path = self.root / ".claude" / rel
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("x")
            with self.subTest(rel=rel), self.assertRaises(PolicyError):
                _check("Read", {"file_path": str(path)}, self.ctx, "inspect")
        for cmd in ("Get-Content '.claude/cl1/../settings.json'", "Get-Content '.claude/cl1/*.ps1'",
                    "Get-Content '.claude/cl1/runner.ps1'; pwd", "[IO.File]::ReadAllText('.claude/cl1/runner.ps1')"):
            with self.subTest(cmd=cmd), self.assertRaises(PolicyError):
                self.command(cmd)
        with self.assertRaises(PolicyError):
            _check("Write", {"file_path": str(self.archive.parent / "new.txt"), "content": "x"}, self.ctx, "write")
        link = self.archive.parent / "other.ps1"
        os.link(self.archive, link)
        with self.assertRaises(PolicyError):
            self.command(self.first)

    def test_text_processing(self):
        read = "$s = Get-Content 'data.txt' -Raw\n"
        self.command(read + '$s -split "`r?`n"')
        self.command(read + "$s.Replace('a','b')")
        self.command(read + "$s -replace 'a', 'b'")
        for prefix in ("$s = Get-Item 'data.txt'\n", read + "$s = Get-Item 'data.txt'\n"):
            with self.assertRaises(PolicyError):
                self.command(prefix + "$s.Replace('a','b')")
        for suffix in ('"`x"', '"$(pwd)"', 'Get-Content "a`tb"', 'replace a b', 'GE `\nT'):
            with self.subTest(suffix=suffix), self.assertRaises(PolicyError):
                self.command(read + suffix)

    def test_copy_variants_and_launch(self):
        expected = self.driver.replace("old", "new").replace("test A", "test B")
        for cmd in (self.first, self.second, self.first.replace("$src -replace 'old', 'new'", "$src.Replace('old', 'new')")):
            scope = self.command(cmd)
            self.assertEqual(scope["source"].replace("\r\n", "\n"), expected)
            self.assertFalse(scope["execution"])
            self.assertEqual(scope["driver"]["output_directories"], ["new51", "new7"])
        self.assertFalse(self.script.exists())
        self.assertEqual(self.write(expected)["operation"], "create session script")
        self.script.write_bytes(expected.encode("utf-8-sig"))
        for cmd in (self.launch, f'pwsh -NoProfile -NonInteractive -File "{self.script}"'):
            self.assertEqual(self.command(cmd, run_in_background=True)["operation"], "run test driver")
            self.assertEqual(self.command(cmd)["source"], expected)
        self.head.assert_called_with(self.suite, self.root, "# suite")
        with self.assertRaisesRegex(PolicyError, "overwrite"):
            self.command(self.first)

    def test_new_script_is_not_execution_permission(self):
        self.assertFalse(self.write("Write-Output 'test'")["execution"])
        self.script.write_text("Write-Output 'test'")
        with self.assertRaises(PolicyError):
            self.command(self.launch)
        with self.assertRaises(PolicyError):
            self.command("pwd", run_in_background=True)
        with self.assertRaises(PolicyError):
            self.command(self.first, run_in_background=True)
        with self.assertRaises(PolicyError):
            self.command(self.launch + " -Extra")

    def test_unrecognized_effects(self):
        for cmd in (self.first + "\nRemove-Item x", self.first.replace("'old',", "'.*',"),
                    self.second.replace("Select-Object", "Invoke-Expression"),
                    self.second.replace("$sp/test.ps1", "$sp/../test.ps1"),
                    self.first.replace("`n", "`x"), self.first.replace("`n", "$(pwd)"),
                    self.first.replace("new", "git reset"), self.first.replace("$d,", "$other,"),
                    self.first.replace("'test B'", "'$1'"), self.first + "\n#requires -Modules X"):
            with self.subTest(cmd=cmd), self.assertRaises(PolicyError):
                self.command(cmd)
        for mutation in ("#requires -Modules X\n" + self.driver, self.driver + "git reset",
                         self.driver + "Write-Output $(pwd)", self.driver.replace("@()", "@('-UpdateLedger')"),
                         self.driver.replace("-NoProfile", "-NoProfile -Command"),
                         self.driver.replace("Get-Command pwsh", "Get-Command other"),
                         self.driver.replace("$sp ($name", "$repo ($name"),
                         self.driver.replace("-err.txt", "-err.ps1"), self.driver.replace("-OutDir", "-Other"),
                         self.driver.replace("old7", "old51"), self.driver.replace("Invoke-Suite", "Other"),
                         self.driver.replace(str(self.root), str(self.pad)),
                         self.driver.replace(str(self.pad), str(self.root))):
            with self.subTest(mutation=mutation[-60:]), self.assertRaises(PolicyError):
                self.write(mutation)
            self.script.write_text(mutation)
            with self.assertRaises(PolicyError):
                self.command(self.launch)
            self.script.unlink()

    def test_untrusted_host_or_suite(self):
        self.hosts.side_effect = PolicyError("host")
        with self.assertRaisesRegex(PolicyError, "host"):
            self.command(self.first)
        self.hosts.side_effect = None
        self.head.side_effect = PolicyError("HEAD")
        with self.assertRaisesRegex(PolicyError, "HEAD"):
            self.command(self.first)

    def test_host_locations(self):
        programs = self.root.parent / "programs"
        for name, ok in (("PowerShell/7/pwsh.exe", True), ("PowerShell/7/pwsh.cmd", False),
                         ("WindowsApps/other/pwsh.exe", False), ("other/pwsh.exe", False)):
            binary = programs / name
            binary.parent.mkdir(parents=True, exist_ok=True)
            binary.touch()
            self.assertEqual(review_drivers._installed_pwsh(binary, programs), ok)
        local = self.root / "pwsh.exe"
        local.touch()
        self.assertFalse(review_drivers._installed_pwsh(local, programs))

    def test_scratchpad_readback_rule(self):
        self.ctx["trusted_directories"]["block_reads_outside_working_directories"] = True
        self.command(self.first)
        with self.assertRaisesRegex(PolicyError, "forbids"):
            self.command(self.second)
        self.script.write_text(self.driver)
        with self.assertRaisesRegex(PolicyError, "forbids"):
            self.command(self.launch)

    def test_output_and_session_guards(self):
        for name in ("new51", "new7", "new51-out.txt", "new7-err.txt"):
            path = self.pad / name
            path.touch()
            with self.subTest(name=name), self.assertRaisesRegex(PolicyError, "overwrite"):
                self.command(self.first)
            path.unlink()
        for rule in ("Read", "Write"):
            self.ctx["rules"] = {"ask": [rule]}
            with self.assertRaisesRegex(PolicyError, "deny rule"):
                self.command(self.first)
        self.ctx.pop("rules")
        self.ctx["_session"] = str(uuid4())
        with self.assertRaises(PolicyError):
            self.command(self.first)

    def test_same_effect_and_explicit_retry(self):
        messages = []
        self.ctx["refused_calls"] = ["a", "b"]
        for key, cmd in zip(self.ctx["refused_calls"], (self.first, self.second)):
            messages.extend([dict(role="assistant", content=[dict(type="tool_use", id=key, name="PowerShell",
                                                                  input={"command": cmd})]),
                             dict(role="user", content=[dict(type="tool_result", tool_use_id=key, is_error=True)])])
        with self.assertRaises(RepeatedAction):
            _refusals(messages, self.ctx, "PowerShell", {"command": self.first})
        corrected = self.first.replace("'test B'", "'test C'")
        with self.assertRaises(RepeatedAction):
            _refusals(messages, self.ctx, "PowerShell", {"command": corrected})
        messages.append(dict(role="user", content="Please retry the pair driver clone and run both test suites."))
        for cmd in self.first, self.second, corrected:
            self.assertEqual(_refusals(messages, self.ctx, "PowerShell", {"command": cmd}), ([], True))

    def test_recheck_and_standalone(self):
        def model(svc, proposal, cancel):
            yield None
            return "safe"

        req = dict(messages=[dict(role="user", content="Run both suites")])
        self.script.write_text(self.driver)
        call = ("test", "PowerShell", [json.dumps({"command": self.launch})])
        with patch("serve.api.safeguards._review", side_effect=model):
            review = _classify(None, req, self.ctx, {0: call}, "tool_use", threading.Event())
            next(review)
            self.script.write_text(self.driver.replace("old51", "other51"))
            with self.assertRaises(StopIteration) as done:
                next(review)
            self.assertIn("changed during review", done.exception.value["test"]["explanation"])
            batch = {0: call, 1: ("second", *call[1:])}
            with self.assertRaises(StopIteration) as done:
                next(_classify(None, req, self.ctx, batch, "tool_use", threading.Event()))
            self.assertIn("standalone", done.exception.value["test"]["explanation"])
