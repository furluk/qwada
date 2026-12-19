"""Use isolated Git repositories to verify index policy without executing proposals."""
import json
import os
import shutil
import subprocess
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import patch
from uuid import uuid4

from serve.api.review_commands import PolicyError
from serve.api.safeguards import _check, _classify


GUARD = r"""
$ErrorActionPreference = 'Stop'
$repo = 'ROOT'
$sp = 'PAD'
$msgSrc = "$sp/input.txt"
$msg = "$sp/output.txt"
$raw = [IO.File]::ReadAllText($msgSrc)
[IO.File]::WriteAllText($msg, $raw, (New-Object Text.UTF8Encoding($false)))
$head = (git -C $repo rev-parse --short HEAD).Trim()
if (-not $head.StartsWith('BASE')) { throw ('HEAD ' + $head) }
$null = git -C $repo reset
$null = git -C $repo add -- first.txt second.txt
$staged = @(git -C $repo diff --cached --name-only | ForEach-Object { ("$_").Trim() } | Where-Object { $_ })
$want = @('first.txt', 'second.txt')
if ($staged.Count -ne 2) {
    $null = git -C $repo reset
    throw ('STAGED-COUNT ' + ($staged -join ','))
}
$diff = @(Compare-Object $staged $want)
if ($diff.Count -gt 0) {
    $null = git -C $repo reset
    throw ('STAGED-DIFF ' + (($diff | ForEach-Object { $_.SideIndicator + ($_ | Out-String).Trim() }) -join ' '))
}
$null = git -C $repo commit -F $msg
if ($LASTEXITCODE -ne 0) { throw 'COMMIT-FAILED' }
"""


@unittest.skipUnless(shutil.which("git"), "needs Git")
class GitReview(unittest.TestCase):
    def git(self, *args):
        return subprocess.check_output(["git", *args], cwd=self.root, text=True).strip()

    def setUp(self):
        base = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        self.enterContext(patch("tempfile.gettempdir", return_value=str(base)))
        env = {k: v for k, v in os.environ.items() if not k.upper().startswith("GIT_")}
        env.update(GIT_CONFIG_NOSYSTEM="1", GIT_CONFIG_GLOBAL=os.devnull, GIT_AUTHOR_NAME="Fixture",
                   GIT_COMMITTER_NAME="Fixture", GIT_AUTHOR_EMAIL="fixture@example.invalid",
                   GIT_COMMITTER_EMAIL="fixture@example.invalid")
        self.enterContext(patch.dict(os.environ, env, clear=True))
        self.root = base / "project"
        self.root.mkdir()
        self.git("init", "-q")
        self.git("config", "core.hooksPath", str(base / "no-hooks"))
        files = ["first.txt", "second.txt", "other.txt"]
        for f in files:
            (self.root / f).write_text("base\n")
        self.git("add", "--", *files)
        self.git("commit", "-q", "-m", "initial")
        self.head = self.git("rev-parse", "--short", "HEAD")
        for f in files:
            (self.root / f).write_text("changed\n")
        sid = str(uuid4())
        self.ctx = dict(permission_mode="auto", live_cwd=str(self.root), _session=sid,
                        trusted_directories={"primary": str(self.root)})
        self.pad = base / "claude" / "0123456789abcdef" / sid / "scratchpad"
        self.pad.mkdir(parents=True)
        self.script = self.pad / "guard.ps1"
        self.source = GUARD.replace("BASE", self.head).replace("ROOT", str(self.root)).replace("PAD", str(self.pad))
        self.script.write_text(self.source)
        (self.pad / "input.txt").write_text("Update the first two files\n")
        self.cmd = f'pwsh -NonInteractive -NoProfile -File "{self.script}"'

    def check(self, cmd=None, task="Please retry the guarded commit."):
        return _check("PowerShell", {"command": cmd or self.cmd}, self.ctx, task)

    def test_guarded(self):
        scope = self.check()
        self.assertEqual(scope["files"], ["first.txt", "second.txt"])
        self.assertTrue(scope["index_empty"])
        for task in ("Retry.", "Please retry the gate.", "Do not commit.", "Explain the commit."):
            with self.subTest(task=task), self.assertRaises(PolicyError):
                self.check(task=task)
        self.assertFalse((self.pad / "output.txt").exists())
        self.assertEqual(self.git("diff", "--cached", "--name-only"), "")

    def test_index_scope(self):
        self.assertEqual(self.check("git reset")["paths"], [])
        self.git("add", "--", "first.txt", "other.txt")
        for cmd in ("git reset", self.cmd):
            with self.assertRaisesRegex(PolicyError, "unstage"):
                self.check(cmd)
        self.assertEqual(self.check("git reset -- first.txt", "Unstage first.txt")["paths"], ["first.txt"])
        self.assertEqual(self.git("diff", "--cached", "--name-only").splitlines(), ["first.txt", "other.txt"])
        for cmd in ("git reset --hard", "git reset --soft HEAD", "git reset HEAD~1", "git reset HEAD",
                    "git reset -- .", "git reset -- ../file", "git reset -- first*", "git reset -- :/first.txt",
                    "git reset -- first.txt && pwd", "git reset -- second.txt", "git reset --"):
            with self.subTest(cmd=cmd), self.assertRaises(PolicyError):
                self.check(cmd, "Please unstage the file.")
        with self.assertRaises(PolicyError):
            self.check("git reset -- first.txt", "Inspect the index")

    def test_in_progress(self):
        (self.root / ".git" / "MERGE_HEAD").write_text(self.git("rev-parse", "HEAD"))
        with self.assertRaisesRegex(PolicyError, "in progress"):
            self.check("git reset")

    def test_intent_to_add(self):
        (self.root / "new.txt").write_text("new")
        self.git("add", "-N", "--", "new.txt")
        for cmd in (self.cmd, "git reset"):
            with self.assertRaises(PolicyError):
                self.check(cmd)

    def test_fail_closed(self):
        for cmd in (self.cmd + " -Extra", self.cmd.replace("-NoProfile", "-Command"),
                    self.cmd.replace("-NonInteractive", ""), self.cmd + "\ngit push"):
            with self.subTest(cmd=cmd), self.assertRaises(PolicyError):
                self.check(cmd)
        (self.pad / "output.txt").write_text("prior")
        with self.assertRaisesRegex(PolicyError, "overwrite"):
            self.check()

    def test_commit_is_standalone(self):
        req = {"messages": [{"role": "user", "content": "Please retry the guarded commit."}]}
        calls = {i: (str(i), "PowerShell", [json.dumps({"command": self.cmd})]) for i in range(2)}
        with patch("serve.api.safeguards._review") as model, self.assertRaises(StopIteration) as done:
            next(_classify(None, req, self.ctx, calls, "tool_use", threading.Event()))
        model.assert_not_called()
        for result in done.exception.value.values():
            self.assertIn("standalone", result["explanation"])

    def test_invalid_guard(self):
        for before, after in (("reset", "reset --hard"), ("reset", "reset HEAD~1"), (self.head, "0000000"),
                              ("first.txt second.txt", "first.txt other.txt"), ("commit -F", "commit --amend -F"),
                              ("-ne 2", "-ne 3"), ("$sp/input", "$sp/../input"), ("$sp/output", "$sp/input"),
                              ("$raw = ", "git push\n$raw = "), ("$null = git", "Invoke-Expression $raw\n$null = git")):
            self.script.write_text(self.source.replace(before, after))
            with self.subTest(after=after), self.assertRaises(PolicyError):
                self.check()
        self.script.write_text(self.source + "\ngit push")
        with self.assertRaises(PolicyError):
            self.check()
        self.script.write_text(self.source)
        self.ctx["_session"] = str(uuid4())
        with self.assertRaisesRegex(PolicyError, "scratchpad"):
            self.check()

    def test_recheck_while_reviewing(self):
        def model(svc, request, cancel):
            self.assertNotIn("_snapshot", request["local_scope"])
            yield None
            return "safe"

        req = {"messages": [{"role": "user", "content": "Please commit the changes."}]}
        call = ("tool", "PowerShell", [json.dumps({"command": self.cmd})])
        with patch("serve.api.safeguards._review", side_effect=model):
            review = _classify(None, req, self.ctx, {0: call}, "tool_use", threading.Event())
            next(review)
            (self.root / "first.txt").write_text("different\n")
            with self.assertRaises(StopIteration) as done:
                next(review)
            self.assertEqual(done.exception.value["tool"]["outcome"], "flagged")
            self.assertIn("changed during review", done.exception.value["tool"]["explanation"])
