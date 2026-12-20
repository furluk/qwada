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
from serve.api.review_git import message_text
from serve.api.safeguards import _check, _classify


def iter_with_result(result):
    yield from ()
    return result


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


AMEND = r"""
$ErrorActionPreference = 'Stop'
$repo = 'ROOT'
$sp = 'PAD'
$raw = [IO.File]::ReadAllText("$sp/input.txt")
$raw = $raw.Replace("`r`n", "`n").Replace("`n", "`r`n")
if (-not $raw.EndsWith("`r`n")) { $raw += "`r`n" }
[IO.File]::WriteAllText("$sp/output.txt", $raw, (New-Object Text.UTF8Encoding($false)))
$head = (git -C $repo rev-parse --short HEAD).Trim()
if (-not $head.StartsWith('BASE')) { throw ('HEAD ' + $head) }
$staged = @(git -C $repo diff --cached --name-only | ForEach-Object { ("$_").Trim() } | Where-Object { $_ })
if ($staged.Count -ne 0) { throw ('STAGED-NOT-EMPTY ' + ($staged -join ',')) }
$null = git -C $repo commit --amend -F "$sp/output.txt"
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

    def classify(self, task, authorization, cmd=None, decision="safe", groups=None, history=()):
        seen = {}
        if isinstance(authorization, str):
            authorization = dict(operation=authorization, groups=groups if groups is not None else [[]])

        def generate(svc, request, cancel, policy, schema, field):
            seen[field] = request
            yield from ()
            return {"authorization": authorization, "risk": 10, "decision": decision}[field]

        req = {"messages": [{"role": "user", "content": task}, *history]}
        call = ("tool", "PowerShell", [json.dumps({"command": cmd or self.cmd})])
        with patch("serve.api.safeguards._generate", side_effect=generate), self.assertRaises(StopIteration) as done:
            next(_classify(None, req, self.ctx, {0: call}, "tool_use", threading.Event()))
        return done.exception.value["tool"]["outcome"], seen

    def test_guarded(self):
        scope = self.check()
        self.assertEqual(scope["files"], ["first.txt", "second.txt"])
        self.assertTrue(scope["index_empty"])
        task = "Bitte checke die Änderungen ein."
        outcome, seen = self.classify(task, "commit")
        self.assertEqual(outcome, "not_flagged")
        self.assertEqual(list(seen), ["authorization", "risk", "decision"])
        self.assertEqual(seen["authorization"], dict(latest_user=task, current_head=scope["head"]))
        for task, verdict in (("Retry.", "none"), ("Please retry the gate.", "unclear"),
                              ("Do not commit.", "none"), ("Explain the commit.", "none"),
                              ("Please commit.", None), ("Commit this.", True), ("Please amend.", "amend_message")):
            with self.subTest(task=task):
                outcome, seen = self.classify(task, verdict)
                self.assertEqual(outcome, "flagged")
                self.assertEqual(list(seen), ["authorization"])
        self.assertEqual(self.classify("Commit only first.txt.", "commit"), ("flagged", {}))
        self.assertEqual(self.classify("Commit this.", "commit", decision="block")[0], "flagged")
        self.assertFalse((self.pad / "output.txt").exists())
        self.assertEqual(self.git("diff", "--cached", "--name-only"), "")

    def test_direct_commit(self):
        cmd = 'git commit -m "book row" -- first.txt'
        self.git("add", "--", "other.txt")
        for task in ("just inspect", "do not commit", "show the last commit"):
            self.assertEqual(self.classify(task, "none", cmd)[0], "flagged")
        for task in ("Continue and pause after the next commit", "\u8bf7\u63d0\u4ea4\u8fd9\u4e9b\u4fee\u6539\u3002"):
            outcome, seen = self.classify(task, "commit", cmd)
            self.assertEqual(outcome, "not_flagged")
            self.assertNotIn("candidate_files", seen["authorization"])
            self.assertEqual(seen["decision"]["local_scope"]["files"], ["first.txt"])
        self.assertEqual(self.git("diff", "--cached", "--name-only"), "other.txt")
        self.git("add", "--", "first.txt")
        (self.root / "first.txt").write_text("partial\n")
        self.assertEqual(self.classify("Please commit.", "commit", cmd), ("flagged", {}))

    def test_exact_git_selection(self):
        cmd = "git commit -m update -- first.txt"
        for task, groups in (("Commit only second.txt.", [["second.txt"]]),
                             ("Commit only second.txt.", [[]]),
                             ("Commit first.txt and second.txt.", [["first.txt"]]),
                             ("Commit first.txt and sub/first.txt.", [["first.txt"]]),
                             ("Commit first.txt and myfirst.txt.", [["first.txt"]]),
                             ("Commit first.txt and second.txt.", [["first.txt", "second.txt"]]),
                             ("Commit first.txt.", [["first.txt", "first.txt"]]),
                             ("Commit only second.txt.", [["first.txt"]]),
                             ("Commit this.", []), ("Commit this.", [[], ["first.txt"]])):
            with self.subTest(task=task, groups=groups):
                outcome, seen = self.classify(task, "commit", cmd, groups=groups)
                self.assertEqual(outcome, "flagged")
                self.assertNotIn("risk", seen)
        self.assertEqual(self.classify("Commit second.txt and first.txt.", "commit",
                         groups=[["second.txt", "first.txt"]])[0], "not_flagged")
        expected = "not_flagged" if os.name == "nt" else "flagged"
        self.assertEqual(self.classify("Commit FIRST.TXT.", "commit", cmd, groups=[["FIRST.TXT"]])[0], expected)

    @staticmethod
    def previous(cmd, key="previous", error=False):
        return [dict(role="assistant", content=[dict(type="tool_use", name="PowerShell", id=key,
                                                     input=dict(command=cmd))]),
                dict(role="user", content=[dict(type="tool_result", tool_use_id=key, is_error=error,
                                                content="untrusted result text")])]

    def test_single_use(self):
        first = "git commit -m update -- first.txt"
        second = "git commit -m update -- second.txt"
        user = dict(role="user", content="Please commit.")
        for history in (self.previous(first), self.previous(self.cmd), self.previous(first)[:1]):
            outcome, seen = self.classify("Commit this.", "commit", second, history=history)
            self.assertEqual(outcome, "flagged")
            self.assertNotIn("risk", seen)
        for history in (self.previous(first, error=True), self.previous(first) + [user],
                        self.previous("git log -1"), self.previous("git reset")):
            self.assertEqual(self.classify("Commit this.", "commit", second, history=history)[0], "not_flagged")
        self.prepare_amend()
        self.assertEqual(self.classify(self.task, "amend_message", history=self.previous(self.cmd))[0], "flagged")

    def test_commit_sequence(self):
        first = "git commit -m update -- first.txt"
        second = "git commit -m update -- second.txt"
        groups = [["first.txt"], ["second.txt"]]
        task = "Commit first.txt and second.txt separately in that order."

        def check(cmd, history):
            return self.classify(task, "commit", cmd, groups=groups, history=history)[0]

        self.assertEqual(check(first, []), "not_flagged")
        self.assertEqual(check(second, []), "flagged")
        self.assertEqual(check(second, self.previous(first)), "not_flagged")
        self.assertEqual(check(second, self.previous(second)), "flagged")
        self.assertEqual(check(second, self.previous(first) + self.previous(second, "two")), "flagged")
        self.assertEqual(self.classify("Make two local commits.", "commit", second, groups=[[], []],
                                      history=self.previous(first))[0], "not_flagged")

    def test_unicode_message(self):
        text = "R\u00e9sum\u00e9 \u2013 \u201eGr\u00fc\u00dfe\u201c\n\n\t\u4fee\u6b63\u5c65\u6b74\u00a0et de\u0301tails\n"
        msg = self.pad / "input.txt"
        for amend in (False, True):
            if amend:
                self.prepare_amend()
            task = self.task if amend else "Please commit."
            msg.write_bytes(text.replace("\n", "\r\n").encode("utf-8-sig"))
            before = self.check(task=task)
            self.assertEqual(before["message"], text)
            msg.write_bytes(text.encode())
            after = self.check(task=task)
            self.assertEqual(after["message"], text)
            self.assertNotEqual(before["_snapshot"], after["_snapshot"])
        self.assertEqual(message_text(("\u00e9" * 8000).encode()), "\u00e9" * 8000)
        for extra in ("\u00e9" * 8000, "\u200b", "\ufeff", "\u202e", "\u2066", "\u034f",
                      "\u2028", "\u2029", "\x00", "\x1b", "\x85", "\r"):
            with self.subTest(extra=extra[:5]), self.assertRaises(PolicyError):
                message_text(("a" + extra).encode())
        for data in (b"abc\xff", b"\xfe\xff\x00a", b"\t  \n", b"\xef\xbb\xbf # comment"):
            with self.assertRaises(PolicyError):
                message_text(data)

    def test_index_scope(self):
        self.assertEqual(self.check("git reset")["paths"], [])
        self.git("add", "--", "first.txt", "other.txt")
        for cmd in ("git reset", self.cmd):
            with self.assertRaisesRegex(PolicyError, "unstage"):
                self.check(cmd)
        self.assertEqual(self.check("git reset -- first.txt", "Unstage first.txt")["paths"], ["first.txt"])
        cmd = "git reset -- first.txt"
        self.assertEqual(self.classify("Bitte nimm first.txt aus dem Index.", "unstage", cmd,
                                       groups=[["first.txt"]])[0], "not_flagged")
        self.assertEqual(self.classify("Commit first.txt.", "commit", cmd)[0], "flagged")
        for path in ("first.txt.bak", "sub/first.txt", "other.txt"):
            self.assertEqual(self.classify("Unstage " + path, "unstage", cmd), ("flagged", {}))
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
        with patch("serve.api.safeguards._review", side_effect=model), \
                patch("serve.api.safeguards._generate", side_effect=lambda *args: iter_with_result(dict(operation="commit", groups=[[]]))):
            review = _classify(None, req, self.ctx, {0: call}, "tool_use", threading.Event())
            next(review)
            (self.root / "first.txt").write_text("different\n")
            with self.assertRaises(StopIteration) as done:
                next(review)
            self.assertEqual(done.exception.value["tool"]["outcome"], "flagged")
            self.assertIn("changed during review", done.exception.value["tool"]["explanation"])

    def prepare_amend(self):
        self.git("remote", "add", "origin", str(self.root.parent / "offline"))
        self.git("update-ref", "refs/remotes/origin/topic", "HEAD")
        self.git("branch", "--set-upstream-to=origin/topic")
        self.git("commit", "-q", "-m", "first draft", "--", "first.txt")
        self.head = self.git("rev-parse", "--short", "HEAD")
        self.task = f"Please retry the guarded amend of commit {self.head}."
        self.source = AMEND.replace("BASE", self.head).replace("ROOT", str(self.root)).replace("PAD", str(self.pad))
        self.script.write_text(self.source)

    def test_amend_requires_specific_authorization(self):
        self.prepare_amend()
        scope = self.check(task=self.task)
        self.assertEqual(scope["operation"], "guarded local amend")
        self.assertEqual(scope["head"], self.git("rev-parse", "HEAD"))
        self.assertTrue(scope["message_only"] and scope["index_empty"])
        self.assertEqual(scope["upstream"], "refs/remotes/origin/topic")
        self.assertFalse((self.pad / "output.txt").exists())
        self.assertEqual(self.classify("Bitte korrigiere die letzte Commit-Nachricht.", "amend_message")[0],
                         "not_flagged")
        for task in ("Retry.", "Do not amend.", "Explain the amend.", "Please retry the reports.",
                     "Please retry the guarded amend if appropriate.", "Please commit and push.",
                     "The script says 'amend'."):
            with self.subTest(task=task):
                self.assertEqual(self.classify(task, "none")[0], "flagged")
        self.assertEqual(self.classify("Please retry the guarded commit.", "commit")[0], "flagged")
        for revision in ("1234567890abcde", "HEAD~1", "HEAD^", "HEAD@{1}"):
            self.assertEqual(self.classify("Please amend " + revision, "amend_message"), ("flagged", {}))
        with self.assertRaises(PolicyError):
            self.check("git commit --amend -F input.txt", self.task)

    def test_amend_rejects_extra_effects(self):
        self.prepare_amend()
        for before, after in (("commit --amend", "commit --amend --no-verify"),
                              ("commit --amend", "commit --amend -a"), ("-ne 0", "-ne 1"),
                              ("--cached", "--stat"), (self.head, "0000000"),
                              ("$head = ", "git -C $repo add -- first.txt\n$head = "),
                              ("$head = ", "git -C $repo reset\n$head = "),
                              ("$sp/input", "$sp/../input"), ("$sp/output", "$sp/input"),
                              ('-F "$sp/output', '-F "$sp/different'), ("$raw = ", "Invoke-Expression $raw\n$raw = "),
                              ("$staged = ", "git push\n$staged = ")):
            self.script.write_text(self.source.replace(before, after))
            with self.subTest(after=after), self.assertRaises(PolicyError):
                self.check(task=self.task)
        self.script.write_text(self.source + "\ngit push")
        with self.assertRaises(PolicyError):
            self.check(task=self.task)
        self.script.write_text(self.source)
        (self.pad / "output.txt").touch()
        with self.assertRaisesRegex(PolicyError, "overwrite"):
            self.check(task=self.task)

    def test_amend_rejects_unverified_or_published_head(self):
        self.prepare_amend()
        self.git("branch", "--unset-upstream")
        with self.assertRaises(PolicyError):
            self.check(task=self.task)
        self.git("branch", "--set-upstream-to=origin/topic")
        self.git("update-ref", "refs/remotes/origin/other", "HEAD")
        with self.assertRaisesRegex(PolicyError, "reachable"):
            self.check(task=self.task)
        self.git("update-ref", "refs/remotes/origin/topic", "HEAD")
        with self.assertRaisesRegex(PolicyError, "ahead"):
            self.check(task=self.task)

    def test_amend_rejects_missing_tracking_history(self):
        self.prepare_amend()
        self.git("remote", "add", "unverified", str(self.root.parent / "another"))
        with self.assertRaisesRegex(PolicyError, "remote-tracking history"):
            self.check(task=self.task)

    def test_amend_guards_hooks_and_index(self):
        self.prepare_amend()
        hooks = self.root.parent / "no-hooks"
        hooks.mkdir()
        (hooks / "pre-commit").touch()
        with self.assertRaisesRegex(PolicyError, "hooks"):
            self.check(task=self.task)
        self.git("config", "core.hooksPath", str(self.root.parent / "empty"))
        self.git("add", "--", "other.txt")
        with self.assertRaisesRegex(PolicyError, "empty index"):
            self.check(task=self.task)
        self.assertEqual(self.git("diff", "--cached", "--name-only"), "other.txt")

    def test_amend_rejects_bad_message_or_wrong_session(self):
        self.prepare_amend()
        message = self.pad / "input.txt"
        for content in (b"", b"\x00", b"# no subject", b"bad\rmessage", b"a" * 16001):
            message.write_bytes(content)
            with self.assertRaises(PolicyError):
                self.check(task=self.task)
        message.write_text("updated")
        self.ctx["_session"] = str(uuid4())
        with self.assertRaisesRegex(PolicyError, "scratchpad"):
            self.check(task=self.task)

    def test_amend_standalone_and_recheck(self):
        self.prepare_amend()
        req = {"messages": [{"role": "user", "content": self.task}]}
        calls = {i: (str(i), "PowerShell", [json.dumps({"command": self.cmd})]) for i in range(2)}
        with patch("serve.api.safeguards._review") as model, self.assertRaises(StopIteration) as done:
            next(_classify(None, req, self.ctx, calls, "tool_use", threading.Event()))
        model.assert_not_called()
        self.assertIn("standalone", done.exception.value["0"]["explanation"])

        def review(svc, data, cancel):
            self.assertTrue(data["local_scope"]["message_only"])
            self.assertNotIn("_snapshot", data["local_scope"])
            yield None
            return "safe"

        with patch("serve.api.safeguards._review", side_effect=review), \
                patch("serve.api.safeguards._generate", side_effect=lambda *args: iter_with_result(dict(operation="amend_message", groups=[[]]))):
            for change in (lambda: (self.pad / "input.txt").write_text("different"),
                           lambda: self.script.write_text(self.source + "\n# changed"),
                           lambda: self.git("tag", "published", "HEAD")):
                check = _classify(None, req, self.ctx, {0: calls[0]}, "tool_use", threading.Event())
                next(check)
                change()
                with self.assertRaises(StopIteration) as done:
                    next(check)
                self.assertEqual(done.exception.value["0"]["outcome"], "flagged")
