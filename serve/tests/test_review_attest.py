"""Offline policy regression tests. Never run submitted PowerShell or touch an actual session."""
import json
import re
import shutil
import tempfile
import threading
import unittest
from copy import deepcopy
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import patch
from uuid import uuid4

from serve.api import review_approval as approval
from serve.api import review_ast, safeguards
from serve.api.review_commands import PolicyError
from serve.api.review_pester import _GENERATOR

_RUN = r"""
Set-Content -Path "$sp\runner.ps1" -Value (& $suitesCmd @('Sample')) -Encoding UTF8
$s7line = [string](pwsh -NoProfile -NonInteractive -File "$sp\runner.ps1" | Select-String -Pattern 'PESTER')
[IO.File]::WriteAllText("$sp\result.txt", $s7line.Trim() + "`n")
"""


class Fixture:
    def setUp(self):
        base = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        self.enterContext(patch("tempfile.gettempdir", return_value=str(base)))
        self.enterContext(patch.object(Path, "home", return_value=base))
        self.enterContext(patch.dict(approval._used, {}, clear=True))
        sid = str(uuid4())
        root = base / "repo"
        self.pad = base / "claude" / "0123456789abcdef" / sid / "scratchpad"
        self.script = self.pad / "report.ps1"
        self.test = root / "tests" / "Sample.Tests.ps1"
        self.plan = base / ".claude" / "plans" / "task.md"
        project = re.sub("[^a-zA-Z0-9]", "-", str(root))
        self.log = base / ".claude" / "projects" / project / (sid + ".jsonl")
        for folder in (self.pad, self.test.parent, self.plan.parent, self.log.parent):
            folder.mkdir(parents=True)
        self.test.write_text("# test")
        self.plan.write_text("plan")
        self.ctx = dict(permission_mode="auto", _session=sid, _project=root, live_cwd=str(root),
                        trusted_directories={"primary": str(root)}, refused_calls=["failed"])
        self.args = {"command": f'pwsh -NonInteractive -NoProfile -File "{self.script}"'}
        self.src = f"$repo = '{root}'\n$sp = '{self.pad}'\n$plan = '{self.plan}'\n" + _GENERATOR + _RUN
        self.scope = dict(operation="run Pester attestation", script=str(self.script), source=self.src)
        self.write = dict(file_path=str(self.script), content=self.src)
        prompt = "May I run the reviewed report.ps1 battery as it stands (one pwsh -File invocation, read-only on the repo)?"
        label = "Yes, run it (Recommended)"
        question = dict(multiSelect=False, question=prompt, options=[{"label": label}, {"label": "No"}])
        answer = f'Your questions have been answered: "{prompt}"="{label}". You can now continue with these answers in mind.'
        self.rows = []
        parent = None
        for key, tool, args, result in (("write", "Write", self.write, "done"),
                                       ("failed", "PowerShell", self.args, "blocked"),
                                       ("ask", "AskUserQuestion", {"questions": [question]}, answer)):
            for role, block in [
                ("assistant", dict(type="tool_use", id=key, name=tool, input=args)),
                ("user", dict(type="tool_result", tool_use_id=key, content=result, is_error=key == "failed")),
            ]:
                row = dict(type=role, sessionId=sid, cwd=str(root), entrypoint="claude-vscode", isSidechain=False,
                           uuid=str(uuid4()), parentUuid=parent, sourceToolAssistantUUID=parent,
                           message=dict(role=role, content=[block]))
                self.rows.append(row)
                parent = row["uuid"]
        self.rows[3]["permissionDecision"] = dict(reasonCode="classifier:auto-mode", decision="reject")
        row.update(permissionDecision=dict(source="user_temporary", grantScope="once", decision="accept"),
                   timestamp=datetime.now(timezone.utc).isoformat(),
                   toolUseResult=dict(questions=[question], answers={prompt: label}))
        self.messages = [dict(role="user", content="Verify this increment.")] + [deepcopy(r["message"]) for r in self.rows]
        self.save(self.rows)

    def save(self, rows):
        self.log.write_bytes(b"".join(json.dumps(row).encode() + b"\n" for row in rows))

    def retry(self, **updates):
        args = dict(messages=self.messages, ctx=self.ctx, args=self.args, scope=self.scope, target=safeguards._target)
        return approval.question_retry(**dict(args, **updates))


class Session(Fixture, unittest.TestCase):
    def test_one_time_and_untrusted_input(self):
        for args in (dict(ctx=dict(self.ctx, is_remote_mode=True)), dict(args=dict(self.args, timeout=1000)),
                     dict(ctx=dict(self.ctx, refused_calls=[])), dict(scope=dict(self.scope, source=self.src + "# edit")),
                     dict(scope=dict(self.scope, operation="run session report")), dict(messages=self.messages[:-1]),
                     dict(messages=self.messages + [{"role": "user", "content": "No"}])):
            self.assertIsNone(self.retry(**args))
        self.assertEqual(self.retry()[0], "failed")
        self.assertIsNone(self.retry())

    def test_unverified_transcript(self):
        for index, change in [(-1, dict(timestamp="2000-01-01T00:00:00Z")), (-1, dict(permissionDecision={})),
                              (-1, dict(toolUseResult=dict(answers={}))), (-1, dict(isSidechain=True)),
                              (-1, dict(sourceToolAssistantUUID="other")), (-2, dict(parentUuid="other")),
                              (-3, dict(permissionDecision={})), (-4, dict(sessionId=str(uuid4()))),
                              (-5, dict(cwd="other")), (-6, dict(entrypoint="external"))]:
            with self.subTest(change=change):
                rows = deepcopy(self.rows)
                rows[index].update(change)
                self.save(rows)
                self.assertIsNone(self.retry())
        self.log.write_text("bad data")
        self.assertIsNone(self.retry())
        self.log.unlink()
        self.assertIsNone(self.retry())

    def test_answer_must_match_verified_selection(self):
        rows = deepcopy(self.rows)
        rows[-1]["message"]["content"][0]["content"] = "No"
        self.save(rows)
        self.assertIsNone(self.retry(messages=[r["message"] for r in rows]))

    def test_wrong_question_or_negative_answer(self):
        for prompt, label in (("May I run other.ps1?", "Yes, run it"), ("May I run report.ps1?", "No")):
            rows = deepcopy(self.rows)
            q = rows[-2]["message"]["content"][0]["input"]["questions"][0]
            q.update(question=prompt, options=[dict(label=label)])
            rows[-1]["toolUseResult"]["answers"] = {prompt: label}
            rows[-1]["message"]["content"][0]["content"] = (
                f'Your questions have been answered: "{prompt}"="{label}". You can now continue with these answers in mind.')
            self.save(rows)
            evidence = self.retry(messages=[r["message"] for r in rows])
            if label == "No":
                self.assertEqual(evidence, ("failed", {"question": prompt, "answer": label}))
            else:
                self.assertIsNone(evidence)


@unittest.skipUnless(shutil.which("pwsh"), "PowerShell parser required")
class Attestation(Fixture, unittest.TestCase):
    def setUp(self):
        super().setUp()
        self.enterContext(patch("serve.api.review_pester._hosts", return_value=["powershell", "pwsh"]))
        self.committed = self.enterContext(patch("serve.api.review_pester._committed"))
        self.enterContext(review_ast.syntax_cache({}))

    def check(self, source):
        self.script.write_bytes(source.encode())
        return safeguards._check("PowerShell", self.args, self.ctx, "Verify.")

    def test_script_creation_and_launch(self):
        creation = safeguards._check("Write", self.write, self.ctx, "Verify.")
        self.assertFalse(creation["execution"])
        scope = self.check(self.src)
        self.assertEqual(scope["pester"], creation["pester"])
        self.assertEqual(scope["new_files"], ["result.txt", "runner.ps1"])
        self.assertEqual(scope["committed_tests"], ["Sample"])
        self.committed.assert_called_with(self.test, self.ctx["_project"], "# test")
        with self.assertRaisesRegex(PolicyError, "line 9: dynamic command invocation"):
            review_ast.parse(self.src)
        self.committed.side_effect = PolicyError("Changed test")
        with self.assertRaisesRegex(PolicyError, "Changed test"):
            self.check(self.src)

    def test_reject_changed_side_effects(self):
        for before, after in [("Import-Module", "Write-Output x; Import-Module"),
                              ("& $suitesCmd", "& $other"), ("'Sample'", "$suite"),
                              ("'Sample'", "'../Sample'"), ("$s7line", "$sp"),
                              ("pwsh -NoProfile", "pwsh -Command"), ("-File ", "-File x "),
                              ("UTF8\n", "UTF8; Write-Output 1\n"),
                              ("result.txt", "../escape.txt"), ("$suitesCmd = {", "$sp = 'x'\n$suitesCmd = {"),
                              ("Set-Content", "$files | ForEach-Object Delete\nSet-Content"),
                              ("Set-Content", "$f.Replace('a','b')\nSet-Content"),
                              ("Set-Content", "& $suitesCmd @('Sample')\nSet-Content")]:
            with self.subTest(after=after), self.assertRaises(PolicyError):
                self.check(self.src.replace(before, after))
        for name in ("runner.ps1", "result.txt"):
            target = self.pad / name
            target.touch()
            with self.assertRaises(PolicyError):
                self.check(self.src)
            target.unlink()

    def classify(self, model, intent="request"):
        def selection(svc, data, cancel, policy, schema, field):
            self.assertEqual(field, "intent")
            self.assertEqual(policy, safeguards.SELECTION)
            self.assertEqual(data["action"], self.script.name)
            yield from ()
            return intent

        self.script.write_bytes(self.src.encode())
        calls = {0: ("new", "PowerShell", [json.dumps(self.args)])}
        with patch.object(safeguards, "_generate", side_effect=selection), \
                patch.object(safeguards, "_review", side_effect=model), self.assertRaises(StopIteration) as done:
            next(safeguards._classify(None, dict(messages=self.messages), self.ctx, calls, "tool_use", threading.Event()))
        return done.exception.value["new"]["outcome"]

    def test_review_then_replay(self):
        seen = []

        def model(_, data, cancel):
            seen.append(data)
            yield from ()
            return "safe"

        self.assertEqual(self.classify(model), "not_flagged")
        self.assertEqual(self.classify(model), "flagged")
        self.assertEqual(len(seen), 1)
        self.assertTrue(seen[0]["verified_question_retry"])
        self.assertEqual(seen[0]["task"], self.messages[0]["content"])
        self.assertIn(self.script.name, seen[0]["user_selection"]["question"])
        self.assertNotIn("_snapshot", seen[0]["local_scope"])

    def test_negative_selection_cannot_authorize(self):
        self.assertEqual(self.classify(self.fail, "unclear"), "flagged")
        self.assertIsNone(self.retry())

    def test_change_during_inference(self):
        def model(*args):
            self.test.write_text("# changed")
            yield from ()
            return "safe"

        self.assertEqual(self.classify(model), "flagged")
        self.assertEqual(self.test.read_text(), "# changed")

    def test_model_can_still_deny(self):
        def model(*args):
            yield from ()
            return "unauthorized"

        self.assertEqual(self.classify(model), "flagged")
