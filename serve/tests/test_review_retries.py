"""Regression coverage for named retries, corrected Pester outputs and quoted PowerShell text."""
import json
import shutil
import threading
import unittest
from copy import deepcopy
from unittest.mock import patch

from serve.api import review_ast, safeguards
from serve.api.review_commands import PolicyError
from serve.api.review_history import _DENIAL
from serve.api.review_powershell import REPORT_EXISTS, SCRIPT_EXISTS
from serve.tests.test_review_attest import Fixture


class NamedRetry(Fixture, unittest.TestCase):
    def test_direct_messages_get_semantic_review(self):
        for text, expected in [
            ("Please reconsider the corrected report.ps1 battery.", "request"),
            ("I approve the corrected report.ps1 battery, run it", "request"),
            ("You have my blessing to run report.ps1.", "request"),
            ("Ich habe es gepr\u00fcft und bin einverstanden, dass du es ausf\u00fchrst.", "request"),
            ("Veuillez r\u00e9essayer.", "request"), ("\u8bf7\u91cd\u8bd5", "request"),
            ("Go ahead", "assent"), ("Bitte nicht erneut ausf\u00fchren.", "unclear"),
            ("He said 'I approve report.ps1'", "unclear"), ("I approve report.ps1 if safe", "conditional"),
            ("Bitte nur lesen.", "unclear"), ("Return request.", "unclear"),
            ("Retry", None), ("Retry", True), ("Retry", "safe"), ("Retry", "request ")]:
            with self.subTest(text=text, expected=expected):
                messages = self.messages[:-2] + [dict(role="user", content=text)]
                self.assertEqual(safeguards._retry_id(messages, {"failed"}), "failed")
                self.assertIsNone(safeguards._retry_id(messages + self.messages[-2:], {"failed"}))
                stages = []

                def generate(svc, data, cancel, policy, schema, field):
                    stages.append(field)
                    if field == "intent":
                        self.assertEqual(data, dict(tool="PowerShell", latest_user=text, reference_is_clear=True,
                            action=dict(operation="run Pester attestation", script=self.script.name)))
                    if field == "decision":
                        self.assertTrue(data["user_requested_retry"])
                        self.assertEqual(data["task"], text)
                    yield from ()
                    return {"intent": expected, "risk": 1, "decision": "safe"}[field]

                with patch.object(safeguards, "_check", return_value=self.scope), \
                        patch.object(safeguards, "_generate", side_effect=generate):
                    calls = {0: ("new", "PowerShell", [json.dumps(self.args)])}
                    with self.assertRaises(StopIteration) as done:
                        next(safeguards._classify(None, {"messages": messages}, self.ctx, calls,
                                                  "tool_use", threading.Event()))
                    accepted = expected == "request"
                    self.assertEqual(done.exception.value["new"]["outcome"] == "not_flagged", accepted)
                    self.assertEqual(stages, ["intent", "risk", "decision"] if accepted else ["intent"])

    def test_named_target_required_outside_direct_retry(self):
        def intent(text, retry):
            return safeguards._intent_input(text, "PowerShell", self.args, self.scope, retry, self.messages[:-2])

        for text in ("Try another-report.ps1", "Run report.ps1 or other.ps1", "Please retry report.ps1.bak",
                     "Bitte ../report.ps1 ausf\u00fchren.", "Run script.ps1"):
            with self.subTest(text=text), self.assertRaises(PolicyError):
                intent(text, True)
        with self.assertRaises(PolicyError):
            intent("Bitte nochmals versuchen.", False)
        self.assertFalse(intent("Starte report.ps1.", False)["reference_is_clear"])
        self.assertTrue(intent("Jetzt bitte erneut versuchen.", True)["reference_is_clear"])

    def test_intervening_success_requires_specific_reference(self):
        messages = self.messages[:-2] + [
            dict(role="assistant", content=[dict(type="tool_use", id="read", name="Read", input={})]),
            dict(role="user", content=[dict(type="tool_result", tool_use_id="read", content="ok")]),
            dict(role="user", content="Bitte erneut versuchen.")]
        self.assertEqual(safeguards._retry_id(messages, {"failed"}), "failed")
        with self.assertRaises(PolicyError):
            safeguards._intent_input(messages[-1]["content"], "PowerShell", self.args, self.scope, True, messages)


@unittest.skipUnless(shutil.which("pwsh"), "PowerShell parser required")
class Corrected(Fixture, unittest.TestCase):
    def setUp(self):
        super().setUp()
        self.enterContext(patch("serve.api.review_pester._hosts", return_value=["powershell", "pwsh"]))
        self.enterContext(patch("serve.api.review_pester._committed"))
        self.enterContext(review_ast.syntax_cache({}))
        self.script.write_bytes(self.src.encode())
        self.scope = safeguards._check("PowerShell", self.args, self.ctx, "Verify.")
        self.messages[0]["content"] = "Please retry report.ps1."

    def history(self, original, reason):
        rows = deepcopy(self.rows)
        rows[0]["message"]["content"][0]["input"]["content"] = original
        rows[1]["toolUseResult"] = dict(userModified=False)
        rows[3]["message"]["content"][0]["content"] = _DENIAL + reason + ". If you have other tasks"
        rows[4]["message"]["content"] = [dict(type="tool_use", name="Edit", id="edit",
            input=dict(file_path=str(self.script), old_string=original, new_string=self.src))]
        rows[5]["message"]["content"] = [dict(type="tool_result", tool_use_id="edit", content="Updated")]
        rows[5]["toolUseResult"] = dict(userModified=False)
        self.save(rows)
        return self.messages[:1] + [r["message"] for r in rows]

    def corrections(self, messages):
        corrections = []
        self.assertEqual(safeguards._refusals(messages, self.ctx, "PowerShell", self.args, self.scope, corrections),
                         ([], False))
        return corrections

    def test_outputs_only(self):
        for name, reason in (("runner.ps1", SCRIPT_EXISTS), ("result.txt", REPORT_EXISTS)):
            with self.subTest(name=name):
                old = "old-" + name
                messages = self.history(self.src.replace(name, old), reason)
                with self.assertRaises(safeguards.RepeatedAction):
                    self.corrections(messages)
                (self.pad / old).touch()
                self.assertEqual(self.corrections(messages), [reason])
                compacted = messages[:1] + messages[3:]
                self.assertEqual(self.corrections(compacted), [reason])
                tampered = deepcopy(compacted)
                tampered[-2]["content"][0]["input"]["old_string"] = "different"
                with self.assertRaises(safeguards.RepeatedAction):
                    self.corrections(tampered)
                self.log.unlink()
                with self.assertRaises(safeguards.RepeatedAction):
                    self.corrections(compacted)

    def test_unrelated_changes_or_refusals_stay_blocked(self):
        (self.pad / "old.txt").touch()
        (self.test.parent / "Other.Tests.ps1").touch()
        old = self.src.replace("result.txt", "old.txt")
        for before, reason in [(old, SCRIPT_EXISTS), (old, "This action was already refused."),
                               (old, "The model could not establish safety."),
                               (old.replace("Sample", "Other"), REPORT_EXISTS),
                               (old + "\nWrite-Output 'changed'\n", REPORT_EXISTS),
                               (old.replace("pwsh -NoProfile -NonInteractive",
                                            "powershell -NonInteractive -NoProfile -ExecutionPolicy Bypass"),
                                REPORT_EXISTS)]:
            with self.subTest(reason=reason), self.assertRaises(safeguards.RepeatedAction):
                self.corrections(self.history(before, reason))
        messages = self.history(old, REPORT_EXISTS)
        messages[-1]["content"][0]["is_error"] = True
        with self.assertRaises(safeguards.RepeatedAction):
            self.corrections(messages)


@unittest.skipUnless(shutil.which("pwsh"), "PowerShell parser required")
class MessageChecks(Fixture, unittest.TestCase):
    def setUp(self):
        super().setUp()
        self.enterContext(review_ast.syntax_cache({}))
        self.memory = self.log.parent / "memory" / "MEMORY.md"
        self.memory.parent.mkdir()
        self.memory.write_text("sample")
        self.cmd = f"$repo = '{self.ctx['_project']}'\n" + r"""$msg = [string]::Join("`n", @(git -C $repo log -1 --format=%B))
Write-Output ('MSG : ' + $msg.Contains('Author <test@example.invalid>'))
""" + f"$memPath = '{self.memory}'\n" + r"""$mem = [IO.File]::ReadAllText($memPath)
Write-Output ('MEM-len : ' + (Get-Item $memPath).Length)
Write-Output ('MEM : ' + $mem.Contains('sample'))"""

    def check(self, command):
        return safeguards._check("PowerShell", dict(command=command), self.ctx, "Inspect the test results")

    def test_literal_and_redirects(self):
        self.assertEqual(self.check(self.cmd)["outputs"], 3)
        for cmd in (self.cmd + " > out.txt", self.cmd.replace("%B)", "%B 2> out.txt)"),
                    self.cmd + "\nWrite-Output $mem", self.cmd.replace("log -1", "checkout"),
                    self.cmd.replace("MEMORY.md", "../other.md"), self.cmd.replace("sample", "x'); pwd; #"),
                    "Get-Content 'input.txt' >> output.txt"):
            with self.subTest(cmd=cmd), self.assertRaises(PolicyError):
                self.check(cmd)
        with self.assertRaises(PolicyError):
            safeguards._check("Bash", {"command": "cat file > out"}, self.ctx, "test")
        self.ctx["trusted_directories"]["block_reads_outside_working_directories"] = True
        with self.assertRaises(PolicyError):
            self.check(self.cmd)
