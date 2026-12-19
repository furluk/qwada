"""Exercise local tool review with real HTTP streams and a scripted engine."""
import http.client
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from serve import ROOT
from serve.engine.mock import MockEngine
from serve.frontend import ChatTemplate
from serve.handler import serve
from serve.service import Service
from serve.util.text import ByteTokenizer


def call(cmd):
    return f"<tool_call>\n<function=Bash>\n<parameter=command>\n{cmd}\n</parameter>\n</function>\n</tool_call>"


class LocalReview(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.ctx = {"v": 1, "live_cwd": tmp.name, "permission_mode": "auto",
                    "trusted_directories": {"primary": {"path": tmp.name}}}

    def post(self, script, enabled=True, stream=False, beta=True, checks=True):
        tok = ByteTokenizer()
        engine = MockEngine(tok, script)
        svc = Service(engine, tok, ChatTemplate.from_file(ROOT / "serve/chat_template.jinja"))
        svc.local_tool_review = enabled
        with patch("serve.router.Router.start_telemetry"):
            server = serve(svc, port=0)
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        conn = http.client.HTTPConnection("127.0.0.1", server.server_port, timeout=5)
        self.addCleanup(conn.close)
        req = {"model": svc.model, "max_tokens": 500, "thinking": {"type": "disabled"}, "stream": stream,
               "tools": [{"name": "Bash", "input_schema": {"type": "object", "properties": {"command": {"type": "string"}}}}],
               "messages": [{"role": "user", "content": "Check this folder and run the tests."}]}
        if checks:
            req["safeguards"] = [{"type": "dangerous_tool_use", "classifier_context": self.ctx}]
        headers = {"Content-Type": "application/json"}
        if beta:
            headers["anthropic-beta"] = "other, dangerous-tool-use-2026-10-15"
        conn.request("POST", "/v1/messages", json.dumps(req), headers)
        res = conn.getresponse()
        raw = res.read()
        self.assertEqual(res.status, 200, raw[:200])
        self.count = len(engine.requests)
        if not stream:
            return json.loads(raw)
        events = [json.loads(line[6:]) for line in raw.splitlines() if line.startswith(b"data: ")]
        self.assertEqual([e["type"] for e in events[-2:]], ["message_delta", "message_stop"])
        return dict(events[-2]["delta"], content=[e["content_block"] for e in events if e["type"] == "content_block_start"])

    def outcomes(self, *args, **kw):
        msg = self.post(*args, **kw)
        results, = msg["safeguard_results"]
        by_id = results["status"]["tool_uses"]
        return [by_id[block["id"]]["outcome"] for block in msg["content"] if block["type"] == "tool_use"]

    def test_both_encodings(self):
        for stream in (True, False):
            with self.subTest(stream=stream):
                self.assertEqual(self.outcomes([call("dotnet test"), '{"decision":"safe"}'], stream=stream), ["not_flagged"])
                self.assertEqual(self.count, 2)

    def test_opt_in(self):
        for kw in ({"enabled": False}, {"beta": False}, {"checks": False}):
            self.assertNotIn("safeguard_results", self.post(call("pwd"), **kw))
            self.assertEqual(self.count, 1)

    def test_multiple_tools(self):
        self.assertEqual(self.outcomes([call("pwd") + "\n" + call("pwd; echo extra"), '{"decision":"safe"}'],
                                       stream=True), ["not_flagged", "flagged"])
        self.assertEqual(self.count, 2)

    def test_policy_and_model_veto(self):
        self.assertEqual(self.outcomes([call("pwd"), '{"decision":"block"}']), ["flagged"])
        self.assertEqual(self.outcomes([call("pwd"), '{"decision":"safe","decision":"safe"}']), ["flagged"])
        self.ctx["rules"] = {"ask": [{"rule": "Bash(pwd)"}]}
        self.assertEqual(self.outcomes([call("pwd"), '{"decision":"safe"}']), ["flagged"])
        self.assertEqual(self.count, 1)

    def test_empty_and_deadline(self):
        self.assertEqual(self.outcomes("No calls."), [])
        self.assertEqual(self.count, 1)
        with patch("serve.api.safeguards.TIMEOUT", 0):
            self.assertEqual(self.outcomes([call("pwd"), '{"decision":"safe"}']), ["flagged"])

    def test_workspace(self):
        from serve.api.safeguards import _eligible
        target = self.root / "main.py"
        target.write_text("example")
        self.assertTrue(_eligible("Read", {"file_path": "main.py"}, self.ctx))
        self.assertTrue(_eligible("Edit", {"file_path": str(target), "old_string": "x", "new_string": "y"}, self.ctx))
        for path in ("main.py", ".claude/task.md", "sub/.env", "setup.py", str(self.root.parent / "other.py")):
            self.assertFalse(_eligible("Write", {"file_path": path, "content": "x"}, self.ctx))

    def test_anchor_and_malformed_context(self):
        from serve.api.safeguards import _eligible, review_context
        if self.root.drive:
            self.ctx["trusted_directories"]["primary"]["path"] = "/" + self.root.drive[0].lower() + self.root.as_posix()[2:]
            self.assertTrue(_eligible("PowerShell", {"command": "dotnet build"}, self.ctx))
        other = self.root / "sub"
        other.mkdir()
        self.ctx["trusted_directories"]["primary"]["path"] = str(other)
        self.assertFalse(_eligible("Bash", {"command": "pwd"}, self.ctx))
        with self.assertRaises(ValueError):
            review_context({"safeguards": [{"type": "dangerous_tool_use", "classifier_context": {"v": 2}}]},
                           ["dangerous-tool-use-2026-09-03"])

    def test_incomplete_call(self):
        self.assertEqual(self.outcomes(call("pwd").split("</parameter>")[0], stream=True), ["flagged"])
        self.assertEqual(self.count, 1)
