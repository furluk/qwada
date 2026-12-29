"""Exercise local tool review with real HTTP streams and a scripted engine."""
import http.client
import importlib.util
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from serve import ROOT
from serve.api.safeguards import require_permivox, review_backend, start_dashboard
from serve.config import build_parser
from serve.engine.mock import MockEngine
from serve.frontend import ChatTemplate
from serve.handler import serve
from serve.service import Service
from serve.util.text import ByteTokenizer


def call(cmd):
    return f"<tool_call>\n<function=Bash>\n<parameter=command>\n{cmd}\n</parameter>\n</function>\n</tool_call>"


class OptionalDependency(unittest.TestCase):
    def test_dashboard_requires_review(self):
        with self.assertRaisesRegex(ValueError, "local-tool-review"):
            review_backend(build_parser().parse_args(["--permivox-dashboard"]))

    def test_missing_reviewer(self):
        with patch.dict(sys.modules, {"permivox": None}), self.assertRaisesRegex(RuntimeError, "requires PermiVox"):
            require_permivox()

    def test_incompatible_reviewer(self):
        with patch.dict(sys.modules, {"permivox": object()}), self.assertRaisesRegex(RuntimeError, "compatible PermiVox"):
            require_permivox()


class ReviewHTTP(unittest.TestCase):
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


class DisabledReview(ReviewHTTP):
    def test_disabled_without_reviewer(self):
        with patch.dict(sys.modules, {"permivox": None}):
            self.assertNotIn("safeguard_results", self.post(call("pwd"), enabled=False))
        self.assertEqual(self.count, 1)


@unittest.skipUnless(importlib.util.find_spec("permivox"), "requires the optional PermiVox package")
class LocalReview(ReviewHTTP):
    def test_config_backend(self):
        args = build_parser().parse_args(["--local-tool-review", "--permivox-backend", "embedded"])
        with patch.dict(os.environ, {"PERMIVOX_URL": "invalid", "PERMIVOX_EMBEDDED": "0",
                                     "PERMIVOX_DATA": str(self.root)}):
            backend = review_backend(args)
            self.assertEqual(backend.store.path, self.root / "preferences.db")
            self.assertEqual(backend("status", {})["mode"], "shadow")
            args.permivox_backend = "classic"
            self.assertIs(review_backend(args), False)
            args.permivox_dashboard = True
            with self.assertRaises(ValueError):
                review_backend(args)
        with patch("permivox.desktop.Dashboard.start", side_effect=OSError):
            self.assertIsNone(start_dashboard(backend))

    def test_dashboard_badge(self):
        tok = ByteTokenizer()
        svc = Service(MockEngine(tok, "hello"), tok, ChatTemplate.from_file(ROOT / "serve/chat_template.jinja"))
        svc.review_dashboard = Mock()
        svc.review_dashboard.status.return_value = {"online": True, "port": 8765, "pending": 2}
        svc.api_key = "test-key"
        with patch("serve.router.Router.start_telemetry"):
            server = serve(svc, port=0)
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        def fetch(headers):
            conn = http.client.HTTPConnection("127.0.0.1", server.server_port, timeout=5)
            self.addCleanup(conn.close)
            conn.request("GET", "/api/permivox", headers=headers)
            response = conn.getresponse()
            return response.status, json.loads(response.read())
        self.assertEqual(fetch({})[0], 401)
        headers = {"Authorization": "Bearer test-key", "Sec-Fetch-Site": "same-origin"}
        self.assertEqual(fetch(headers), (200, svc.review_dashboard.status.return_value))
        for extra in ({"Host": "remote.example"}, {"Origin": "http://other"}, {"Sec-Fetch-Site": "cross-site"}):
            self.assertEqual(fetch({**headers, **extra}), (200, {}))
        svc.review_dashboard.status.assert_called_once()
        server.router.settings = Mock()
        for off, want in ((True, {}), (False, svc.review_dashboard.status.return_value)):
            server.router.settings.dashboard_off.return_value = off
            self.assertEqual(fetch(headers), (200, want))

    def outcomes(self, *args, **kw):
        msg = self.post(*args, **kw)
        results, = msg["safeguard_results"]
        by_id = results["status"]["tool_uses"]
        return [by_id[block["id"]]["outcome"] for block in msg["content"] if block["type"] == "tool_use"]

    def test_both_encodings(self):
        for stream in (True, False):
            with self.subTest(stream=stream):
                self.assertEqual(self.outcomes([call("dotnet test"), '{"risk":10}', '{"decision":"safe"}'],
                                               stream=stream), ["not_flagged"])
                self.assertEqual(self.count, 3)

    def test_opt_in(self):
        for kw in ({"beta": False}, {"checks": False}):
            self.assertNotIn("safeguard_results", self.post(call("pwd"), **kw))
            self.assertEqual(self.count, 1)

    def test_multiple_tools(self):
        self.assertEqual(self.outcomes([call("pwd") + "\n" + call("pwd; echo extra"), '{"risk":5}'],
                                       stream=True), ["not_flagged", "flagged"])
        self.assertEqual(self.count, 2)

    def test_policy_and_model_veto(self):
        self.assertEqual(self.outcomes([call("pwd"), '{"risk":50}', '{"decision":"block"}']), ["flagged"])
        self.assertEqual(self.outcomes([call("pwd"), '{"risk":90}', '{"decision":"safe","decision":"safe"}']), ["flagged"])
        self.ctx["rules"] = {"ask": [{"rule": "Bash(pwd)"}]}
        self.assertEqual(self.outcomes([call("pwd"), '{"decision":"safe"}']), ["flagged"])
        self.assertEqual(self.count, 1)

    def test_empty_and_deadline(self):
        self.assertEqual(self.outcomes("No calls."), [])
        self.assertEqual(self.count, 1)
        with patch("permivox.safeguards.TIMEOUT", 0):
            self.assertEqual(self.outcomes([call("pwd"), '{"decision":"safe"}']), ["flagged"])

    def test_incomplete_call(self):
        self.assertEqual(self.outcomes(call("pwd").split("</parameter>")[0], stream=True), ["flagged"])
        self.assertEqual(self.count, 1)

    def test_explanations(self):
        for script, reason, count in [([call("git push")], "Unsupported Git operation", 1),
                                      ([call("pwd"), '{"risk":60}', '{"decision":"repeat"}'], "Same effect", 3)]:
            msg = self.post(script)
            verdict, = msg["safeguard_results"][0]["status"]["tool_uses"].values()
            self.assertEqual(verdict["outcome"], "flagged")
            self.assertTrue(verdict["explanation"].startswith("QwAda local review: "))
            self.assertIn(reason, verdict["explanation"])
            self.assertEqual(self.count, count)
