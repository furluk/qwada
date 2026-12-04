"""`stream_options.include_usage` on the OpenAI chat route."""
from __future__ import annotations

import http.client
import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from serve.engine.mock import MockEngine  # noqa: E402
from serve.frontend import ChatTemplate  # noqa: E402
from serve.handler import serve  # noqa: E402
from serve.service import Service  # noqa: E402
from serve.util.text import ByteTokenizer  # noqa: E402

TEMPLATE = ChatTemplate.from_file(ROOT / "serve/chat_template.jinja")
MSGS = [{"role": "user", "content": "hi"}]


class StreamOptions(unittest.TestCase):
    def setUp(self):
        tok = ByteTokenizer()
        self.httpd = serve(Service(MockEngine(tok, "Thinking.</think>answer of basalt", max_context=4096), tok, TEMPLATE),
                           port=0)
        self.port = self.httpd.server_address[1]

    def tearDown(self):
        self.httpd.shutdown()
        self.httpd.server_close()

    def post(self, path, body):
        c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=30)
        try:
            c.request("POST", path, body=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
            r = c.getresponse()
            return r.status, r.read().decode()
        finally:
            c.close()

    def stream(self, body):
        """The chunks of a streamed reply, without the heartbeats and [DONE]."""
        status, raw = self.post("/v1/chat/completions", {**body, "stream": True})
        self.assertEqual(status, 200, raw)
        return [json.loads(line[len("data: "):]) for line in raw.splitlines()
                if line.startswith("data: {")]

    def test_include_usage_ends_the_stream_with_the_counts(self):
        chunks = self.stream({"model": "basalt", "messages": MSGS, "stream_options": {"include_usage": True}})
        self.assertEqual(chunks[-1]["choices"], [])
        self.assertGreater(chunks[-1]["usage"]["prompt_tokens"], 0)
        self.assertEqual(chunks[-1]["usage"]["total_tokens"],
                         chunks[-1]["usage"]["prompt_tokens"] + chunks[-1]["usage"]["completion_tokens"])
        finish = next(c for c in chunks if c["choices"] and c["choices"][0]["finish_reason"])
        self.assertEqual(finish["choices"][0]["finish_reason"], "stop")
        self.assertIsNone(finish["usage"])                    # OpenAI's shape: counts in the last chunk alone

    def test_a_stream_without_the_flag_reports_usage_on_its_finish_chunk(self):
        chunks = self.stream({"model": "basalt", "messages": MSGS})
        self.assertTrue(all(c["choices"] for c in chunks))
        self.assertGreater(chunks[-1]["usage"]["total_tokens"], 0)

    def test_include_usage_does_not_change_a_non_streaming_reply(self):
        status, raw = self.post("/v1/chat/completions", {"model": "basalt", "messages": MSGS,
                                                         "stream_options": {"include_usage": True}})
        self.assertEqual(status, 200, raw)
        self.assertGreater(json.loads(raw)["usage"]["total_tokens"], 0)

    def test_bad_stream_options_is_a_400(self):
        for options in ([], {"include_usage": "yes"}, {"include_usage": 1}):
            with self.subTest(options=options):
                status, raw = self.post("/v1/chat/completions", {"model": "basalt", "messages": MSGS,
                                                                 "stream_options": options})
                self.assertEqual(status, 400, raw)


if __name__ == "__main__":
    unittest.main()
