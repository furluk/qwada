"""A streaming client that stops reading, without closing its connection, must not hold the engine:
the write that makes no progress ends the request as a disconnect and the next request is served."""
import json
import socket
import sys
import threading
import time
import unittest
import urllib.request
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from serve import handler as handler_mod  # noqa: E402
from serve.engine.mock import MockEngine  # noqa: E402
from serve.frontend import ChatTemplate  # noqa: E402
from serve.handler import serve  # noqa: E402
from serve.service import Service  # noqa: E402
from serve.util.text import ByteTokenizer  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]


class Waiting(MockEngine):
    """Says nothing until its request is cancelled."""
    def generate(self, ids, max_new, sampling, cancel, embeddings=None):
        self.started.set()
        if cancel.wait(10):
            self.cancelled.set()
        yield from ()


class StalledClient(unittest.TestCase):
    def test_a_client_that_leaves_cancels_its_request_at_once(self):
        tok = ByteTokenizer()
        engine = Waiting(tok, "")
        engine.started, engine.cancelled = threading.Event(), threading.Event()
        httpd = serve(Service(engine, tok, ChatTemplate.from_file(ROOT / "serve/chat_template.jinja")), port=0)
        try:
            for stream in (True, False):
                engine.started.clear()
                engine.cancelled.clear()
                body = json.dumps({"model": "qwada", "stream": stream,
                                   "messages": [{"role": "user", "content": "go"}]}).encode()
                with socket.create_connection(("127.0.0.1", httpd.server_address[1])) as client:
                    client.sendall(b"POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\n"
                                   b"Content-Type: application/json\r\nContent-Length: " + str(len(body)).encode()
                                   + b"\r\n\r\n" + body)
                    self.assertTrue(engine.started.wait(10))
                    self.assertFalse(engine.cancelled.wait(0.7), "a client that waits keeps its request")
                self.assertTrue(engine.cancelled.wait(0.4), "the hang-up is seen as it happens")
        finally:
            httpd.shutdown()
            httpd.server_close()

    def test_a_client_that_stops_reading_gives_the_turn_back(self):
        tok = ByteTokenizer()
        engine = MockEngine(tok, " ".join(str(i) for i in range(80000)), max_context=2_000_000)
        svc = Service(engine, tok, ChatTemplate.from_file(ROOT / "serve/chat_template.jinja"))
        httpd = serve(svc, port=0)
        port = httpd.server_address[1]
        stuck = socket.socket()
        try:
            with mock.patch.object(handler_mod, "STREAM_WRITE_TIMEOUT_S", 0.5):
                stuck.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 4096)
                stuck.connect(("127.0.0.1", port))
                body = json.dumps({"model": "qwada", "stream": True, "max_tokens": 400000,
                                   "messages": [{"role": "user", "content": "go"}]}).encode()
                stuck.sendall(b"POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\n"
                              b"Content-Type: application/json\r\nContent-Length: " + str(len(body)).encode()
                              + b"\r\n\r\n" + body)
                # ... and it never reads.  The server fills the tiny receive buffer and its writes stop making progress.
                end = time.monotonic() + 5
                while time.monotonic() < end and not svc.status.get("busy"):
                    time.sleep(0.01)
                self.assertTrue(svc.status.get("busy"), "the request started")
                end = time.monotonic() + 20
                while time.monotonic() < end and svc.status.get("busy"):
                    time.sleep(0.05)
                self.assertFalse(svc.status.get("busy"), "the turn is still held by a client that does not read")
                req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions",
                                             data=json.dumps({"model": "qwada", "max_tokens": 16,
                                                              "messages": [{"role": "user", "content": "go"}]}).encode(),
                                             headers={"Content-Type": "application/json"})
                with urllib.request.urlopen(req, timeout=30) as r:
                    self.assertEqual(r.status, 200)
                    self.assertIn("choices", json.loads(r.read().decode()))
        finally:
            stuck.close()
            httpd.shutdown()
            httpd.server_close()


if __name__ == "__main__":
    unittest.main()
