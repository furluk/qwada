"""Once shutdown has begun, a request still in flight does not start the engine again."""
import json
import os
import signal
import socket
import subprocess
import sys
import threading
import time
import unittest
import urllib.error
import urllib.request
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from serve import restart, stopping
from serve.engine.errors import EngineDied, ModelBusy
from serve.frontend import ChatTemplate
from serve.handler import serve
from serve.service import Service
from serve.tests.test_lifecycle import ResidentEngine
from serve.util.text import ByteTokenizer

ROOT = Path(__file__).resolve().parents[2]


class Stopping(unittest.TestCase):
    def setUp(self):
        tok = ByteTokenizer()
        self.engine = ResidentEngine(tok)
        self.svc = Service(self.engine, tok, ChatTemplate.from_file(ROOT / "serve/chat_template.jinja"))
        self.httpd = serve(self.svc, port=0)
        self.base = f"http://127.0.0.1:{self.httpd.server_address[1]}"

    def tearDown(self):
        self.httpd.shutdown()
        self.httpd.server_close()

    def test_a_stopped_server_does_not_restart_the_engine(self):
        self.svc.load()
        self.assertEqual(self.engine.starts, 1)
        self.svc.stop()
        self.engine.close()                              # what shutdown does next
        with self.assertRaises(EngineDied):
            self.svc.load()
        with self.assertRaises(EngineDied):
            self.svc.ensure_loaded()
        self.assertEqual(self.engine.starts, 1)

    def test_a_request_during_a_restart_is_told_to_come_back(self):
        router = self.httpd.router
        stopper = stopping.Stopper(router)
        for path, body in (("/v1/chat/completions", {"messages": [{"role": "user", "content": "hi"}]}), ("/load", {})):
            for again, header in ((["again"], "10"), (None, None)):
                with self.subTest(path=path, again=again):
                    stopper.level = stopping.RUNNING
                    stopper.restart(again, now=False) if again else stopper.ask(now=False)
                    router.refuse()
                    req = urllib.request.Request(self.base + path, json.dumps(body).encode(), {"Content-Type": "application/json"})
                    with self.assertRaises(urllib.error.HTTPError) as caught:
                        urllib.request.urlopen(req, timeout=10)
                    with caught.exception as e:
                        self.assertEqual((e.code, e.headers["Retry-After"]), (503, header))
                        self.assertIn("restarting" if again else "stopping", json.loads(e.read())["error"]["message"])

    def test_a_request_after_stop_is_a_503(self):
        self.svc.load()
        self.svc.stop()
        self.engine.close()
        req = urllib.request.Request(self.base + "/v1/chat/completions", method="POST",
                                     data=json.dumps({"model": "qwada", "messages": [{"role": "user", "content": "hi"}]}).encode(),
                                     headers={"Content-Type": "application/json"})
        with self.assertRaises(urllib.error.HTTPError) as caught:
            urllib.request.urlopen(req, timeout=10)
        with caught.exception:
            self.assertEqual(caught.exception.code, 503)
        self.assertEqual(self.engine.starts, 1)

    @unittest.skipIf(os.name == "nt", "signals between processes")
    def test_a_second_term_does_not_cut_the_stop_short(self):
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            port = s.getsockname()[1]
        p = subprocess.Popen([sys.executable, "-m", "serve.server", "--mock-engine", "--port", str(port)], cwd=ROOT,
                             stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        try:
            for line in p.stdout:
                if "[server] ready" in line:
                    break
            p.send_signal(signal.SIGTERM)
            p.send_signal(signal.SIGTERM)
            out, _ = p.communicate(timeout=30)
        finally:
            p.kill()
        self.assertEqual(p.returncode, 0, out)
        self.assertIn("[server] stopped", out)
        self.assertNotIn("Traceback", out)


class Order(unittest.TestCase):
    """Stopper.finish and its levels, on stand-ins."""

    def setUp(self):
        self.calls = calls = []
        part = lambda name: SimpleNamespace(close=lambda: calls.append(name), proc=None)   # noqa: E731
        self.router = SimpleNamespace(running=0, refuse=lambda: calls.append("refuse"), stop=lambda: calls.append("stop"),
                                      services=[SimpleNamespace(engine=part("engine"), vision=part("vision"))])
        self.httpd = SimpleNamespace(shutdown=lambda: calls.append("http"))
        self.stopper = stopping.Stopper(self.router)

    def test_requests_are_refused_first_and_answered_last(self):
        self.stopper.ask(now=True)
        self.assertEqual(self.stopper.wait(), 0)
        self.stopper.finish(self.httpd)
        self.assertEqual(self.calls, ["refuse", "stop", "engine", "vision", "http"])
        self.assertTrue(self.stopper.ended.is_set())

    def test_the_running_requests_end_first_until_a_ctrl_c(self):
        for cut in (False, True):
            with self.subTest(cut=cut):
                self.setUp()
                self.router.running = 1
                self.stopper.ask(now=False)
                t = threading.Thread(target=self.stopper.finish, args=(self.httpd,))
                t.start()
                time.sleep(0.5)
                self.assertEqual(self.calls, ["refuse"])
                self.assertEqual(self.stopper.status(), {"now": False, "running": 1, "restart": False})
                if cut:
                    self.stopper.interrupt()
                else:
                    self.router.running = 0
                t.join(5)
                self.assertEqual(self.calls[1:], ["stop", "engine", "vision", "http"])

    def test_a_second_interrupt_ends_everything_at_once(self):
        proc = mock.Mock(pid=4)
        self.router.services[0].engine.proc = proc
        with mock.patch.object(stopping.os, "_exit") as leave, mock.patch.object(stopping.gpu_claim, "claims", side_effect=[
                [{"pid": 4, "running": True}, {"pid": 5, "running": True}], [{"pid": 4, "running": False}]]), \
                mock.patch.object(stopping.gpu_claim, "release") as release:
            self.stopper.interrupt()
            proc.kill.assert_not_called()
            self.stopper.interrupt()
        proc.kill.assert_called_once_with()
        release.assert_called_once()
        leave.assert_called_once_with(130)

    def test_an_engine_that_still_loads_is_not_waited_for(self):
        proc = mock.Mock(pid=4)
        engine = self.router.services[0].engine
        engine.proc, engine.loading = proc, True
        with mock.patch.object(stopping.gpu_claim, "claims", return_value=[{"pid": 4, "running": False}]), \
                mock.patch.object(stopping.gpu_claim, "release") as release:
            self.stopper.ask(now=True)
            self.stopper.finish(self.httpd)
        proc.kill.assert_called_once_with()
        release.assert_called_once()
        self.assertEqual(self.calls, ["refuse", "stop", "vision", "http"])

    def test_any_other_stop_takes_a_restarts_place(self):
        self.stopper.restart(["again"], now=True)
        self.assertEqual((self.stopper.again, self.stopper.status()["restart"]), (["again"], True))
        self.assertIn("restarting", self.router.refusal)
        with mock.patch.object(self.stopper, "kill") as kill:
            self.stopper.interrupt()                    # the engine still gets its time
            kill.assert_not_called()
            self.assertIsNone(self.stopper.again)
            self.assertIn("stopping", self.router.refusal)
            with self.assertRaises(ModelBusy):
                self.stopper.restart(["again"], now=True)
            self.stopper.interrupt()
            kill.assert_called_once_with()
        self.assertEqual(self.stopper.leave(self.httpd, 0), 0)

    def test_a_failed_start_ends_with_1(self):
        with mock.patch.object(stopping.time, "sleep"):
            self.assertEqual(self.stopper.wait(lambda: True), 1)


class Program(unittest.TestCase):
    """The server as a program, stopped over HTTP and by a console event."""

    def test_the_next_command_line(self):
        with mock.patch.object(sys, "orig_argv", ["py", "-u", "-m", "serve.server", "--config=a.json", "--model", "A", "--port", "1"]):
            self.assertEqual(restart.command({"config": "b.json", "model": None}),
                             [sys.executable, "-u", "-m", "serve.server", "--port", "1", "--config", "b.json"])
            self.assertEqual(restart.command({}), [sys.executable, *sys.orig_argv[1:]])

    def start(self, **kw):
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            self.port = s.getsockname()[1]
        p = subprocess.Popen([sys.executable, "-m", "serve.server", "--mock-engine", "--port", str(self.port)], cwd=ROOT,
                             stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, **kw)
        self.addCleanup(p.kill)
        for line in p.stdout:
            if "[server] ready" in line:
                return p
        self.fail("the server did not start")

    def ends(self, p):
        out, _ = p.communicate(timeout=30)
        self.assertEqual(p.returncode, 0, out)
        self.assertIn("[server] stopped", out)
        self.assertNotIn("Traceback", out)

    def post(self, body, path="stop", **headers):
        req = urllib.request.Request(f"http://127.0.0.1:{self.port}/v1/{path}", json.dumps(body).encode(),
                                     {"Content-Type": "application/json", **headers})
        try:
            with urllib.request.urlopen(req, timeout=10) as r:
                return r.status, json.loads(r.read())
        except urllib.error.HTTPError as e:
            with e:
                return e.code, None

    def test_over_http(self):
        p = self.start()
        self.assertEqual(self.post({"now": "yes"})[0], 400)
        self.assertEqual(self.post({}, Origin="http://other.example")[0], 403)
        self.assertIsNone(p.poll())
        self.assertEqual(self.post({}), (200, {"status": "stopping", "now": False, "running": 0, "restart": False}))
        self.ends(p)

    def test_restarts(self):
        """Twice, so that the second one is asked of a restarted server; then a stop ends the first process."""
        p = self.start()
        self.assertEqual(self.post({}, "restart", Origin="http://other.example")[0], 403)
        for _ in range(2):
            self.assertEqual(self.post({}, "restart"), (200, {"status": "restarting", "port": self.port, "now": False, "running": 0, "restart": True}))
            for line in p.stdout:
                self.assertNotIn("Traceback", line)
                if "[server] ready" in line:
                    break
            self.assertIsNone(p.poll())
        self.assertEqual(self.post({})[0], 200)
        self.ends(p)

    @unittest.skipUnless(os.name == "nt", "console events")
    def test_ctrl_break(self):
        p = self.start(creationflags=subprocess.CREATE_NEW_PROCESS_GROUP)
        p.send_signal(signal.CTRL_BREAK_EVENT)
        self.ends(p)

    @unittest.skipIf(os.name == "nt", "signals between processes")
    def test_ctrl_c_and_a_closed_terminal(self):
        for sig in (signal.SIGINT, signal.SIGHUP):
            with self.subTest(sig=sig):
                p = self.start()
                p.send_signal(sig)
                self.ends(p)


if __name__ == "__main__":
    unittest.main()
