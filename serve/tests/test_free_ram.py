"""Freeing RAM with RAMMap, on stand-ins: nothing here runs the tool or asks for administrator rights."""
import io
import json
import os
import tempfile
import unittest
import urllib.error
import urllib.request
import zipfile
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from serve import free_ram
from serve.engine.errors import ModelBusy
from serve.frontend import ChatTemplate
from serve.handler import serve
from serve.service import Service
from serve.tests.test_lifecycle import ResidentEngine
from serve.util.text import ByteTokenizer

ROOT = Path(__file__).resolve().parents[2]


class FreeRam(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.home = Path(tmp.name)
        self.router = SimpleNamespace(running=0, services=[SimpleNamespace(loading=False)])
        self.ram = free_ram.FreeRam(self.router)
        self.env = {"PATH": "", "SystemDrive": str(self.home), "ProgramFiles": str(self.home / "pf"), "LOCALAPPDATA": str(self.home / "local")}
        self.run = self.patch("_elevated", return_value=0)
        self.signed = self.patch("signed_by_microsoft", return_value=True)
        self.console = self.patch("at_the_console", return_value=True)
        self.pages = mock.patch.object(free_ram.psutil, "swap_memory", return_value=SimpleNamespace(total=64 << 30, used=2 << 30))
        for p in (mock.patch.object(free_ram, "WINDOWS", True), mock.patch.object(free_ram.Path, "home", return_value=self.home),
                  mock.patch.dict(os.environ, self.env), mock.patch.object(free_ram.time, "sleep"), self.pages):
            p.start()
            self.addCleanup(p.stop)

    def patch(self, name, **kw):
        p = mock.patch.object(free_ram, name, **kw)
        self.addCleanup(p.stop)
        return p.start()

    def put(self, folder):
        (self.home / folder).mkdir(parents=True, exist_ok=True)
        file = self.home / folder / free_ram.TOOL
        file.write_bytes(b"MZ")
        return file

    def test_where_it_is_looked_for(self):
        self.assertIsNone(free_ram.find())
        self.assertFalse(self.ram.view(True)["tool"])
        file = self.put("Downloads/RAMMap (1)")
        self.assertEqual(free_ram.find(), file)
        with mock.patch.dict(os.environ, PATH=str(self.put("Microsoft/WindowsApps").parent)):      # an alias, not the program
            self.assertEqual(free_ram.find(), file)
        with mock.patch.dict(os.environ, PATH=str(self.put("tools").parent)):
            self.assertEqual(free_ram.find(), self.home / "tools" / free_ram.TOOL)
        self.assertEqual(free_ram.find(), file)
        own = self.put(".cache/qwada/rammap")
        self.assertEqual(free_ram.find(), own)

    def test_one_question_for_all_steps(self):
        file = self.put("Downloads/RAMMap")
        out = self.ram.free(True)
        self.assertIn("freed", out)
        self.run.assert_called_once()
        shell, words = self.run.call_args.args
        self.assertTrue(shell.endswith("cmd.exe"))
        self.assertEqual(words, '/d /s /c "' + " & ".join(f'"{file}" -accepteula {x}' for x in ("-Ew", "-Es", "-Em", "-Et")) + '"')
        self.assertFalse(self.ram.lock.locked())

    def test_what_is_refused(self):
        with self.assertRaisesRegex(ValueError, "not on this PC"):
            self.ram.free(True)
        self.put("Downloads/RAMMap")
        with self.assertRaisesRegex(ValueError, "only from the PC"):
            self.ram.free(False)
        self.console.return_value = False
        with self.assertRaisesRegex(ValueError, "only from the PC"):
            self.ram.free(True)
        self.console.return_value = True
        self.router.running = 1
        with self.assertRaises(ModelBusy):
            self.ram.free(True)
        self.router.running, self.router.services[0].loading = 0, True
        with self.assertRaises(ModelBusy):
            self.ram.free(True)
        self.router.services[0].loading = False
        with self.ram.lock, self.assertRaises(ModelBusy):
            self.ram.free(True)
        with mock.patch.object(free_ram.psutil, "swap_memory", return_value=SimpleNamespace(total=0, used=0)), \
                self.assertRaisesRegex(ValueError, "no page file"):
            self.ram.free(True)
        self.signed.return_value = False
        with self.assertRaisesRegex(ValueError, "signature"):
            self.ram.free(True)
        self.run.assert_not_called()
        self.signed.return_value, self.run.return_value = True, free_ram.DECLINED
        with self.assertRaisesRegex(ValueError, "permission was not given"):
            self.ram.free(True)
        self.assertFalse(self.ram.lock.locked())

    def test_a_folder_the_shell_would_read_otherwise(self):
        self.put("Downloads/RAMMap&calc")
        with self.assertRaisesRegex(ValueError, "plain name"):
            self.ram.free(True)
        self.run.assert_not_called()

    def download(self, files):
        data = io.BytesIO()
        with zipfile.ZipFile(data, "w") as z:
            for name, content in files.items():
                z.writestr(name, content)
        with mock.patch.object(free_ram.urllib.request, "urlopen", return_value=io.BytesIO(data.getvalue())) as opened:
            out = self.ram.download(True)
        self.assertEqual(opened.call_args.args[0], "https://download.sysinternals.com/files/RAMMap.zip")
        return out

    def test_download(self):
        files = {free_ram.TOOL: b"MZ", "Eula.txt": b"terms", "RAMMap.exe": b"MZ", "../out.txt": b"x"}
        self.assertTrue(self.download(files)["tool"])
        self.assertEqual(sorted(f.name for f in free_ram.own_folder().iterdir()), ["Eula.txt", free_ram.TOOL])
        self.assertTrue(self.download(files)["tool"])                # over the one that is there

    def test_a_download_that_is_not_microsofts_is_not_kept(self):
        self.signed.return_value = False
        with self.assertRaisesRegex(ValueError, "signature"):
            self.download({free_ram.TOOL: b"MZ", "Eula.txt": b""})
        with self.assertRaisesRegex(ValueError, "could not be downloaded"):
            self.download({"other.txt": b""})
        self.assertIsNone(free_ram.find())
        self.assertEqual(list((self.home / ".cache/qwada").iterdir()), [])


class Routes(unittest.TestCase):
    def setUp(self):
        tok = ByteTokenizer()
        self.httpd = serve(Service(ResidentEngine(tok), tok, ChatTemplate.from_file(ROOT / "serve/chat_template.jinja")), port=0)
        self.addCleanup(self.httpd.server_close)
        self.addCleanup(self.httpd.shutdown)
        self.port = self.httpd.server_address[1]

    def call(self, path, body=None, **headers):
        req = urllib.request.Request(f"http://127.0.0.1:{self.port}{path}", None if body is None else json.dumps(body).encode(),
                                     {"Content-Type": "application/json", **{k.replace("_", "-"): v for k, v in headers.items()}})
        try:
            with urllib.request.urlopen(req, timeout=10) as r:
                return r.status, json.loads(r.read())
        except urllib.error.HTTPError as e:
            with e:
                return e.code, json.loads(e.read())

    def test_who_may(self):
        seen = []
        with mock.patch.object(self.httpd.router, "free_ram", SimpleNamespace(view=lambda near: seen.append(near) or {}, free=lambda near: seen.append(near) or {})):
            self.assertEqual(self.call("/v1/ram")[0], 200)
            self.call("/v1/ram", X_Forwarded_For="10.0.0.2")        # through a proxy on this machine
            self.assertEqual(self.call("/v1/ram/free", {})[0], 200)
            self.assertEqual(self.call("/v1/ram/free", {}, Origin="http://other.example")[0], 403)
        self.assertEqual(seen, [True, False, True])


@unittest.skipUnless(os.name == "nt", "Windows")
class Windows(unittest.TestCase):
    def test_the_signature(self):
        with tempfile.TemporaryDirectory() as tmp:
            file = Path(tmp) / "a'b $x.exe"
            file.write_bytes(b"MZ")
            self.assertFalse(free_ram.signed_by_microsoft(file))

    def test_running_a_program(self):
        """The call that asks for administrator rights, without asking for them."""
        with tempfile.TemporaryDirectory() as tmp:
            file = Path(tmp) / "a b.txt"
            shell = str(Path(os.environ["SystemRoot"]) / "System32/cmd.exe")
            self.assertEqual(free_ram._elevated(shell, f'/d /s /c "echo 1>"{file}" & echo 2>>"{file}""', "open"), 0)
            self.assertTrue(file.exists())
            self.assertEqual(free_ram._elevated(str(Path(tmp) / "none.exe"), "", "open"), 2)


if __name__ == "__main__":
    unittest.main()
