"""A full engine log is set aside, and old ones are deleted."""
import os
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

from serve.config import build_parser
from serve.engine import logfile


class LogFile(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.log = self.root / "a" / "engine.log"
        for p in (mock.patch.object(logfile.modelfile, "cache_root", return_value=self.root), mock.patch.object(logfile, "FULL", 10),
                  mock.patch.object(logfile, "KEEP_MONTHS", 3)):
            p.start()
            self.addCleanup(p.stop)

    def put(self, name, months=0.0, text="x"):
        file = self.root / name
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_text(text)
        os.utime(file, (time.time() - months * logfile.MONTH,) * 2)
        return file

    def left(self):
        return sorted(p.relative_to(self.root).as_posix() for p in self.root.rglob("*") if p.is_file())

    def test_only_a_full_log_is_set_aside(self):
        logfile.set_aside(str(self.log))                        # none yet
        self.put("a/engine.log", text="0123456789")
        logfile.set_aside(str(self.log))
        self.assertEqual(self.left(), ["a/engine.log"])
        self.put("a/engine.log", text="0123456789+")
        logfile.set_aside(str(self.log))
        name, = self.left()
        self.assertRegex(name, r"^a/engine-\d{8}-\d{6}\.log$")
        self.assertEqual((self.root / name).read_text(), "0123456789+")

    def test_old_ones_go_but_never_the_log_in_use(self):
        stay = [self.put("a/engine.log", 9), self.put("b/engine.log", 9), self.put("a/engine-20260901-101500.log", 2.9), self.put("a/engine-notes.log", 9)]
        self.put("a/engine-20260101-101500.log", 3.1)
        self.put("gone/engine-20260101-101500.log", 9)          # a model file that is no longer used
        logfile.set_aside(str(self.log))
        self.assertEqual(self.left(), sorted(p.relative_to(self.root).as_posix() for p in stay))

    def test_zero_keeps_all(self):
        self.put("a/engine-20200101-101500.log", 99)
        with mock.patch.object(logfile, "KEEP_MONTHS", 0):
            logfile.set_aside(str(self.log))
        self.assertEqual(self.left(), ["a/engine-20200101-101500.log"])

    def test_the_option(self):
        parse = lambda *words: build_parser().parse_args(["--model", "x", *words]).log_keep_months
        self.assertEqual((parse(), parse("--log-keep-months", "0"), parse("--log-keep-months", "12")), (6, 0, 12))


if __name__ == "__main__":
    unittest.main()
