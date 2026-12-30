"""The size of the saved conversations, deleting them, and the limit on an engine's log."""
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from serve import saved_chats
from serve.engine import process


class SavedChats(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root, self.named = Path(tmp.name) / "cache", Path(tmp.name) / "named"
        p = mock.patch.object(saved_chats.modelfile, "cache_root", return_value=self.root)
        p.start()
        self.addCleanup(p.stop)
        self.services = [SimpleNamespace(engine=SimpleNamespace(spawn=("", ["--conversation-cache-dir", str(self.named)]))),
                         SimpleNamespace(engine=SimpleNamespace())]

    def put(self, path, size=1 << 20):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(bytes(size))
        return path

    def test_nothing_saved(self):
        self.assertEqual(saved_chats.view(self.services), {"gib": 0})
        self.assertEqual(saved_chats.clear(self.services), {"gib": 0, "freed": 0})

    def test_only_the_engines_files_go(self):
        ours = [self.put(p) for p in (self.root / "a/conversations/1.bcs", self.root / "gone/conversations/2.tmp", self.named / "3.bcs")]
        others = [self.put(p) for p in (self.root / "a/engine.log", self.root / "a/conversations/notes.txt", self.named / "sub.bcs/4.bcs")]
        self.assertEqual(saved_chats.view(self.services)["gib"], 3 / 1024)
        self.assertEqual(saved_chats.clear(self.services), {"gib": 0, "freed": 3 / 1024})
        self.assertFalse(any(p.exists() for p in ours))
        self.assertTrue(all(p.exists() for p in others))


class Log(unittest.TestCase):
    def test_a_long_log_makes_way(self):
        with tempfile.TemporaryDirectory() as d, mock.patch.object(process, "LOG_MAX", 10):
            log, old = Path(d) / "engine.log", Path(d) / "engine.log.old"
            process.shorten_log(str(log))                   # none yet
            log.write_bytes(b"0123456789")
            process.shorten_log(str(log))
            self.assertTrue(log.exists() and not old.exists())
            for text in (b"the first long one", b"the second long one"):
                log.write_bytes(text)
                process.shorten_log(str(log))
                self.assertFalse(log.exists())
                self.assertEqual(old.read_bytes(), text)


if __name__ == "__main__":
    unittest.main()
