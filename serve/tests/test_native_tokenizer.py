"""The tokenizer library built next to the engine gives the ids of tools/tokenizer.py."""
import json
import os
import random
import sys
import tempfile
import threading
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "tools")]

import test_tokenizer as TT  # noqa: E402
import tokenizer as T  # noqa: E402
from serve.util import native_tokenizer as N  # noqa: E402

ENGINE = str(ROOT / "bin" / "qwada")
ALPHABET = ["a", "b", " ", "  ", "\n", "\r\n", "\t", "9", "'s", "\x00", "é", "́", "你好", "\U0001f680", "\u2028", "<think>",
            "<|im_end|>", "hello", "world", "()", "..."]


def tables(data) -> dict[str, bytes]:
    tokens, merges, types = data
    return {"vocab.json": json.dumps({t: i for i, t in enumerate(tokens)}, ensure_ascii=False).encode("utf-8"),
            "merges.txt": "\n".join(merges).encode("utf-8"), "token_type.json": json.dumps(types).encode("utf-8")}


class Missing(unittest.TestCase):
    def test_no_library(self):
        with tempfile.TemporaryDirectory() as d:
            self.assertEqual(N.beside_engine(str(Path(d) / "qwada"), {}, "qwen35"), (None, f"{N.NAME} not found"))
        self.assertIsNone(N.beside_engine(None, {}, "qwen35")[0])

    def test_not_a_library(self):
        with tempfile.TemporaryDirectory() as d:
            (Path(d) / N.NAME).write_bytes(b"not a library")
            files = {"vocab.json": b"{}", "merges.txt": b"", "token_type.json": b"[]"}
            tok, why = N.beside_engine(str(Path(d) / "qwada"), files, "qwen35")
        self.assertIsNone(tok)
        self.assertIn(N.NAME, why)


@unittest.skipUnless((ROOT / "bin" / N.NAME).is_file(), "the tokenizer library is not built")
class Library(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = TT.synthetic(TT.CORPUS * 2)

    def pair(self, pre):
        """(the reference, a tokenizer that uses the library), neither remembering stretches."""
        out = []
        for _ in range(2):
            tok = T.Tokenizer(*self.data, pre=pre)
            tok.STRETCH_CHARS_MAX = 0
            out.append(tok)
        out[1].native, why = N.beside_engine(ENGINE, tables(self.data), pre)
        self.assertEqual(why, "")
        return out

    def test_same_ids(self):
        rng = random.Random(5)
        texts = TT.CORPUS + ["", "\x00", "x" * 5000]
        texts += ["".join(rng.choice(ALPHABET) for _ in range(rng.randrange(1, 60))) for _ in range(400)]
        for pre in ("qwen35", "qwen4"):
            ref, fast = self.pair(pre)
            for text in texts:
                n = len(text)
                for special, plain in ((False, ()), (True, ()), (True, ((0, n // 2),)), (True, ((0, n),))):
                    self.assertEqual(fast.encode(text, special, plain), ref.encode(text, special, plain), (pre, text[:40]))

    def test_threads(self):
        ref, fast = self.pair("qwen35")
        texts = ["".join(random.Random(k).choice(ALPHABET) for _ in range(500)) for k in range(8)]
        want = [ref.encode(t) for t in texts]
        wrong = []

        def work(k):
            for _ in range(40):
                if fast.encode(texts[k]) != want[k]:
                    wrong.append(k)
        threads = [threading.Thread(target=work, args=(k,)) for k in range(8)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        self.assertEqual(wrong, [])

    def test_errors(self):
        self.assertIn("unknown pre-tokenizer", N.beside_engine(ENGINE, tables(self.data), "other")[1])
        self.assertIsNone(N.beside_engine(ENGINE, {**tables(self.data), "vocab.json": b"{"}, "qwen35")[0])
        _, fast = self.pair("qwen35")
        with self.assertRaises(UnicodeEncodeError):
            fast.encode("\ud800")


if __name__ == "__main__":
    unittest.main()
