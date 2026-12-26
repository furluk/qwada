"""serve/engine/pages.py: a request line repeats an earlier list by number, and the engine's rule gives the list back."""
from __future__ import annotations

import io
import random
import threading
import unittest
from array import array
from types import SimpleNamespace

from serve.engine.pages import TokenPages, plain_ids, shared_start
from serve.engine.process import ProcessEngine


class Engine:
    """The engine's side (src/program/serve/token_pages.hpp)."""

    def __init__(self, count):
        self.pages = [[] for _ in range(count)]

    def take(self, text):
        if not text.startswith("^"):
            return [int(x) for x in text.split(",")]
        to, start, keep, tail = text[1:].split(":")
        assert int(keep) <= len(self.pages[int(start)])
        ids = self.pages[int(start)][:int(keep)] + [int(x) for x in tail.split(",") if x]
        assert ids
        self.pages[int(to)] = ids
        return ids


class SharedStart(unittest.TestCase):
    def test_lengths_around_a_step(self):
        for n in (0, 1, 7, 8, 9, 16, 17):
            a = list(range(n))
            self.assertEqual(shared_start(a, a + [1], 8), n)
            self.assertEqual(shared_start(a + [1], a + [2, 3], 8), n)
            self.assertEqual(shared_start(a, list(a), 8), n)


class Pages(unittest.TestCase):
    def test_a_conversation_sends_only_its_new_tokens(self):
        p, e = TokenPages(4), Engine(4)
        ids = list(range(5000))
        self.assertEqual(e.take(p.encode(ids)), ids)
        more = ids + [7] * 30
        text = p.encode(more)
        self.assertLess(len(text), 100)
        self.assertEqual(e.take(text), more)
        self.assertEqual(p.encode(more).split(":")[2:], ["5030", ""])      # the same again: no token

    def test_a_short_list_goes_as_it_is(self):
        self.assertEqual(TokenPages(4).encode([1, 2, 3]), "1,2,3")
        self.assertEqual(TokenPages(0).encode([5] * 2000), plain_ids([5] * 2000))

    def test_conversations_that_share_a_start_keep_their_own_pages(self):
        p, e, start = TokenPages(4), Engine(4), [1] * 3000
        talks = [start + [k] * 3000 for k in (2, 3, 4)]
        for t in talks:
            self.assertEqual(e.take(p.encode(t)), t)
        for t in talks:
            text = p.encode(t + [9])
            self.assertLess(len(text), 40)
            self.assertEqual(e.take(text), t + [9])

    def test_random_conversations_arrive_unchanged(self):
        r, p, e = random.Random(1), TokenPages(3), Engine(3)
        talks = [[r.randrange(50) for _ in range(r.randrange(900, 4000))] for _ in range(5)]
        for _ in range(400):
            k = r.randrange(5)
            t = talks[k][:r.randrange(1, len(talks[k]) + 1)] if r.random() < .3 else talks[k]
            talks[k] = t = t + [r.randrange(50) for _ in range(r.choice((0, 1, 40, 1500)))]
            self.assertEqual(e.take(p.encode(t)), t)
            self.assertEqual(e.pages, [page.tolist() for page in p.pages])
            if len(t) > 9000:
                talks[k] = t[:2000]

    def test_a_list_and_an_array_give_the_same_text(self):
        a, b, ids = TokenPages(2), TokenPages(2), list(range(3000))
        for more in ([], [1, 2], [3] * 40):
            ids = ids + more
            self.assertEqual(a.encode(ids), b.encode(array("i", ids)))

    def test_a_list_changed_by_its_owner_leaves_the_page_alone(self):
        for ids in ([3] * 2000, array("i", [3] * 2000)):
            p, e = TokenPages(2), Engine(2)
            e.take(p.encode(ids))
            ids[5] = 4
            self.assertEqual(e.take(p.encode(ids)), list(ids))

    def test_the_engine_line(self):
        eng = ProcessEngine.__new__(ProcessEngine)
        eng.wlock, eng.proc = threading.Lock(), SimpleNamespace(stdin=io.StringIO())
        eng._send("GEN 5 ", [1] * 1500)                     # an engine without pages
        eng.pages = TokenPages(2)
        eng._send("BREAD", " 0:", [1] * 1500, " 1:", [1] * 1501)
        lines = eng.proc.stdin.getvalue().splitlines()
        self.assertEqual(lines[0], "GEN 5 " + plain_ids([1] * 1500))
        self.assertEqual(lines[1], f"BREAD 0:^0:0:0:{plain_ids([1] * 1500)} 1:^0:0:1500:1")


if __name__ == "__main__":
    unittest.main()
