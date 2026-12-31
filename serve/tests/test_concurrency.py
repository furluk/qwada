"""Requests served at once: the mock engine's batch slots, first-come admission, cancel and stop strings per slot."""
from array import array
import json
import socket
import queue
import threading
import time
import unittest
import urllib.request
from pathlib import Path

from serve.config import build_parser, model_settings
from serve.engine.mock import MockEngine
from serve.engine.process import ProcessEngine
from serve.engine.slots import AdmissionQueue, ControlQueue, common_start, joint_group
from serve.frontend import ChatTemplate
from serve.handler import serve
from serve.service import Service
from serve.util.text import ByteTokenizer

TEMPLATE = Path(__file__).resolve().parents[1] / "chat_template.jinja"


class CheckedThread(threading.Thread):
    """Propagate worker errors and unfinished work to the test thread."""

    def __init__(self, job, index, results):
        super().__init__(daemon=True)
        self.job, self.index, self.results = job, index, results
        self.error = None

    def run(self):
        try:
            self.results[self.index] = self.job()
        except BaseException as exc:
            self.error = exc

    def join(self, timeout=None):
        super().join(timeout)
        if self.is_alive():
            raise TimeoutError(f"request worker {self.index} did not finish within {timeout}s")
        if self.error is not None:
            error, self.error = self.error, None
            raise error


class Slots(unittest.TestCase):
    """A server over MockEngine(batch=N); each script is chosen by the first word of the user's message."""
    N = 2
    Engine = MockEngine

    def start(self, scripts, n=None, delay=0.02, **kw):
        tok = ByteTokenizer()
        words = list(scripts)
        self.engine = self.Engine(tok, ["t</think>\n\n" + scripts[w] for w in words], batch=n or self.N, delay_s=delay,
                                 route=lambda ids: next((i for i, w in enumerate(words)
                                                         if w.encode() in bytes(x & 255 for x in ids)), 0), **kw)
        self.svc = Service(self.engine, tok, ChatTemplate.from_file(TEMPLATE))
        self.httpd = serve(self.svc, port=0)
        self.port = self.httpd.server_address[1]
        self.addCleanup(self.httpd.server_close)
        self.addCleanup(self.httpd.shutdown)

    def post(self, path, body, headers=None):
        req = urllib.request.Request(f"http://127.0.0.1:{self.port}{path}", data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json", **(headers or {})})
        with urllib.request.urlopen(req, timeout=15) as r:
            return json.loads(r.read())

    def get(self, path):
        with urllib.request.urlopen(f"http://127.0.0.1:{self.port}{path}", timeout=10) as r:
            return json.loads(r.read())

    def chat(self, word, **extra):
        out = self.post("/v1/chat/completions", {"model": "qwada", "messages": [{"role": "user", "content": word}],
                                                 "max_tokens": 200, **extra})
        return out["choices"][0]["message"]["content"]

    def run_all(self, jobs):
        res = [None] * len(jobs)
        ts = [CheckedThread(f, i, res) for i, f in enumerate(jobs)]
        for t in ts:
            t.start()
            self.addCleanup(t.join, 20)
        return ts, res

    def wait_for(self, cond, what, timeout=5.0):
        end = time.time() + timeout
        while not cond():
            self.assertLess(time.time(), end, what)
            time.sleep(0.01)


class WorkerReliability(unittest.TestCase):
    def test_worker_exception_reaches_join(self):
        def fail():
            raise ValueError("worker failed")
        worker = CheckedThread(fail, 0, [None])
        worker.start()
        with self.assertRaisesRegex(ValueError, "worker failed"):
            worker.join(5)

    def test_unfinished_worker_fails_join(self):
        gate = threading.Event()
        worker = CheckedThread(gate.wait, 0, [None])
        worker.start()
        try:
            with self.assertRaisesRegex(TimeoutError, "did not finish"):
                worker.join(0.01)
        finally:
            gate.set()
            worker.join(5)


class Concurrent(Slots):
    def test_openai_and_anthropic_run_together(self):
        self.start({"red": "Red answer.", "blue": "Blue answer."})
        def anth():
            out = self.post("/v1/messages", {"model": "qwada", "max_tokens": 200,
                                             "messages": [{"role": "user", "content": "blue"}]})
            return "".join(b.get("text", "") for b in out["content"])
        ts, res = self.run_all([lambda: self.chat("red"), anth])
        for t in ts:
            t.join(10)
        self.assertEqual(res[0].strip(), "Red answer.")
        self.assertEqual(res[1].strip(), "Blue answer.")
        self.assertEqual(self.engine.peak, 2)

    def test_more_requests_than_slots_wait_in_order(self):
        self.start({"go": "Done."}, delay=0.03)
        ts, res = [], []
        for i in range(5):
            t, r = self.run_all([lambda i=i: self.chat(f"go {i}")])
            ts += t
            res.append(r)
            self.wait_for(lambda i=i: len(self.engine.requests) + len(self.engine.admission) > i, "arrival")
        self.wait_for(lambda: self.get("/metrics")["live"]["slots"]["queue_depth"] == 3, "three wait")
        live = self.get("/metrics")["live"]
        self.assertEqual((live["slots"]["active"], live["slots"]["total"], live["queued"]), (2, 2, 3))
        for t in ts:
            t.join(10)
        self.assertTrue(all(r[0] and "Done." in r[0] for r in res))
        self.assertEqual(self.engine.peak, 2)
        order = [bytes(x & 255 for x in p).decode(errors="replace") for p, _ in self.engine.requests]
        self.assertEqual([next(c for c in o if c.isdigit()) for o in order], list("01234"))
        live = self.get("/metrics")["live"]["slots"]
        self.assertEqual((live["active"], live["queue_depth"]), (0, 0))

    def test_slots_endpoint_lists_every_slot(self):
        self.start({"go": "Done."}, n=3)
        self.assertEqual([s["id"] for s in self.get("/slots")], [0, 1, 2])
        self.assertEqual(self.get("/props")["total_slots"], 3)

    def test_sampling_stays_with_its_request(self):
        self.start({"a": "One.", "b": "Two."})
        ts, _ = self.run_all([lambda: self.chat("a", temperature=0.0), lambda: self.chat("b", temperature=0.9, top_k=5)])
        for t in ts:
            t.join(10)
        by = {bytes(x & 255 for x in p).decode(errors="replace"): s for p, s in self.engine.requests}
        self.assertEqual(sorted(s.get("temperature") for s in by.values()), [0.0, 0.9])
        self.assertEqual({k: s.get("top_k") for k, s in by.items() if s.get("top_k")}.__len__(), 1)

    def test_stop_strings_are_per_request(self):
        self.start({"alpha": "keep going STOP and more text", "beta": "keep going STOP and more text"})
        ts, res = self.run_all([lambda: self.chat("alpha", stop=["STOP"]), lambda: self.chat("beta")])
        for t in ts:
            t.join(10)
        self.assertEqual(res[0].strip(), "keep going")
        self.assertIn("and more text", res[1])


class Drafting(MockEngine):
    """The mock engine with a DONE line's draft counts, as ProcessEngine keeps them."""

    def generate(self, ids, max_new, sampling, cancel, embeddings=None):
        try:
            yield from super().generate(ids, max_new, sampling, cancel, embeddings)
        finally:
            self.last = {"generated": 3, "prompt_tokens": len(ids), "decode_ms": 30.0, "drafts_offered": 40,
                         "drafts_accepted": 30}


class SlotRows(Slots):
    """/slots and /metrics live.queue: the request on each slot and the ones waiting."""
    N = 3

    def busy_rows(self, count, what):
        self.wait_for(lambda: sum(r["is_processing"] for r in self.get("/slots")) == count, what)
        return [r for r in self.get("/slots") if r["is_processing"]]

    def test_each_slot_names_its_request(self):
        self.start({"go": "word " * 80}, delay=0.03)
        ts, _ = self.run_all([lambda: self.chat("go a", model="qwada"),
                              lambda: self.post("/v1/messages", {"model": "qwada", "max_tokens": 200,
                                                                 "messages": [{"role": "user", "content": "go b"}]})])
        self.wait_for(lambda: sum(r["state"] == "decoding" and r["generated"] > 0 for r in self.get("/slots")) == 2,
                      "both decoding")
        rows = self.get("/slots")
        busy = [r for r in rows if r["is_processing"]]
        self.assertEqual(sorted(r["id"] for r in busy), sorted(set(r["id"] for r in busy)))
        self.assertEqual(sorted((r["api"], r["model"]) for r in busy), [("anthropic", "qwada"), ("openai", "qwada")])
        for r in busy:
            self.assertEqual(r["state"], "decoding")
            self.assertEqual(r["max_tokens"], 200)
            self.assertGreaterEqual(r["ttft_s"], 0.0)
            self.assertGreater(r["prompt_tokens"], 0)
            self.assertEqual(r["prefill_done"], r["prompt_tokens"])
            self.assertGreaterEqual(r["tok_s"], 0.0)
            self.assertGreaterEqual(r["ctx_used"], r["prompt_tokens"] + 1)
            self.assertEqual(r["n_ctx"], self.engine.max_context)
        idle = next(r for r in rows if not r["is_processing"])
        self.assertEqual((idle["state"], idle["api"], idle["model"], idle["tok_s"], idle["generated"], idle["prompt_tokens"]),
                         ("idle", None, None, 0.0, 0, 0))
        self.assertEqual((idle["max_tokens"], idle["ttft_s"], idle["draft_len"], idle["reused"]), (None,) * 4)
        for t in ts:
            t.join(10)
        self.assertTrue(all(r["state"] == "idle" for r in self.get("/slots")))

    def test_generating_while_a_later_request_waits(self):
        self.start({"go": "word " * 80}, n=2, delay=0.03)
        ts, _ = self.run_all([lambda: self.chat("go a"), lambda: self.chat("go b"), lambda: self.chat("go c")])
        self.wait_for(lambda: self.get("/metrics")["live"]["queued"] >= 1 and
                      sum(r["state"] == "decoding" for r in self.get("/slots")) == 2, "two decoding, one waiting")
        self.assertEqual(self.get("/metrics")["live"]["state"], "generating")
        for t in ts:
            t.join(20)

    def test_a_slot_reads_before_it_decodes(self):
        self.start({"go": "word " * 5}, delay=0.2)
        ts, _ = self.run_all([lambda: self.chat("go slowly")])
        reading = self.busy_rows(1, "one slot busy")[0]
        self.assertEqual((reading["state"], reading["generated"]), ("prefill", 0))
        self.assertGreater(reading["prompt_tokens"], 0)
        self.assertEqual(reading["ctx_used"], reading["prompt_tokens"])
        self.wait_for(lambda: self.get("/slots")[reading["id"]]["state"] == "decoding", "first token")
        for t in ts:
            t.join(10)

    def test_an_idle_slot_keeps_the_last_requests_context_and_drafts(self):
        self.Engine = Drafting
        self.start({"go": "word " * 20}, delay=0.03)
        ts, res = self.run_all([lambda: self.chat("go a")])
        slot = self.busy_rows(1, "one slot busy")[0]["id"]
        ts[0].join(10)
        kept = self.get("/slots")[slot]
        self.assertEqual((kept["state"], kept["drafts_offered"], kept["drafts_accepted"]), ("idle", 40, 30))
        self.assertGreater(kept["ctx_used"], 20)
        row = self.svc.history[-1]
        self.assertEqual(kept["last_reply"]["generated"], row["output_tokens"])
        self.assertGreaterEqual(kept["last_reply"]["max_tokens"], row["output_tokens"])
        self.assertIsNone(self.get("/slots")[(slot + 1) % 3]["last_reply"])
        self.assertEqual(self.get("/slots")[(slot + 1) % 3]["drafts_offered"], None)

    def test_waiting_requests_are_listed_oldest_first(self):
        # Keep both request waves inside the HTTP deadline.
        self.start({"go": "word " * 60}, n=2, delay=0.03)
        ts = []
        for i, kind in enumerate(("openai", "anthropic", "openai", "anthropic")):
            job = (lambda i=i: self.chat(f"go {i}", model="qwada", max_tokens=80)) if kind == "openai" else \
                  (lambda i=i: self.post("/v1/messages", {"model": "qwada", "max_tokens": 80,
                                                          "messages": [{"role": "user", "content": f"go {i}"}]}))
            t, _ = self.run_all([job])
            ts += t
            self.wait_for(lambda i=i: len(self.engine.requests) + len(self.engine.admission) > i, "arrival")
            time.sleep(0.05)
        self.wait_for(lambda: len(self.get("/metrics")["live"]["queue"]) == 2, "two wait")
        live = self.get("/metrics")["live"]
        self.assertEqual(live["queued"], 2)
        q = live["queue"]
        self.assertEqual([(w["api"], w["model"]) for w in q], [("openai", "qwada"), ("anthropic", "qwada")])
        for w in q:
            self.assertEqual(set(w), {"api", "model", "prompt_tokens", "waited_s"})
            self.assertGreater(w["prompt_tokens"], 0)
            self.assertGreaterEqual(w["waited_s"], 0.0)
        self.assertGreaterEqual(q[0]["waited_s"], q[1]["waited_s"])
        self.assertEqual(len([r for r in self.get("/slots") if r["is_processing"]]), 2)
        for t in ts:
            t.join(15)
        self.assertEqual(self.get("/metrics")["live"]["queue"], [])


class Leaving(Slots):
    def stream(self, word):
        s = socket.create_connection(("127.0.0.1", self.port), timeout=10)
        body = json.dumps({"model": "qwada", "messages": [{"role": "user", "content": word}], "max_tokens": 200, "stream": True})
        s.sendall((f"POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\n"
                   f"Content-Length: {len(body)}\r\n\r\n{body}").encode())
        return s

    def test_a_client_that_leaves_frees_its_slot_for_the_next(self):
        self.start({"long": "word " * 100, "next": "Next reply."}, n=2, delay=0.02)
        a, b = self.stream("long a"), self.stream("long b")
        self.wait_for(lambda: self.engine.busy == 2, "both slots busy")
        ts, res = self.run_all([lambda: self.chat("next")])
        self.wait_for(lambda: len(self.engine.admission) == 1, "third request waits")
        a.recv(512)
        a.close()
        ts[0].join(10)
        self.assertIn("Next reply.", res[0])
        b.close()
        self.wait_for(lambda: self.engine.busy == 0, "all slots freed")
        self.assertEqual(self.get("/metrics")["live"]["slots"]["active"], 0)

    def test_a_request_that_leaves_the_queue_is_forgotten(self):
        self.start({"long": "word " * 100}, n=2, delay=0.02)
        a, b, c = self.stream("long a"), self.stream("long b"), self.stream("long c")
        self.wait_for(lambda: len(self.engine.admission) == 1, "queued")
        c.close()
        self.wait_for(lambda: len(self.engine.admission) == 0, "dropped from the queue")
        a.close()
        b.close()
        self.wait_for(lambda: self.engine.busy == 0, "all slots freed")


class Admission(unittest.TestCase):
    def test_first_come_first_served(self):
        q = AdmissionQueue()
        a, b = q.join(), q.join()
        self.assertFalse(q.may_go(b))
        self.assertTrue(q.may_go(a))
        q.leave(a)
        self.assertTrue(q.may_go(b))

    def test_overtaking_is_bounded(self):
        q = AdmissionQueue(overtake_max=2)
        head = q.join()
        rest = [q.join() for _ in range(3)]
        self.assertEqual([q.may_go(w, hit=True) for w in rest], [True, True, False])
        self.assertFalse(q.may_go(rest[0]))             # without a hit it still waits its turn
        self.assertTrue(q.may_go(head))


class ControlLines(unittest.TestCase):
    """The order in which waiting requests get the engine's control lines."""

    def test_first_come_first_served(self):
        q = ControlQueue()
        a, b = q.join(q.arrive(), 10), q.join(q.arrive(), 1)
        self.assertIs(q.next(), a)
        q.leave(a, took=True)
        self.assertIs(q.next(), b)

    def test_a_request_that_waits_again_keeps_its_place(self):
        q = ControlQueue()
        first, second = q.arrive(), q.arrive()
        q.join(second, 10)
        again = q.join(first, 10)
        self.assertIs(q.next(), again)

    def test_a_read_that_gave_way_lets_shorter_prompts_pass_up_to_half_its_length(self):
        q = ControlQueue()
        long, near, *short = (q.arrive() for _ in range(5))
        q.join(near, 80)
        first, second, third = (q.join(a, 20) for a in short)
        read = q.join(long, 100, gave_way=True)
        for s in (first, second):
            self.assertIs(q.next(), s)
            q.leave(s, took=True)
        self.assertIs(q.next(), read)       # 40 of 50 are used: the third one waits
        q.leave(read, took=True)
        self.assertIsNot(q.next(), third)

    def test_common_start(self):
        a = array("i", range(1000))
        for n in (0, 1, 2, 499, 999, 1000):
            self.assertEqual(common_start(a, a[:n] + array("i", [-1] * 5)), n)
        self.assertEqual(common_start(a, a[:7]), 7)
        self.assertEqual(common_start(array("i"), a), 0)

    def test_a_read_that_gave_way_goes_on_when_the_shorter_one_left(self):
        q = ControlQueue()
        long, short = q.arrive(), q.arrive()
        s1 = q.join(short, 10)
        read = q.join(long, 100, gave_way=True)
        q.leave(s1)
        self.assertIs(q.next(), read)

    def engine(self):
        e = ProcessEngine.__new__(ProcessEngine)
        e.__dict__.update(slot_cv=threading.Condition(), turns=ControlQueue(), ctl=threading.Lock())
        e.alive = lambda: True
        return e

    def wait_all(self, e, n, cancelled=()):
        """n requests that wait one after another while the lines are held past the waiters' own timeouts."""
        got, cancels, threads = [], [threading.Event() for _ in range(n)], []

        def request(i):
            turn = e._take_control(cancels[i], 100, e.turns.arrive())
            try:
                while True:
                    next(turn)
            except StopIteration as end:
                if end.value:
                    got.append(i)
                    time.sleep(0.02)
                    e.ctl.release()
        e.ctl.acquire()
        for i in range(n):
            threads.append(threading.Thread(target=request, args=(i,)))
            threads[-1].start()
            end = time.time() + 5
            while e.waiting <= i and time.time() < end:
                time.sleep(0.005)
        for i in cancelled:
            cancels[i].set()
        time.sleep(1.2)
        e.ctl.release()
        for t in threads:
            t.join(10)
        self.assertEqual(e.waiting, 0)
        self.assertFalse(e.ctl.locked())
        return got

    def test_waiters_get_the_lines_in_arrival_order(self):
        self.assertEqual(self.wait_all(self.engine(), 8), list(range(8)))

    def test_a_cancelled_waiter_leaves_the_queue(self):
        self.assertEqual(self.wait_all(self.engine(), 5, cancelled=(0, 2)), [1, 3, 4])

    def test_a_request_whose_client_left_never_gets_the_lines(self):
        e, cancel = self.engine(), threading.Event()
        cancel.set()
        with self.assertRaises(StopIteration) as end:
            next(e._take_control(cancel, 100, e.turns.arrive()))
        self.assertIsNone(end.exception.value)
        self.assertEqual(e.waiting, 0)
        self.assertFalse(e.ctl.locked())


class JointReads(unittest.TestCase):
    """Waiting prompts read together with the one whose turn it is."""

    def group(self, first, lens, rows=2048, slots=8):
        q, free, back = ControlQueue(), list(range(slots)), []
        turns = [q.join(q.arrive(), n, prompt=[0] * n, wants_slot=True) for n in lens]

        def place(p):
            if not free:
                return None
            b = free.pop(0)
            return b, len(p), lambda: back.append(b)
        return [turns.index(t) for t in joint_group(first, q.turns, rows, place)], back

    def test_takes_the_waiting_prompts_in_order_up_to_the_limit(self):
        self.assertEqual(self.group(400, [400, 300, 900, 40]), ([0, 1, 2, 3], []))
        self.assertEqual(self.group(400, [400, 300, 900, 500, 40]), ([0, 1, 2], [3]))

    def test_a_much_longer_prompt_waits_for_its_own_read(self):
        self.assertEqual(self.group(100, [100, 401, 100]), ([0], [1]))

    def test_a_short_or_too_long_prompt_reads_alone(self):
        self.assertEqual(self.group(64, [100]), ([], []))
        self.assertEqual(self.group(3000, [100]), ([], []))

    def test_nobody_takes_a_slot_past_a_request_that_needs_one(self):
        self.assertEqual(self.group(100, [100, 100, 100], slots=2), ([0, 1], []))
        q = ControlQueue()
        q.join(q.arrive(), 100, wants_slot=True)                    # an image request
        q.join(q.arrive(), 100, prompt=[0] * 100, wants_slot=True)
        self.assertEqual(joint_group(100, q.turns, 2048, lambda p: self.fail("placed")), [])

    def engine(self, answer, lines=()):
        e = ProcessEngine.__new__(ProcessEngine)
        e.batch = 4
        e.__dict__.update(slot_cv=threading.Condition(), turns=ControlQueue(), ctl=threading.Lock(), lines=queue.Queue(),
                          admission=AdmissionQueue(), slot_busy=[True, False, False, False], slot_order=[0, 1, 2, 3],
                          slot_held=[[] for _ in range(4)], slot_turn=[0] * 4, slot_used=[0.0] * 4,
                          info={"joint_rows": 2048},
                          max_context=4096, sent=[])
        e.alive = lambda: True

        def send(*parts):
            e.sent.append("".join(p if isinstance(p, str) else e._ids_text(p) for p in parts))
            for x in (*lines, answer):
                e.lines.put(x)
        e._send = send
        return e

    def test_each_request_gets_its_slot_and_figures(self):
        e = self.engine("BREAD 500.0 0:0:79 2:10:59", lines=("RESUME 0", "ERR a prompt that was refused"))
        e.slot_held[2] = [7] * 10
        t1 = e.turns.join(e.turns.arrive(), 60, prompt=[7] * 60, wants_slot=True)
        t2 = e.turns.join(e.turns.arrive(), 50, prompt=[8] * 50, wants_slot=True)
        self.assertEqual(e._read_joint(0, [1] * 80), (0, 500.0))
        self.assertEqual((t1.slot, t1.read), (2, (10, 500.0)))      # the slot that held its start
        self.assertEqual((t2.slot, t2.read), (1, None))             # not in the answer: its own BGEN reads it
        self.assertEqual([len(h) for h in e.slot_held], [79, 0, 59, 0])
        self.assertEqual(e.sent[0].split(":")[0], "BREAD 0")
        self.assertEqual(e.slot_busy, [True, True, True, False])

    def test_a_follow_up_counts_only_what_its_conversation_lacks(self):
        e = self.engine("BREAD 500.0 0:1500:1599 2:1500:1599")
        e.slot_held[3] = [1] * 1500 + [2] * 300                     # its last turn, then a reply it is not sent back with
        e.slot_held[2] = [5] * 1500 + [2] * 300
        e.slot_turn = [0, 0, 1500, 1500]
        t = e.turns.join(e.turns.arrive(), 1600, prompt=[5] * 1600, wants_slot=True)
        self.assertEqual(e._read_joint(0, [1] * 1600), (1500, 500.0))
        self.assertEqual((t.slot, t.read), (2, (1500, 500.0)))      # its conversation's slot

    def test_an_engine_without_joint_reads_gets_no_command(self):
        e = self.engine("")
        e.info = {}
        e.turns.join(e.turns.arrive(), 50, prompt=[8] * 50, wants_slot=True)
        self.assertIsNone(e._read_joint(0, [1] * 80))
        self.assertEqual(e.sent, [])

    def test_a_request_cancelled_while_waiting_gives_its_slot_back(self):
        e, cancel = self.engine(""), threading.Event()
        e.ctl.acquire()
        turn = e._take_control(cancel, 50, e.turns.arrive(), prompt=[8] * 50, wants_slot=True)
        th = threading.Thread(target=lambda: self.assertRaises(StopIteration, next, turn))
        th.start()
        end = time.time() + 5
        while not e.waiting and time.time() < end:
            time.sleep(0.005)
        with e.slot_cv:
            e.turns.turns[0].slot, e.slot_busy[1] = 1, True
        cancel.set()
        th.join(10)
        self.assertEqual((e.waiting, e.slot_busy[1]), (0, False))


class ParallelOption(unittest.TestCase):
    def parse(self, *argv):
        return model_settings(build_parser(), list(argv))[0]

    def test_default_is_one_and_adds_no_engine_flag(self):
        a, _, file_engine, cli_engine = self.parse("--mock-engine")
        self.assertFalse(a.parallel)
        self.assertNotIn("--batch", file_engine + cli_engine)
        _, _, _, cli_engine = self.parse("--mock-engine", "--parallel", "1")
        self.assertNotIn("--batch", cli_engine)

    def test_maps_to_the_engine_batch(self):
        _, _, _, cli_engine = self.parse("--mock-engine", "--parallel", "4")
        self.assertEqual(cli_engine[:2], ["--batch", "4"])

    def test_range(self):
        for bad in ("0", "9", "x"):
            with self.assertRaises(SystemExit):
                self.parse("--mock-engine", "--parallel", bad)

    def test_config_file_server_section(self):
        import tempfile
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "c.json"
            p.write_text(json.dumps({"models": [{"model": "m", "parallel": 3}]}))
            a, _, file_engine, cli_engine = self.parse("--config", str(p))
            self.assertEqual((a.parallel, file_engine[:2], "--batch" in cli_engine), (3, ["--batch", "3"], False))
            _, _, file_engine, cli_engine = self.parse("--config", str(p), "--parallel", "2")
            self.assertEqual(cli_engine[:2], ["--batch", "2"])
            p.write_text(json.dumps({"models": [{"model": "m", "parallel": 3}], "engine": {"batch": 2}}))
            with self.assertRaises(ValueError):
                self.parse("--config", str(p))


if __name__ == "__main__":
    unittest.main()
