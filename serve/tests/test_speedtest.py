"""The speed test: its plan, texts, measuring, storage, the page's requests and the server that steps aside for it."""
from __future__ import annotations

import http.client
import json
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from serve.engine import lifeline
from serve.engine.errors import EngineDied, ModelBusy
from serve.engine.mock import MockEngine
from serve.frontend import ChatTemplate
from serve.handler import serve
from serve.router import Router
from serve.service import Service
from serve.setup.catalog import MODELS
from serve.speedtest import __main__ as program, live, plan, run, store, texts
from serve.speedtest.measure import Client, Stopped, measure
from serve.tests import test_router
from serve.util.text import ByteTokenizer

FLASH, QWEN4, MISTRAL = "qwen3.8-flash-next", "qwen4-35b-a3b", "mistral-5-nano"


def config(**engine) -> dict:
    return {"version": 2, "engine": {"kv-resident": "auto", "conversation-cache-mib": 8192, "conversation-cache-dynamic": True,
                                     "conversation-cache-disk-mib": 1000, **engine},
            "models": [{"model": f"models/{MODELS[FLASH].file}", "alias": FLASH, "max-context": 262144, "parallel": 4,
                        "slot-full-context": True, "kv-ram-mib": 6336, "vision": "dynamic"},
                       {"model": f"models/{MODELS[QWEN4].file}", "alias": QWEN4, "max-context": 1048576, "parallel": 4, "ple-io": "ram",
                        "dflash2": "models/qwen4-dflash2"},
                       {"model": "models/other.basalt", "max-context": 8192, "idle_sleep": 60}]}


class Kept(unittest.TestCase):
    """A place of its own for the runs."""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        for where in (store.modelfile,):
            p = mock.patch.object(where, "cache_root", return_value=self.root)
            p.start()
            self.addCleanup(p.stop)


class Asking(Kept):
    def read(self, **data):
        return plan.Ask.read({"models": {FLASH: 65536}, "slots": [4, 1], **data}, config())

    def test_steps_and_repetitions(self):
        ask = self.read(models={QWEN4: 100000}, shortest=2048)
        self.assertEqual(ask.lengths(QWEN4), [2048, 4096, 16384, 65536, 100000])
        self.assertEqual([ask.repeats(n) for n in (1024, 262144, 1 << 20)], [3, 2, 1])
        self.assertEqual(self.read(repeat=1).repeats(1024), 1)
        self.assertEqual(self.read().slots, [1, 4])

    def test_what_is_refused(self):
        for data in ({"models": {}}, {"models": {"x": 4096}}, {"models": {FLASH: 1 << 20}}, {"models": {"other.basalt": 16384}},
                     {"models": {FLASH: True}}, {"slots": []}, {"slots": [9]}, {"slots": [0]}, {"slots": ["1"]}, {"texts": []},
                     {"texts": ["poems"]}, {"texts": [[]]}, {"texts": ["own"]}, {"texts": ["own"], "own": "../x"}, {"repeat": 0},
                     {"ram_gib": -1}, {"ram_gib": "8"}, {"keep_free_gib": None}, {"shortest": 128}, {"shortest": 100000}):
            with self.subTest(data), self.assertRaises(ValueError):
                self.read(**data)

    def test_ram_limit(self):
        self.assertEqual(self.read().limit(100), 96)
        self.assertEqual(self.read(ram_gib=60).limit(100), 60)
        self.assertEqual(self.read(ram_gib=60).limit(40), 36)
        self.assertEqual(self.read(keep_free_gib=8).limit(4), 0)


class Planning(Kept):
    def combo(self, alias, slots, longest, free, raw=None, **more):
        raw = raw or config()
        return plan.combo(raw, alias, slots, plan.Ask.read({"models": {alias: longest}, "slots": [slots], **more}, raw), free)

    def test_the_configs_own_settings_when_the_ram_is_enough(self):
        c = self.combo(FLASH, 4, 65536, 120)
        self.assertEqual((len(c.loads), c.left_out), (1, []))
        self.assertEqual((c.loads[0].change, c.loads[0].status, c.loads[0].context), ({}, "ok", 262144))

    def test_full_chats_get_a_pool_that_holds_them(self):
        c = self.combo(FLASH, 8, 262144, 120)
        self.assertEqual(c.loads[0].change, {"parallel": 8, "kv-ram-mib": 25344})

    def test_a_small_ram_leaves_the_cache_and_then_the_long_prompts_out(self):
        c = self.combo(FLASH, 4, 262144, 76)
        self.assertEqual(c.loads[0].lengths, [1024, 4096, 16384, 65536])
        self.assertEqual(c.loads[0].status, "tight")
        self.assertIsNone(c.loads[0].change["conversation-cache-dynamic"])
        self.assertEqual([x["n"] for x in c.left_out], [262144])
        self.assertGreater(c.left_out[0]["need"], 72)
        self.assertEqual(self.combo(FLASH, 4, 4096, 40).loads, [])

    def test_the_table_moves_to_the_ssd_for_the_longest_only(self):
        c = self.combo(QWEN4, 8, 1 << 20, 116)
        self.assertEqual([x.lengths for x in c.loads], [[1024, 4096, 16384, 65536, 262144], [1 << 20]])
        self.assertNotIn("ple-io", c.loads[0].change)
        self.assertEqual(c.loads[1].change["ple-io"], "direct")
        self.assertNotIn("kv-ram-mib", c.loads[1].change)               # the engine's own: every slot's full K/V
        self.assertAlmostEqual(c.loads[1].need, 107.7, delta=1)

    def test_only_the_longest_give_up_the_second_copy_of_the_experts(self):
        raw = config()
        raw["models"] = [{"model": f"models/{MODELS[MISTRAL].file}", "alias": MISTRAL, "max-context": 1048576, "parallel": 4,
                          "slot-full-context": True, "kv-ram-mib": 5376}]
        c = self.combo(MISTRAL, 8, 1 << 20, 108, raw)
        self.assertEqual([x.lengths for x in c.loads], [[1024, 4096, 16384, 65536, 262144], [1 << 20]])
        self.assertEqual([len(x.notes) for x in c.loads], [0, 1])

    def test_slots_that_share_a_context_get_their_own_for_long_prompts(self):
        short, long = self.combo(QWEN4, 4, 65536, 120).loads[0], self.combo(QWEN4, 4, 1 << 20, 120).loads[0]
        self.assertEqual((short.context, short.change), (262144, {}))
        self.assertEqual((long.context, long.change["slot-full-context"]), (1 << 20, True))

    def test_a_model_setup_does_not_know(self):
        c = self.combo("other.basalt", 2, 4096, 8)
        self.assertEqual((c.loads[0].status, c.loads[0].need, c.loads[0].change), ("unknown", None, {"parallel": 2}))

    def test_the_engines_reserve_follows_a_smaller_one(self):
        self.assertEqual(self.combo(FLASH, 1, 1024, 120, config(**{"ram-reserve-mib": 8192})).loads[0].change["ram-reserve-mib"], 4096)

    def test_the_config_of_a_start(self):
        raw = config()
        load = self.combo(QWEN4, 8, 1 << 20, 116).loads[1]
        out = plan.config_for(raw, Path("/base"), load)
        self.assertEqual(raw, config())
        entry = out["models"][0]
        self.assertEqual((len(out["models"]), entry["alias"], entry["parallel"], entry["ple-io"]), (1, QWEN4, 8, "direct"))
        self.assertTrue(all(Path(entry[k]).is_absolute() for k in ("model", "dflash2")))
        self.assertNotIn("conversation-cache-disk-mib", out["engine"])
        self.assertNotIn("server", out)
        other = plan.config_for(raw, Path("/base"), self.combo("other.basalt", 1, 1024, 8).loads[0])
        self.assertNotIn("idle_sleep", other["models"][0])

    def test_time_from_earlier_tests(self):
        raw, ask = config(), plan.Ask.read({"models": {FLASH: 1024}, "slots": [1], "repeat": 2}, config())
        found = plan.combos(raw, ask, 120)
        before = plan.earlier([{"config": {"raw": raw}, "ask": {"models": {FLASH: 1024}}, "loads": [{"alias": FLASH, "load_s": 20}, {"alias": FLASH, "load_s": None}],
                                "results": [{"alias": FLASH, "slots": 1, "n": 1024, "took": 50}]}])
        self.assertEqual(plan.duration(raw, plan.missing(ask, found), before), 20 + plan.WARM_S + 100)
        self.assertEqual(plan.duration(raw, plan.missing(ask, found, {(FLASH, 1, "prose", 1024, i) for i in range(2)}), before), 0)


class Texts(Kept):
    def test_pieces_differ_and_have_the_size(self):
        source = texts.Texts()
        for kind in ("json", "pattern", "code"):
            a, b = source.piece(kind, 5000), source.piece(kind, 5000)
            self.assertEqual((len(a), len(b)), (5000, 5000))
            self.assertNotEqual(a[:200], b[:200])

    def test_more_than_the_text_has(self):
        name = texts.keep_own("a.txt", "0123456789" * 150)
        self.assertEqual(len(texts.Texts(name).piece("own", 4000)), 4000)

    def test_own_texts(self):
        self.assertEqual(texts.keep_own("C:\\x\\..\\my notes?.md", "x" * 2000), "my notes_.md")
        self.assertEqual(texts.own_texts(), ["my notes_.md"])
        for name in ("", "../x", "a/b", ".hidden"):
            with self.assertRaises(ValueError):
                texts.own_file(name)
        with self.assertRaises(ValueError):
            texts.keep_own("a.txt", "short")

    def test_prose_needs_its_download(self):
        with self.assertRaisesRegex(ValueError, "not downloaded"):
            texts.Texts().piece("prose", 100)


class Storing(Kept):
    def new(self, state="done"):
        return run.new(config(), Path("/configs/my.json"), plan.Ask({FLASH: 1024}, [1]), state)

    def test_a_run_keeps_the_whole_config(self):
        found = store.load(self.new()["id"])
        self.assertEqual((found["config"]["name"], found["config"]["raw"]), ("my.json", config()))

    def test_two_in_one_second_and_the_newest_first(self):
        ids = [self.new()["id"] for _ in range(3)]
        self.assertEqual(len(set(ids)), 3)
        self.assertEqual({r["id"] for r in store.runs()}, set(ids))

    def test_a_run_whose_process_is_gone_is_stopped(self):
        found = self.new("running")
        self.assertEqual(store.load(found["id"])["state"], "running")
        with self.assertRaises(ValueError):
            store.delete(found["id"])
        store.save({**found, "pid_time": found["pid_time"] - 100})
        self.assertEqual(store.load(found["id"])["state"], "stopped")
        store.delete(found["id"])
        self.assertEqual(store.runs(), [])

    def test_only_a_runs_own_name(self):
        for bad in ("..", "", None, "20260101-000000/..", "../20260101-000000", ["x"]):
            with self.subTest(bad), self.assertRaises(ValueError):
                store.delete(bad)

    def test_an_ended_run_is_read_once_for_the_list(self):
        raw = config()
        ids = [run.new(raw, Path("a.json"), plan.Ask.read({"models": {FLASH: 1024}, "slots": [1]}, raw), "done")["id"] for _ in range(3)]
        tests = live.SpeedTests(None, "engine")
        self.assertEqual([x["id"] for x in tests._lines()], sorted(ids, reverse=True))
        with mock.patch.object(store, "load", side_effect=AssertionError("read again")):
            self.assertEqual(len(tests._lines()), 3)
        found = store.load(ids[0])
        found["results"].append({})
        time.sleep(.02)
        store.save(found)
        self.assertEqual({x["id"]: x["results"] for x in tests._lines()}[ids[0]], 1)
        store.delete(ids[1])
        self.assertEqual(len(tests._lines()), 2)
        self.assertEqual([r["id"] for r in store.runs(1)], [max(ids[0], ids[2])])

    def test_medians(self):
        one = {"alias": "a", "slots": 1, "text": "prose", "n": 1024, "prompt": 1000, "prefill": 1, "first": 1, "last": 2, "next": 1}
        rows = run.summary({"results": [{**one, "decode": d} for d in (10, None, 30)]})
        self.assertEqual((rows[0]["decode"], rows[0]["reps"]), (20, 3))

    def test_times_as_people_say_them(self):
        for s, said in ((.1, "0.10 s"), (6.553, "6.55 s"), (15.12, "15.1 s"), (59.94, "59.9 s"), (59.96, "1 min 00 s"), (903, "15 min 03 s"),
                        (3599.4, "59 min 59 s"), (3599.7, "1 h 00 min"), (3725, "1 h 02 min"), (None, "-")):
            self.assertEqual(run.clock(s), said)


class Measuring(unittest.TestCase):
    """Against this server's own API, with the mock engine behind it."""

    def setUp(self):
        tok = ByteTokenizer()
        self.svc = Service(MockEngine(tok, "Thinking.</think>" + "word " * 40, max_context=1 << 16), tok,
                           ChatTemplate.from_file(test_router.TEMPLATE), model_name="m")
        self.httpd = serve(Router([self.svc]), port=0)
        self.addCleanup(self.httpd.server_close)
        self.addCleanup(self.httpd.shutdown)
        self.client = Client(self.httpd.server_address[1], "m")

    def test_prompts_have_the_length(self):
        for tokens in (600, 3000):
            text, n = self.client.prompt(texts.Texts(), "json", tokens, "Go on.")
            self.assertEqual(n, self.client.count(text))
            self.assertTrue(tokens - max(8, tokens // 500) <= n <= tokens, (n, tokens))

    def test_a_measurement(self):
        parts = []
        got = measure(self.client, texts.Texts(), "json", texts.KINDS["json"], 2, 2000, lambda part, **known: parts.append((part, known.get("read"))))
        self.assertEqual([p for p, _ in parts], ["first", "first", "next", "next"])
        self.assertIsNone(parts[0][1])                                                 # nothing is read yet
        self.assertAlmostEqual(parts[1][1] / got["prefill"], 1, delta=.15)                         # the count takes a prompt with thinking
        self.assertEqual(parts[2][1], got["prefill"])
        self.assertGreater(got["reply"], 0)
        self.assertGreater(got["prefill"], 0)
        self.assertLessEqual(got["first_of_all"], got["first"])
        self.assertLessEqual(got["first"], got["last"])
        self.assertLessEqual(got["prompt"], 2000)

    def test_when_all_prompts_are_read(self):
        heard, begins = [], {"a": 0, "b": .2}                            # the first reply is over before the second begins

        def ask(chat, tokens, t0, begun):
            time.sleep(begins[chat])
            begun(begins[chat])
            return chat
        with mock.patch.object(self.client, "ask", ask):
            self.assertEqual(self.client.together(["a", "b"], 1, heard.append), ["a", "b"])
        self.assertEqual(heard, [.2])

    def test_an_error_is_told(self):
        with self.assertRaisesRegex(RuntimeError, "."):
            self.client.together([[{"role": "user", "content": "x" * (1 << 17)}]], 10)

    def test_a_stop_ends_the_requests(self):
        self.client.stop()
        with self.assertRaises(Stopped):
            self.client.count("x")

    def test_speed_while_all_write(self):
        def reply(t0, t1, n):
            return {"parts": [(t0 + i * (t1 - t0) / 100, "ab", True) for i in range(101)], "n": n}
        self.assertAlmostEqual(self.client.speed([reply(0, 10, 101), reply(5, 15, 101)], False), 20, delta=.5)
        self.assertIsNone(self.client.speed([reply(0, 1, 9), reply(1, 2, 9)], False))


class Aside(test_router.Base):
    def test_the_model_ends_for_the_job_and_comes_back(self):
        self.chat("A")
        self.events.clear()
        inside, go = threading.Event(), threading.Event()

        def job():
            self.events.append(("job", ""))
            inside.set()
            go.wait(10)
        self.router.step_aside(job, "busy with a test")
        self.assertTrue(inside.wait(10))
        status, reply = self.chat("A")
        self.assertEqual(status, 503)
        self.assertIn("busy with a test", reply)
        with self.assertRaises(ModelBusy):
            self.router.step_aside(job, "another")
        go.set()
        self.wait_until(lambda: self.order(("start", "end", "job")) == [("end", "A"), ("job", ""), ("start", "A")])
        self.wait_until(lambda: self.router.swap is None)
        self.assertEqual(self.chat("B")[0], 200)

    def test_running_requests_end_first_and_it_can_be_called_off(self):
        self.engines["A"].release.clear()
        out = {}
        self.chat_later("A", out)
        self.wait_until(lambda: self.engines["A"].generating)
        ran = []
        turn = self.router.step_aside(lambda: ran.append(1), "busy")
        self.assertTrue(self.router.call_off(turn))
        self.engines["A"].release.set()
        self.wait_until(lambda: out)
        self.assertEqual((out["A"][0], ran, self.chat("A")[0]), (200, [], 200))

    def test_nothing_is_loaded_after_it_when_nothing_was(self):
        done = threading.Event()
        self.router.step_aside(done.set, "busy")
        self.assertTrue(done.wait(10))
        self.wait_until(lambda: not self.router.refusing)
        self.assertEqual(self.order(), [])
        self.assertEqual(self.chat("B")[0], 200)

    def test_a_job_that_fails_leaves_the_server_up(self):
        self.chat("A")

        def job():
            raise RuntimeError("no")
        self.router.step_aside(job, "busy")
        self.wait_until(lambda: self.order().count(("start", "A")) == 2)
        self.assertEqual(self.chat("A")[0], 200)

    def test_a_stop_meanwhile_stays_a_stop(self):
        self.chat("A")
        inside, go = threading.Event(), threading.Event()
        self.router.step_aside(lambda: (inside.set(), go.wait(10)), "busy")
        inside.wait(10)
        self.router.refusal = "the server is stopping"
        self.router.refuse()
        go.set()
        self.wait_until(lambda: self.router.swap is None)
        self.assertTrue(self.router.refusing)
        self.assertEqual(self.order().count(("start", "A")), 1)


class OneModel(test_router.Base):
    NAMES = ("A",)

    def test_it_loads_again(self):
        self.engines["A"].up = True
        self.router.step_aside(lambda: None, "busy")
        self.wait_until(lambda: self.order() == [("end", "A"), ("start", "A")])


class FromThePage(Kept):
    """The page's requests, with a small program in the test's place."""

    def setUp(self):
        super().setUp()
        settings = SimpleNamespace(in_use=lambda: (config(), Path("/configs/my.json"), True), ram=lambda: {"total": 128, "free": 60, "held": 50}, tune_command=lambda: "tune it")
        self.router = Router([SimpleNamespace(loaded=lambda: False, engine=None, model="m", stop=lambda: None)])
        self.router.settings = settings
        self.tests = self.router.speedtests = live.SpeedTests(self.router, "engine")
        self.ask = {"models": {FLASH: 4096}, "slots": [1], "texts": ["json"]}

    def program(self, text):
        real = lifeline.popen
        return mock.patch.object(live.lifeline, "popen", lambda cmd, **kw: real([sys.executable, "-c", text, cmd[-1]], **{**kw, "env": None}))

    def test_what_the_page_shows(self):
        v = self.tests.answer("", {})
        self.assertEqual([m["alias"] for m in v["models"]], [FLASH, QWEN4, "other.basalt"])
        self.assertEqual((v["config"], v["running"], v["runs"]), ("my.json", None, []))
        json.dumps(v)

    def test_the_live_view(self):
        self.assertEqual(self.tests.answer("live", {}), {"running": None, "engine": None})
        found = run.new(config(), Path("a.json"), plan.Ask.read(self.ask, config()))
        self.tests.id = found["id"]
        self.assertEqual(self.tests.answer("live", {})["engine"], None)                 # no server under test yet
        tok = ByteTokenizer()
        svc = Service(MockEngine(tok, "word " * 40, max_context=1 << 16), tok, ChatTemplate.from_file(test_router.TEMPLATE), model_name="m")
        httpd = serve(Router([svc]), port=0)
        self.addCleanup(httpd.server_close)
        self.addCleanup(httpd.shutdown)
        found["now"] = {"step": "measuring", "port": httpd.server_address[1]}
        store.save(found)
        seen = self.tests.answer("live", {})
        self.assertEqual((seen["running"]["now"]["step"], seen["engine"]["state"], seen["engine"]["slots"]), ("measuring", "idle", []))
        with svc.status_lock:
            svc.status.update(busy=True, started=time.time(), first_token=None, prompt_tokens=100, generated=0)
        svc.engine.progress = (40, 100)
        slot = self.tests.answer("live", {})["engine"]["slots"][0]
        self.assertEqual((slot["state"], slot["prefill_done"], slot["prompt_tokens"]), ("prefill", 40, 100))
        json.dumps(seen)

    def test_the_loaded_models_ram_counts(self):
        p = self.tests.answer("plan", self.ask)
        self.assertEqual((p["free"], p["limit"], p["combos"][0]["loads"][0]["status"]), (110, 106, "ok"))
        json.dumps(p)

    def test_a_test_that_dies_is_failed_with_its_last_words(self):
        with self.program("import sys; print('no such thing'); sys.exit(3)"):
            run_id = self.tests.answer("start", self.ask)["id"]
            self.assertTrue(self.tests.ended.wait(20))
        found = self.tests.answer("run", {"id": run_id})
        self.assertEqual((found["state"], found["problems"][0]["text"]), ("failed", "no such thing"))
        self.assertIsNone(self.tests.running())

    def test_a_stop_closes_its_input(self):
        with self.program("import sys; sys.stdin.read()"):
            run_id = self.tests.answer("start", self.ask)["id"]
            end = time.time() + 10
            while self.tests.proc is None and time.time() < end:
                time.sleep(.01)
            self.assertEqual(self.tests.running()["id"], run_id)
            with self.assertRaises(ModelBusy):
                self.tests.answer("start", self.ask)
            with self.assertRaises(ModelBusy):
                self.tests.answer("delete", {"id": run_id})
            self.tests.answer("stop", {})
            self.assertTrue(self.tests.ended.wait(20))
        self.assertEqual(store.load(run_id)["state"], "stopped")
        self.assertEqual(self.tests.answer("delete", {"id": run_id})["runs"], [])

    def test_over_http(self):
        svc = Service(MockEngine(ByteTokenizer(), "hi"), ByteTokenizer(), ChatTemplate.from_file(test_router.TEMPLATE), model_name="m")
        self.router.services = [svc]
        self.router.front = self.router.current = self.router.last = svc
        httpd = serve(self.router, port=0)
        self.addCleanup(httpd.server_close)
        self.addCleanup(httpd.shutdown)

        def call(method, path, body=None, origin=None):
            c = http.client.HTTPConnection("127.0.0.1", httpd.server_address[1], timeout=20)
            try:
                c.request(method, path, json.dumps(body) if body is not None else None,
                          {**({"Content-Type": "application/json"} if body is not None else {}), **({"Origin": origin} if origin else {})})
                r = c.getresponse()
                return r.status, r.read().decode()
            finally:
                c.close()
        self.assertIn("speedtest.js", call("GET", "/speedtest")[1])
        self.assertIn("settings.js", call("GET", "/settings")[1])
        self.assertEqual(json.loads(call("GET", "/v1/speedtest")[1])["config"], "my.json")
        self.assertEqual(call("GET", "/v1/speedtest/run?id=..")[0], 400)
        self.assertEqual(call("POST", "/v1/speedtest/start", self.ask, "http://elsewhere")[0], 403)
        self.router.running = 1                         # the test waits for it
        self.assertEqual(call("POST", "/v1/speedtest/start", self.ask)[0], 200)
        chat = {"messages": [{"role": "user", "content": "hi"}]}
        for path, body in (("/v1/chat/completions", chat), ("/v1/settings/apply", {}), ("/v1/ram/free", {})):
            status, reply = call("POST", path, body)
            self.assertEqual(status, 503)
            self.assertIn("a speed test is running", reply)
        self.assertEqual(call("POST", "/v1/speedtest/start", self.ask)[0], 409)
        self.assertEqual(call("POST", "/v1/speedtest/stop", {})[0], 200)
        self.router.running = 0
        self.assertEqual(call("POST", "/v1/chat/completions", chat)[0], 200)

    def test_stopped_while_requests_still_run(self):
        self.router.running = 1
        run_id = self.tests.answer("start", self.ask)["id"]
        self.assertTrue(self.tests.running()["waiting"])
        self.tests.answer("stop", {})
        self.assertTrue(self.tests.ended.is_set())
        self.assertEqual((store.load(run_id)["state"], self.router.refusing), ("stopped", False))

    def test_prose_is_asked_for_first(self):
        with self.assertRaisesRegex(ValueError, "not downloaded"):
            self.tests.answer("start", {**self.ask, "texts": ["prose"]})
        self.assertEqual(store.runs(), [])

    def test_unknown_requests(self):
        for what in ("close", "_work", "x"):
            with self.assertRaises(ValueError):
                self.tests.answer(what, {})


class Terminal(Kept):
    def ask(self, *words):
        return program.asked(program.parser().parse_args(["--engine-bin", "e", *words]), config())

    def test_the_words(self):
        ask = self.ask("--model", f"{QWEN4}=1M", "--model", FLASH, "--slots", "8,1", "--to", "16K", "--text", "code,json")
        self.assertEqual((ask.models, ask.slots, ask.texts), ({QWEN4: 1 << 20, FLASH: 16384}, [1, 8], ["code", "json"]))
        self.assertEqual(self.ask("--to", "64K").models["other.basalt"], 8192)

    def test_a_text_file(self):
        file = self.root / "notes.txt"
        file.write_text("words and more " * 100)
        ask = self.ask("--text-file", str(file))
        self.assertEqual((ask.texts, ask.own), (["own"], "notes.txt"))

    def test_wrong_words(self):
        for words in (["--slots", "a"], ["--model", "x"]):
            with self.subTest(words), self.assertRaises(ValueError):
                self.ask(*words)


if __name__ == "__main__":
    unittest.main()
