"""qwada setup: what settings take, the config they make, the steps after it, and the page's server."""
import contextlib
import io
import json
import sys
import tempfile
import threading
import time
import unittest
import urllib.error
import urllib.request
from dataclasses import replace
from http.server import ThreadingHTTPServer
from pathlib import Path
from unittest import mock

import psutil

from serve.config import build_parser, load_config_file
from serve.setup import __main__ as command
from serve.setup import plan, steps, web
from serve.setup.catalog import MODELS
from serve.setup.machine import Card, Machine

FLASH, QWEN4, MISTRAL = "qwen3.8-flash-next", "qwen4-35b-a3b", "mistral-5-nano"
BIG = Machine(128, 100, [Card(0, "RTX 4090", 24)], windows=True)


class Folder(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)
        self.config = self.dir / "conf.json"

    def setup_of(self, *keys, **shared):
        return plan.Setup(self.config, self.dir / "models", {k: plan.model_defaults(MODELS[k]) for k in keys},
                          plan.SharedSettings(**shared))

    def touch(self, *names):
        for name in names:
            path = self.dir / "models" / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(b"x")


class Choices(Folder):
    def test_the_table_goes_to_ram_where_there_is_room(self):
        for free, want in ((125, True), (90, False)):
            done = plan.decided(self.setup_of(FLASH), replace(BIG, free_ram=free))
            self.assertIs(done.models[FLASH].table_in_ram, want)
        self.assertFalse(plan.decided(self.setup_of(MISTRAL), BIG).models[MISTRAL].table_in_ram)

    def test_qwen4s_drafter_follows_its_table(self):
        self.assertEqual(plan.decided(self.setup_of(QWEN4), BIG).models[QWEN4].drafter, "dflash2")
        self.assertEqual(plan.decided(self.setup_of(QWEN4), replace(BIG, free_ram=30)).models[QWEN4].drafter, "pack")

    def test_the_conversation_cache_takes_what_the_largest_model_leaves(self):
        self.assertEqual(plan.decided(self.setup_of(QWEN4), BIG).shared.cache_ram_mib, 8192)
        need = plan.total(plan.ram_uses(MODELS[MISTRAL], plan.model_defaults(MODELS[MISTRAL]), 0, False, plan.RESERVE))
        tight = replace(BIG, free_ram=need + plan.SPARE + 3)
        self.assertEqual(plan.decided(self.setup_of(QWEN4, MISTRAL), tight).shared.cache_ram_mib, 2048)

    def test_what_was_given_stays(self):
        s = self.setup_of(QWEN4, cache_ram_mib=0)
        s.models[QWEN4] = replace(s.models[QWEN4], table_in_ram=False, drafter="dflash2", kv="fp16", kv_ram_mib=512)
        done = plan.decided(s, BIG)
        self.assertEqual(done.models, s.models)
        self.assertEqual(done.shared, s.shared)

    def test_memory_says_whether_it_fits(self):
        status = lambda m: plan.memory(FLASH, plan.decided(self.setup_of(FLASH), m), m).status
        self.assertEqual(status(BIG), "ok")
        self.assertEqual(status(replace(BIG, free_ram=50)), "close")
        self.assertEqual(status(Machine(64, 60, BIG.cards)), "over")

    def test_memory_adds_up(self):
        done = plan.decided(self.setup_of(QWEN4), BIG)
        mem = plan.memory(QWEN4, done, BIG)
        self.assertAlmostEqual(mem.ram_total, sum(v for _, v in mem.ram))
        self.assertAlmostEqual(sum(v for _, v in mem.vram), 24)
        # two of four slots' K/V at 128K tokens
        self.assertAlmostEqual(dict(mem.ram)["Long conversations (K/V)"], 2 * 131072 * 10560 / 2**30, places=1)

    def test_short_contexts_stay_on_the_card(self):
        s = self.setup_of(QWEN4)
        s.models[QWEN4].context = 16384
        mem = plan.memory(QWEN4, plan.decided(s, BIG), BIG)
        self.assertIn("K/V", dict(mem.vram))
        self.assertNotIn("Long conversations (K/V)", dict(mem.ram))

    def test_checks(self):
        self.assertEqual(plan.check(self.setup_of(*MODELS)), [])
        self.assertTrue(plan.check(self.setup_of()))
        for name, value in (("slots", 9), ("slots", 0), ("context", 262145), ("context", 100), ("image_tokens", 99999), ("kv", "q2"),
                            ("drafter", "dflash2"), ("video_tokens", 1), ("kv_ram_mib", -1)):
            s = self.setup_of(FLASH)
            setattr(s.models[FLASH], name, value)
            self.assertEqual(len(plan.check(s)), 1, (name, value))
        for shared in ({"port": 0}, {"host": " "}, {"idle_sleep": -1}):
            self.assertEqual(len(plan.check(self.setup_of(FLASH, **shared))), 1, shared)

    def test_windows_is_told_about_paging(self):
        said = lambda m, **shared: " ".join(plan.warnings(self.setup_of(QWEN4, **shared), m, 0, 1))
        self.assertIn(plan.PAGING, said(BIG))
        self.assertNotIn(plan.PAGING, said(BIG, exclusive_cuda=True))
        linux = replace(BIG, windows=False)
        self.assertNotIn(plan.PAGING, said(linux))
        self.assertIn("Windows only", said(linux, exclusive_cuda=True))
        self.assertIn("--api-key", said(linux, host="0.0.0.0"))


class ConfigFile(Folder):
    def test_a_new_file_reads_back_the_same(self):
        self.touch(*(m.file for m in MODELS.values()), "qwen4-dflash2/config.json", "qwen4-dflash2/model.safetensors")
        done = plan.decided(self.setup_of(*MODELS, idle_sleep=300, exclusive_cuda=True, port=9000, allowed_hosts=["a", "b"]), BIG)
        plan.write_config(self.config, plan.make_config(done))
        load_config_file(str(self.config), build_parser())           # every name and value is one the server takes
        back = plan.read_setup(self.config, done.models_dir, plan.load(self.config))
        self.assertEqual(back.shared, done.shared)
        for key in MODELS:
            self.assertEqual(replace(back.models[key], video_tokens=0), replace(done.models[key], video_tokens=0), key)

    def test_a_file_keeps_its_other_settings(self):
        raw = {"version": 2, "models": [{"model": "models/" + MODELS[QWEN4].file, "alias": "mine", "exp": "a=1", "kv": "fp16", "parallel": 2},
                                        {"model": "else.basalt"}],
               "engine": {"adapt-swaps": 160, "kv-resident": "auto"}, "server": {"cors-origin": ["x"]}}
        setup = plan.read_setup(self.config, self.dir / "models", raw)
        self.assertEqual(list(setup.models), [QWEN4])
        setup.models[QWEN4].slots = 3
        new = plan.make_config(plan.decided(setup, BIG), raw)
        entry = new["models"][0]
        self.assertEqual((entry["alias"], entry["exp"], entry["kv"], entry["parallel"]), ("mine", "a=1", "fp16", 3))
        self.assertEqual(new["models"][1], raw["models"][1])
        self.assertEqual(new["engine"]["adapt-swaps"], 160)
        self.assertEqual(new["server"], raw["server"])

    def test_a_model_elsewhere_stays_there(self):
        other = self.dir / "elsewhere" / MODELS[FLASH].file
        other.parent.mkdir()
        other.write_bytes(b"x")
        raw = {"version": 2, "models": [{"model": "elsewhere/" + MODELS[FLASH].file, "alias": FLASH}]}
        self.config.write_text(json.dumps(raw))
        setup = plan.decided(plan.read_setup(self.config, self.dir / "models", raw), BIG)
        self.assertEqual(steps.missing(setup), ([], 0))
        self.assertEqual(plan.make_config(setup, raw)["models"][0]["model"], raw["models"][0]["model"])

    def test_shared_contexts_are_read_by_the_slot(self):
        raw = {"version": 2, "models": [{"model": MODELS[QWEN4].file, "parallel": 4, "max-context": 1048576}]}
        self.assertEqual(plan.read_setup(self.config, self.dir, raw).models[QWEN4].context, 262144)

    def test_the_old_file_is_kept(self):
        for n in range(3):
            backup = plan.write_config(self.config, {"n": n})
        self.assertEqual(backup.name, "conf.json.bak1")
        self.assertEqual([json.loads((self.dir / f).read_text())["n"] for f in ("conf.json.bak", "conf.json.bak1", "conf.json")], [0, 1, 2])

    def test_wrong_kinds_are_refused(self):
        good = plan.as_json(self.setup_of(FLASH))
        self.assertEqual(plan.from_json(json.loads(json.dumps(good))), self.setup_of(FLASH))
        for change in ({"slots": "4"}, {"slots": True}, {"kv": 8}, {"context": 1.5}):
            bad = json.loads(json.dumps(good))
            bad["models"][FLASH].update(change)
            with self.assertRaises(ValueError, msg=change):
                plan.from_json(bad)
        with self.assertRaises(ValueError):
            plan.from_json({**good, "models": {"other": {}}})


class Steps(Folder):
    def test_only_what_is_missing(self):
        s = self.setup_of(FLASH, QWEN4)
        s.models[QWEN4].drafter = "dflash2"
        todo, size = steps.missing(s)
        self.assertEqual(len(todo), 6)                               # a pack; a source, two tensor sets, the build, the drafter
        self.assertGreater(size, 130e9)
        self.touch(MODELS[FLASH].file, "sub/" + MODELS[QWEN4].file)
        todo, _ = steps.missing(s)
        self.assertEqual([x.title for x in todo], ["Download Qwen4-35B-A3B's DFlash2 drafter"])

    def wait(self, job):
        end = time.time() + 20
        while job.state == "running" and time.time() < end:
            time.sleep(.02)
        return job.state

    def test_a_job_runs_its_parts_in_order(self):
        seen = []
        step = lambda n: steps.Step(f"s{n}", [sys.executable, "-c", f"print('line {n}')"], done=lambda: seen.append(n))
        job = steps.Job([lambda: [step(1), step(2)], lambda: [step(len(seen) + 1)]])
        self.assertEqual(self.wait(job), "done")
        self.assertEqual(seen, [1, 2, 3])
        self.assertIn("line 2", job.lines)
        self.assertEqual({s["state"] for s in job.status()["steps"]}, {"done"})

    def test_a_failed_step_ends_the_job(self):
        never = steps.Step("never", ["no such program"])
        job = steps.Job([lambda: [steps.Step("bad", [sys.executable, "-c", "print('why'); raise SystemExit(3)"]), never]])
        self.assertEqual(self.wait(job), "failed")
        self.assertEqual(job.error, "bad: why")
        self.assertEqual([s["state"] for s in job.status()["steps"]], ["failed", "waiting"])

    def test_a_stopped_job_does_not_finish_its_step(self):
        done = []
        code = "import subprocess, sys; print(subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(30)']).pid); sys.stdin.read(); " \
               "import time; time.sleep(30)"
        job = steps.Job([lambda: [steps.Step("long", [sys.executable, "-uc", code], done=lambda: done.append(1))]])
        while len(job.lines) < 2:
            time.sleep(.02)
        job.stop()
        job.proc.wait(10)

        def runs(pid):
            try:
                return psutil.Process(pid).status() != psutil.STATUS_ZOMBIE     # ended, but its new parent has not asked
            except psutil.NoSuchProcess:
                return False
        for _ in range(100):
            if not runs(int(job.lines[1])):
                break
            time.sleep(.05)
        self.assertFalse(runs(int(job.lines[1])))       # what the step started ends with it
        self.assertEqual((job.state, done), ("stopped", []))


class Page(Folder):
    def setUp(self):
        super().setUp()
        with mock.patch.object(web, "read_machine", return_value=replace(BIG)):
            self.page = web.Page("bin/qwada", self.dir, self.setup_of(QWEN4))
        same = mock.patch.object(Machine, "refresh")                    # not the free RAM of the PC that runs the test
        same.start()
        self.addCleanup(same.stop)
        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), web.handler(self.page))
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()
        self.addCleanup(self.httpd.server_close)
        self.addCleanup(self.httpd.shutdown)

    def call(self, path, body=None, token=None):
        r = urllib.request.Request(f"http://127.0.0.1:{self.httpd.server_address[1]}{path}", json.dumps(body).encode() if body is not None else None,
                                   {"X-Setup-Token": self.page.token if token is None else token})
        try:
            with urllib.request.urlopen(r) as f:
                return f.status, f.read()
        except urllib.error.HTTPError as e:
            with e:
                return e.code, e.read()

    def test_other_pages_cannot_use_it(self):
        self.assertEqual(self.call("/api/start", token="no")[0], 404)
        self.assertEqual(self.call("/api/run", {"setup": plan.as_json(self.page.setup)}, token="")[0], 403)
        self.assertFalse(self.config.exists())

    def test_files(self):
        self.assertIn(b"setup.js", self.call("/")[1])
        self.assertEqual(self.call("/web/setup.js")[0], 200)
        for path in ("/web/../plan.py", "/web/%2e%2e/handler.py", "/web/none.js", "/web/fonts/../app.js"):
            self.assertEqual(self.call(path)[0], 404, path)

    def test_plan_then_run(self):
        start = json.loads(self.call("/api/start")[1])
        self.assertEqual([m["key"] for m in start["models"]], list(MODELS))
        answer = json.loads(self.call("/api/plan", start["setup"])[1])
        self.assertEqual((answer["errors"], answer["exists"], answer["models"][QWEN4]["status"]), ([], False, "ok"))
        self.assertFalse(self.config.exists())
        code, body = self.call("/api/run", {"setup": start["setup"]})
        self.assertEqual(code, 200, body)
        self.assertIn("--config conf.json", json.loads(body)["command"])
        self.assertEqual(plan.load(self.config)["models"][0]["alias"], QWEN4)

    def test_the_file_dialog(self):
        (self.dir / "sub").mkdir()
        (self.dir / ".hidden").mkdir()
        (self.dir / "a.json").write_text('{"version": 2, "models": []}')
        (self.dir / "b.json").write_text('{"version": 3}')
        d = json.loads(self.call("/api/files", {"folder": str(self.dir / "gone" / "x")})[1])
        self.assertEqual((d["folder"], d["parent"], d["configs"]), (str(self.dir), str(self.dir.parent), ["a.json"]))
        self.assertIn("sub", d["folders"])
        self.assertNotIn(".hidden", d["folders"])
        self.assertIsNone(json.loads(self.call("/api/files", {"folder": self.dir.anchor})[1])["parent"])
        self.assertEqual(self.call("/api/files", {"folder": "."}, token="no")[0], 403)

    def test_a_bad_setting_writes_nothing(self):
        setup = plan.as_json(self.page.setup)
        setup["models"][QWEN4]["slots"] = 99
        self.assertTrue(json.loads(self.call("/api/plan", setup)[1])["errors"])
        self.assertEqual(self.call("/api/run", {"setup": setup})[0], 400)
        self.assertFalse(self.config.exists())


class Terminal(Folder):
    def run_it(self, *argv):
        out = io.StringIO()
        with mock.patch.object(command, "read_machine", return_value=replace(BIG)), contextlib.redirect_stdout(out), contextlib.redirect_stderr(out):
            try:
                code = command.main(["--engine-bin", "qwada", "--base", str(self.dir), "--config", "conf.json", "--models-dir", "models", *argv])
            except SystemExit as e:
                code = e.code
        return code, out.getvalue()

    def test_dry_run_changes_nothing(self):
        code, out = self.run_it("--model", QWEN4, "--slots", "2", "--dry-run")
        self.assertEqual(code, 0, out)
        self.assertIn('"parallel": 2', out)
        self.assertFalse(self.config.exists())

    def test_flags_change_an_existing_file(self):
        self.assertEqual(self.run_it("--model", QWEN4)[0], 0)
        code, out = self.run_it("--context", "65536", "--exclusive-cuda")
        self.assertEqual(code, 0, out)
        raw = plan.load(self.config)
        self.assertEqual((raw["models"][0]["max-context"], raw["engine"]["exclusive-cuda"]), (65536, True))
        self.assertTrue((self.dir / "conf.json.bak").exists())

    def test_settings_out_of_range(self):
        code, out = self.run_it("--model", FLASH, "--context", "1000000")
        self.assertEqual(code, 2)
        self.assertIn("262,144", out)


if __name__ == "__main__":
    unittest.main()
