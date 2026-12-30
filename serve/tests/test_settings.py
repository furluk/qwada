"""The settings page's server side: the config file, what applies at once, reloads, and the GPU's reservation."""
import json
import re
import tempfile
import time
import unittest
import urllib.error
import urllib.request
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from serve import server
from serve.engine import gpu_claim
from serve.engine.errors import EngineStartError, ModelBusy
from serve.engine.flags import flag_value
from serve.frontend import ChatTemplate
from serve.handler import serve
from serve.router import Router
from serve.service import Service
from serve.settings import SERVER, SHOWN, Settings
from serve.setup.catalog import GIB, MODELS
from serve.setup.machine import Card, Machine
from serve.setup.plan import ModelSettings, SharedSettings
from serve.tests.test_sleep import SleepyEngine
from serve.util.text import ByteTokenizer

FLASH, QWEN4 = "qwen3.8-flash-next", "qwen4-35b-a3b"


class FakeEngine:
    """Starts, ends and the command lines it was started with."""
    asleep = False

    def __init__(self, args):
        self.spawn = ("eng", args, None, None, {})
        self.max_context, self.up, self.starts, self.refuse = 0, False, [], None

    def alive(self):
        return self.up


class FakeService:
    start_tries, vision, loading, gpu_hidden, stopped = None, None, False, None, False

    def __init__(self, name, engine):
        self.model, self.engine = name, engine

    def served_names(self):
        return [self.model]

    def loaded(self):
        return self.engine.up

    def swap_out(self):
        self.engine.up = False

    def stop(self):
        self.stopped = True

    def load(self):
        self.engine.starts.append(list(self.engine.spawn[1]))
        if self.engine.refuse and self.engine.refuse in self.engine.spawn[1]:
            raise EngineStartError("no room", None)
        self.engine.up = True


class SettingsTest(unittest.TestCase):
    CONFIG = {"version": 2,
              "models": [{"model": MODELS[FLASH].file, "alias": FLASH, "parallel": 4, "slot-full-context": True, "max-context": 65536,
                          "vision": "dynamic", "adapt-swaps": 160, "idle-sleep": 60},
                         {"model": MODELS[QWEN4].file, "alias": QWEN4, "max-context": 65536}],
              "engine": {"conversation-cache-mib": 4096}}

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.config = Path(tmp.name) / "c.json"
        self.config.write_text(json.dumps(self.CONFIG))
        self.make()

    def model_config(self, spec, engine_bin):
        return {"args": list(spec.engine_words), "engine_bin": engine_bin, "log": None, "tokenizer": {}, "model_name": spec.alias,
                "sampling": {"temperature": 1.0}, **({"vision": {"mode": spec.vision, "max_tokens": spec.vision_max_tokens}} if spec.vision else {})}

    def make(self, *argv):
        for name, value in (("model_plan", lambda *a: {"devices": "0", "cards": [{"smi": 0}]}), ("refused_flags", lambda *a: set())):
            p = mock.patch.object(server, name, side_effect=value)
            p.start()
            self.addCleanup(p.stop)
        p = mock.patch("serve.engine.modelfile.model_config", side_effect=self.model_config)
        p.start()
        self.addCleanup(p.stop)
        parts = SimpleNamespace(fail=server.fail, read_models=server.read_models, spawn_args=server.spawn_args, set_options=server.set_options,
                                model_sampling=server.model_sampling,
                                make_vision=lambda a, cfg, engine, start: SimpleNamespace(cfg=cfg.get("vision"), close=lambda: None) if cfg.get("vision") else None)
        argv = ["--config", str(self.config), "--engine-bin", "eng", *argv]
        models = server.read_models(server.build_parser(), argv, None)
        self.services = [FakeService(a.alias, FakeEngine(server.spawn_args(cfg, None))) for a, cfg in models]
        self.router = Router(self.services)
        self.addCleanup(self.stop_worker, self.router)
        parts.make_services = lambda models: [FakeService(a.alias, FakeEngine(server.spawn_args(cfg, None))) for a, cfg in models]
        self.settings = Settings(parts, self.router, argv, None, models)
        self.flash, self.qwen4 = self.services

    @staticmethod
    def stop_worker(router):
        with router.cv:
            router.stopping = True
            router.cv.notify_all()

    def load(self, svc):
        svc.load()
        self.router.current = svc

    def done(self):
        end = time.time() + 10
        while self.settings.status()["phase"] in ("waiting", "reloading") and time.time() < end:
            time.sleep(.01)
        out = self.settings.status()
        out.pop("saved"), out.pop("file")
        return out

    def test_what_the_loaded_model_would_give_back(self):
        machine = Machine(128, 20, [Card(0, "card", 24)])
        machine.refresh = lambda: None
        self.settings.machine = machine
        self.assertEqual(self.settings.ram(), {"total": 128, "free": 20, "held": 0})
        self.load(self.flash)
        planned = self.settings.ram()["held"]
        self.assertTrue(50 < planned < 108, planned)
        for peak, held in ((40, 40), (200, planned), (None, planned)):      # measured; more only while it loaded; not known
            self.flash.engine.peak_ram = lambda: peak and peak * GIB
            self.assertAlmostEqual(self.settings.ram()["held"], held)
        machine.free_ram = 100                                              # never more than is in use
        self.assertAlmostEqual(self.settings.ram()["held"], 28)

    def raw(self, name="c.json"):
        return json.loads(self.config.with_name(name).read_text())

    def edit(self, model=FLASH, **values):
        return self.settings.edit({"model": model, "values": {k.replace("__", "-"): v for k, v in values.items()}})

    def state(self):
        v = self.settings.view()
        return v["applied"], v["saved"], v["running_saved"]

    def test_view(self):
        v = self.settings.view(FLASH)
        self.assertEqual((v["values"]["slots"], v["values"]["context"], v["values"]["cache_ram_mib"]), (4, 65536, 4096))
        self.assertEqual((v["values"]["temperature"], v["defaults"]["temperature"], v["values"]["idle-sleep"]), (None, 1.0, 60))
        self.assertEqual((v["models"], v["model"], v["others"], v["command"], v["reload"]), ([FLASH, QWEN4], FLASH, [], None, False))
        self.assertEqual(self.state(), (True, True, True))

    def test_an_edit_changes_the_draft_only(self):
        self.load(self.flash)
        v = self.edit(temperature=0.25, slots=2)
        self.assertEqual((v["values"]["temperature"], v["values"]["slots"], v["reload"]), (0.25, 2, True))
        self.assertEqual(self.state(), (False, False, True))
        self.assertEqual((self.raw(), hasattr(self.flash, "sampling_defaults")), (self.CONFIG, False))
        self.assertFalse(self.edit(slots=4)["reload"])
        self.edit(temperature=None)                                  # back to what the file says
        self.assertEqual((self.settings.draft, self.state()), (self.CONFIG, (True, True, True)))

    def test_apply_leaves_the_file_and_save_leaves_the_engine(self):
        self.load(self.flash)
        self.edit(temperature=0.25, max__tokens=500, idle__sleep=120)
        self.assertEqual(self.settings.apply({}), {"status": "applied"})
        self.assertEqual((self.flash.sampling_defaults["temperature"], self.flash.default_max_tokens), (0.25, 500))
        self.assertEqual((self.flash.idle_sleep_s, self.qwen4.idle_sleep_s), (120, 120))
        self.assertEqual((self.qwen4.sampling_defaults["temperature"], len(self.flash.engine.starts)), (1.0, 1))
        self.assertEqual((self.raw(), self.state()), (self.CONFIG, (True, False, False)))
        self.assertFalse(self.settings.status()["saved"])
        self.assertEqual(self.settings.save({}), {"status": "saved", "name": "c.json"})
        raw = self.raw()
        self.assertEqual((raw["models"][0]["temperature"], raw["engine"]["idle-sleep"]), (0.25, 120))
        self.assertNotIn("idle-sleep", raw["models"][0])
        self.assertEqual(self.state(), (True, True, True))
        self.edit(temperature=0.5)
        self.settings.save({})
        self.assertEqual((self.flash.sampling_defaults["temperature"], self.raw()["models"][0]["temperature"]), (0.25, 0.5))
        self.assertEqual(self.state(), (False, True, False))
        self.settings.load({"config": None})                         # what runs
        self.assertEqual((self.settings.view()["values"]["temperature"], self.state()), (0.25, (True, False, False)))

    def test_an_engine_setting_reloads_when_the_running_requests_end(self):
        self.load(self.flash)
        turn = self.router.join(self.flash)
        self.edit(slots=2, image_tokens=1024)
        self.assertEqual(self.settings.apply({}), {"status": "reload"})
        time.sleep(.1)
        self.assertEqual(self.settings.status(), {"phase": "waiting", "running": 1, "saved": False, "file": "c.json"})
        self.assertEqual(len(self.flash.engine.starts), 1)
        self.edit(temperature=0.5)
        with self.assertRaises(ModelBusy):
            self.settings.apply({})
        behind = self.router.join(self.flash)                        # gets the new settings
        self.assertFalse(self.router.wait(behind, 0))
        self.router.leave(turn)
        self.assertTrue(self.router.wait(behind, 5))
        self.assertEqual(self.done(), {"phase": None})
        self.router.leave(behind)
        self.assertEqual(flag_value(self.flash.engine.starts[-1], "--batch"), "2")
        self.assertEqual(self.flash.vision.cfg["max_tokens"], 1024)
        self.settings.save({})
        entry = self.raw()["models"][0]
        self.assertEqual((entry["parallel"], entry["vision-max-tokens"], entry["adapt-swaps"]), (2, 1024, 160))
        self.assertEqual(self.raw()["models"][1], self.CONFIG["models"][1])

    def test_a_failed_reload_goes_back_and_keeps_the_draft(self):
        self.load(self.flash)
        self.flash.engine.refuse = "32768"
        self.edit(context=32768, temperature=0.5)
        self.settings.apply({})
        behind = self.router.join(self.flash)
        self.assertEqual(self.done(), {"phase": "failed", "error": "no room"})
        self.assertTrue(self.router.wait(behind, 5))
        self.router.leave(behind)
        self.assertTrue(self.flash.loaded())
        self.assertIn("65536", self.flash.engine.spawn[1])
        self.assertEqual(self.flash.sampling_defaults["temperature"], 1.0)
        self.assertEqual((self.settings.view()["values"]["context"], self.state()), (32768, (False, False, True)))
        self.flash.engine.refuse = None                              # and the page works on
        self.settings.apply({})
        self.assertEqual(self.done(), {"phase": None})
        self.assertEqual(self.state(), (True, False, False))

    def test_an_unloaded_model_takes_it_at_its_next_load(self):
        self.load(self.flash)
        self.assertFalse(self.edit(QWEN4, slots=3)["reload"])
        self.assertEqual(self.settings.apply({}), {"status": "applied"})
        self.assertEqual(self.qwen4.engine.starts, [])
        self.assertEqual(flag_value(self.qwen4.engine.spawn[1], "--batch"), "3")
        self.assertEqual(self.qwen4.engine.max_context, 65536)

    def test_exclusive_cuda_needs_no_reload(self):
        self.load(self.flash)
        hidden = []
        self.flash.hide_gpu = hidden.append
        self.assertFalse(self.edit(**{"exclusive-cuda": True})["reload"])
        self.assertEqual(self.settings.apply({}), {"status": "applied"})
        end = time.time() + 5
        while not hidden and time.time() < end:
            time.sleep(.01)
        self.assertEqual((hidden, self.flash.gpu_hidden, len(self.flash.engine.starts)), ([True], True, 1))
        self.assertIn("--exclusive-cuda", self.qwen4.engine.spawn[1])

    def test_a_switch_of_one_model(self):
        self.load(self.flash)
        self.edit(fit__max__tokens=True, thinking__loop__tokens=99, repetition__penalty=1.05)
        self.assertEqual(self.settings.apply({}), {"status": "applied"})
        self.assertEqual((self.flash.fit_max_tokens, self.flash.thinking_loop_tokens, self.flash.sampling_defaults["repetition_penalty"]), (True, 99, 1.05))
        self.assertEqual((self.qwen4.fit_max_tokens, self.qwen4.thinking_loop_tokens), (False, 256))
        self.settings.save({"name": "all"})                          # for every model, and off for one
        raw = self.raw("all.json")
        raw["engine"]["fit-max-tokens"] = raw["models"][0].pop("fit-max-tokens")
        self.config.with_name("all.json").write_text(json.dumps(raw))
        self.settings.load({"config": "all.json"})
        self.edit(QWEN4, fit__max__tokens=False)
        self.assertEqual((self.settings.view(FLASH)["values"]["fit-max-tokens"], self.settings.view(QWEN4)["values"]["fit-max-tokens"]), (True, False))
        self.assertIs(self.settings.draft["models"][1]["fit-max-tokens"], False)

    def test_the_reserves_and_the_gpu_are_every_models(self):
        self.load(self.flash)
        v = self.edit(ram_reserve_mib=0, cache_slots=8)
        self.assertEqual((v["values"]["ram_reserve_mib"], v["values"]["cache_slots"], v["reload"]), (0, 8, True))
        self.assertEqual((self.settings.draft["engine"]["ram-reserve-mib"], self.settings.draft["engine"]["conversation-cache-slots"]), (0, 8))
        self.edit(ram_reserve_mib=None, cache_slots=None)
        self.assertEqual(self.settings.draft, self.CONFIG)
        self.assertTrue(self.edit(gpu="auto")["reload"])
        self.assertEqual(self.settings.apply({}), {"status": "reload"})
        self.assertEqual(self.done(), {"phase": None})
        self.assertIsNot(self.router.services[0], self.flash)        # its engine and its telemetry have other cards

    def test_the_servers_own_settings_wait_for_a_restart(self):
        self.load(self.flash)
        v = self.edit(port=9000, host="0.0.0.0", allowed__host=["host.docker.internal:9000"], lazy=True)
        self.assertEqual((v["applied"], v["saved"], v["exposed"]), (True, False, True))
        self.assertEqual(v["restart"], ["allowed-host", "host", "lazy", "port"])
        self.assertEqual(self.settings.save({})["status"], "saved")
        self.assertEqual(self.raw()["server"], {"port": 9000, "host": "0.0.0.0", "allowed-host": ["host.docker.internal:9000"], "lazy": True})
        self.edit(temperature=0.5)
        self.settings.apply({})
        self.assertNotIn("server", {k: v for k, v in self.settings.running.items() if v})
        v = self.edit(port=8080, host="127.0.0.1", allowed__host=[], lazy=False)
        self.assertEqual((v["restart"], v["exposed"], self.settings.draft.get("server")), ([], False, None))

    def test_the_dashboard_switched_off_in_the_draft(self):
        self.assertTrue(self.settings.dashboard_off())
        on = {"local-tool-review": True, "permivox-dashboard": True}
        self.settings.draft["server"] = dict(on)
        self.assertFalse(self.settings.dashboard_off())
        for k in on:
            self.settings.draft["server"] = {**on, k: False}
            self.assertTrue(self.settings.dashboard_off())
        self.settings.fixed |= {*on}                    # the command line wins
        self.assertFalse(self.settings.dashboard_off())

    def test_what_a_restart_takes(self):
        here = str(self.config)
        self.assertEqual(self.settings.next_start(), ({"config": here, "model": None}, 8080))
        self.load(self.qwen4)
        self.edit(port=9000)
        self.assertEqual(self.settings.next_start(), ({"config": here, "model": QWEN4}, 8080))      # the file, not the draft
        self.settings.save({})
        self.assertEqual(self.settings.next_start()[1], 9000)
        other = {**self.CONFIG, "models": self.CONFIG["models"][:1]}
        self.config.with_name("d.json").write_text(json.dumps(other))
        self.settings.load({"config": "d.json"})
        self.assertEqual(self.settings.next_start()[0], {"config": str(self.config.with_name("d.json")), "model": None})
        self.config.with_name("d.json").write_text(json.dumps({**other, "server": {"prot": 1}}))
        with self.assertRaisesRegex(ValueError, "prot"):
            self.settings.next_start()

    def test_the_side_panels_changes_wait_to_be_saved(self):
        self.load(self.flash)
        self.edit(slots=2)
        self.settings.note("exclusive-cuda", True)
        self.settings.note("idle-sleep", 300)
        v = self.settings.view(FLASH)
        self.assertEqual((v["values"]["exclusive-cuda"], v["values"]["idle-sleep"], v["values"]["slots"]), (True, 300, 2))
        self.assertEqual((self.state(), self.settings.running["models"][0]["parallel"]), ((False, False, False), 4))
        self.assertTrue(all("--exclusive-cuda" in s.engine.spawn[1] for s in self.services))
        self.assertFalse(self.edit(slots=4)["reload"])
        self.assertEqual(self.state(), (True, False, False))
        self.settings.save({})
        self.assertEqual((self.raw()["engine"]["exclusive-cuda"], self.raw()["engine"]["idle-sleep"], self.state()), (True, 300, (True, True, True)))
        self.settings.note("exclusive-cuda", False)
        self.assertNotIn("--exclusive-cuda", self.flash.engine.spawn[1])

    def other(self, refuse=None, name="other.json", **engine):
        """A second config beside the first, with Qwen4 only; `refuse`: its engine does not start with this word."""
        path = self.config.with_name(name)
        path.write_text(json.dumps({"version": 2, "server": {"port": 9000}, "models": [{**self.CONFIG["models"][1], "max-context": 32768}],
                                    "engine": engine}))
        make = self.settings.server.make_services

        def refusing(models):
            out = make(models)
            for svc in out:
                svc.engine.refuse = refuse
            return out
        self.settings.server.make_services = refusing
        return path

    def test_another_config_file(self):
        path = self.other()
        self.assertEqual(self.settings.view()["files"], ["c.json", "other.json"])
        self.load(self.qwen4)
        turn = self.router.join(self.qwen4)
        v = self.settings.load({"config": "other.json"})             # it only fills the draft
        self.assertEqual((v["file"], v["model"], v["values"]["context"], v["reload"]), ("other.json", QWEN4, 32768, True))
        self.assertEqual((v["removed"], v["added"], v["restart"]), ([FLASH], [], ["port"]))
        self.assertIn(str(path), v["command"])
        self.assertEqual((self.router.services, self.state()), ([self.flash, self.qwen4], (False, True, True)))
        self.assertEqual(self.settings.apply({}), {"status": "reload"})
        behind, lost = self.router.join(self.qwen4), self.router.join(self.flash)
        unnamed = self.router.join(self.router.service_for(None), named=False)
        with self.assertRaises(ModelBusy):
            self.settings.apply({})
        self.assertFalse(self.router.wait(behind, .1))
        self.router.leave(turn)
        self.assertTrue(self.router.wait(behind, 5))
        self.assertEqual(self.done(), {"phase": None})
        new, = self.router.services
        self.assertIs(behind.svc, new)                               # the model of the same name
        self.assertTrue(self.router.wait(unnamed, 5))
        self.assertIs(unnamed.svc, new)
        self.router.leave(unnamed)
        with self.assertRaisesRegex(ValueError, "not served any more"):
            self.router.wait(lost, 5)
        self.assertEqual((new.engine.max_context, flag_value(new.engine.starts[0], "--max-context")), (0, "32768"))
        self.assertEqual((self.qwen4.stopped, self.flash.stopped, self.qwen4.loaded(), new.stopped), (True, True, False, False))
        self.router.leave(behind)
        v = self.settings.view()
        self.assertEqual((v["model"], v["applied"], v["saved"], v["restart"]), (QWEN4, True, True, ["port"]))
        late = self.router.join(self.qwen4)                          # it looked its model up before the switch
        self.assertIs(late.svc, new)
        self.router.leave(late)
        self.edit(QWEN4, temperature=0.5)
        self.settings.save({})
        self.assertEqual(self.raw("other.json")["models"][0]["temperature"], 0.5)
        self.assertEqual(self.raw(), self.CONFIG)

    def test_settings_the_page_does_not_show_are_named(self):
        self.config.with_name("more.json").write_text(json.dumps({**self.CONFIG, "engine": {**self.CONFIG["engine"], "adapt_decay": 0.95}}))
        v = self.settings.load({"config": "more.json"})
        self.assertEqual(v["others"], [{"name": "adapt-decay", "value": 0.95, "was": None}])
        self.settings.apply({})
        self.assertEqual(flag_value(self.flash.engine.spawn[1], "--adapt_decay") or flag_value(self.flash.engine.spawn[1], "--adapt-decay"), "0.95")
        self.assertEqual(self.settings.view()["others"], [])

    def test_a_config_that_does_not_start_goes_back(self):
        self.other(refuse="32768")
        self.load(self.qwen4)
        self.settings.load({"config": "other.json"})
        self.settings.apply({})
        behind = self.router.join(self.qwen4)
        self.assertEqual(self.done(), {"phase": "failed", "error": "no room"})
        self.assertTrue(self.router.wait(behind, 5))
        self.assertIs(behind.svc, self.qwen4)
        self.assertEqual((self.router.services, self.router.current), ([self.flash, self.qwen4], self.qwen4))
        self.assertEqual((self.qwen4.loaded(), self.qwen4.stopped, self.settings.running), (True, False, self.CONFIG))
        self.assertEqual((self.settings.view()["file"], self.state()), ("other.json", (False, True, True)))

    def test_an_engine_that_does_not_end_keeps_the_services(self):
        self.other()
        self.load(self.qwen4)
        self.settings.load({"config": "other.json"})
        with mock.patch.object(self.qwen4, "swap_out", side_effect=RuntimeError("stuck")):
            self.settings.apply({})
            self.assertEqual(self.done()["phase"], "failed")
        self.assertEqual((self.router.services, self.qwen4.stopped, self.flash.stopped), ([self.flash, self.qwen4], False, False))

    def test_another_config_with_nothing_loaded_loads_nothing(self):
        self.other()
        self.settings.load({"config": "other.json"})
        self.assertEqual(self.settings.apply({}), {"status": "applied"})
        new, = self.router.services
        self.assertEqual((new.engine.starts, self.router.current), ([], new))

    def test_a_config_file_that_cannot_be_used(self):
        self.config.with_name("bad.json").write_text('{"version": 2, "models": [{"model": "x", "nonsense-flag": []}], "server": {"port": "x"}}')
        self.config.with_name("kind.json").write_text(json.dumps({"version": 2, "models": [{**self.CONFIG["models"][0], "parallel": "x"}]}))
        for name in ("none.json", "../c.json", str(self.config), 7, "bad.json", "kind.json"):
            with self.assertRaises(ValueError, msg=name), mock.patch("sys.stderr"):
                self.settings.load({"config": name})
        self.assertEqual((self.settings.view()["file"], self.router.services), ("c.json", [self.flash, self.qwen4]))

    def test_save_as(self):
        self.edit(slots=2)
        self.assertEqual(self.settings.save({"name": "fast"}), {"status": "saved", "name": "fast.json"})
        self.assertEqual((self.raw("fast.json")["models"][0]["parallel"], self.raw()), (2, self.CONFIG))
        v = self.settings.view()
        self.assertEqual((v["file"], v["saved"], v["files"]), ("fast.json", True, ["c.json", "fast.json"]))
        self.assertIn("fast.json", v["command"])
        self.edit(slots=3)
        self.settings.save({})                                       # the draft belongs to the new file now
        self.assertEqual((self.raw("fast.json")["models"][0]["parallel"], self.raw()), (3, self.CONFIG))
        self.assertEqual(self.settings.save({"name": "c.json"}), {"status": "exists", "name": "c.json"})
        self.assertEqual(self.raw(), self.CONFIG)
        self.settings.save({"name": "c.json", "overwrite": True})
        self.assertEqual((self.raw()["models"][0]["parallel"], self.settings.view()["command"]), (3, None))
        self.config.with_name("tokenizer.json").write_text("{}")
        for name in ("../x", "a/b", "a\\b", "", ".", "x:y", 5, "tokenizer.json"):
            with self.assertRaises(ValueError, msg=name):
                self.settings.save({"name": name, "overwrite": True})

    def test_a_file_changed_by_someone_else_is_not_overwritten(self):
        self.edit(slots=2)
        theirs = {**self.CONFIG, "models": self.CONFIG["models"][:1]}
        self.config.write_text(json.dumps(theirs))
        self.assertTrue(self.settings.view()["outside"])
        self.assertEqual(self.settings.save({}), {"status": "changed", "name": "c.json"})
        self.assertEqual(self.raw(), theirs)
        self.settings.save({"overwrite": True})
        self.assertEqual((self.raw()["models"][0]["parallel"], self.settings.view()["outside"]), (2, False))

    def test_what_would_not_start_is_not_saved(self):
        self.edit(slots=2)
        with mock.patch.object(self.settings.server, "read_models", side_effect=server.Refused("no such pack")):
            for do in (self.settings.save, self.settings.apply):
                with self.assertRaisesRegex(ValueError, "no such pack"):
                    do({})
        self.assertEqual((self.raw(), self.settings.view()["values"]["slots"]), (self.CONFIG, 2))

    def test_bad_values_change_nothing(self):
        before = self.config.read_text()
        for model, values in ((FLASH, {"slots": 9}), (FLASH, {"slots": "2"}), (FLASH, {"gpu": "x"}), (FLASH, {"gpu": 1}), (FLASH, {"host": 1}),
                              (FLASH, {"host": " "}), (FLASH, {"port": 0}), (FLASH, {"port": True}), (FLASH, {"allowed-host": ["a b"]}), (FLASH, {"lazy": 1}),
                              (FLASH, {"fit-max-tokens": 1}), (FLASH, {"ram_reserve_mib": -1}), (FLASH, {"cache_slots": 1.5}), (FLASH, {"api-key": "x"}), (FLASH, {"temperature": "x"}),
                              (FLASH, {"exclusive-cuda": 1}), (FLASH, {"cache_ram_mib": -1}), (FLASH, {"cache_ram_mib": 1.5}), ("none", {}), (FLASH, None)):
            with self.assertRaises(ValueError, msg=values):
                self.settings.edit({"model": model, "values": values})
        self.assertEqual(self.settings.draft, self.CONFIG)
        self.edit(top__p=2)                                          # the start's own check refuses it
        with self.assertRaises(ValueError), mock.patch("sys.stderr"):
            self.settings.apply({})
        self.assertEqual(self.config.read_text(), before)
        self.assertEqual([p.name for p in self.config.parent.iterdir()], ["c.json"])

    def test_one_backup_for_the_file_before_the_first_change(self):
        for t in (0.1, 0.2):
            self.edit(temperature=t)
            self.settings.save({})
        self.assertEqual(self.raw("c.json.bak"), self.CONFIG)
        self.assertEqual(sorted(p.name for p in self.config.parent.iterdir()), ["c.json", "c.json.bak"])

    def test_local_tool_review_waits_for_a_restart(self):
        with mock.patch("serve.settings.permivox_problem", return_value="not there"):
            self.assertEqual(self.settings.view()["permivox"], "not there")
            with self.assertRaisesRegex(ValueError, "not there"):
                self.edit(local__tool__review=True)
        with mock.patch("serve.settings.permivox_problem", return_value=None):
            v = self.edit(local__tool__review=True, permivox__backend="embedded", permivox__dashboard=True)
            self.assertEqual((v["applied"], v["saved"], v["restart"]), (True, False, ["local-tool-review", "permivox-backend", "permivox-dashboard"]))
            self.assertFalse(self.edit(permivox__backend="classic")["values"]["permivox-dashboard"])
            self.assertEqual(self.edit(local__tool__review=False)["restart"], [])
            self.edit(local__tool__review=True, permivox__backend="auto")
            self.settings.save({})
        self.assertEqual(self.raw()["server"], {"local-tool-review": True, "permivox-dashboard": True})

    def test_every_setting_is_explained(self):
        root = Path(__file__).resolve().parents[2]
        page = (root / "serve/web/params.js").read_text(encoding="utf-8")
        known = set(re.findall(r'^  (\w+): \["[^"]+", "[^"]*", "[^"]{40}', page, re.M))
        shown = {k.replace("-", "_") for k in self.settings.view(FLASH)["values"]}
        self.assertEqual(shown - known, set())
        self.assertEqual({*ModelSettings.__dataclass_fields__, *SharedSettings.__dataclass_fields__} - {"allowed_hosts"} - known, set())
        for doc in ("docs/configuration/index.md", "docs/zh/configuration/index.md"):
            said = (root / doc).read_text(encoding="utf-8")
            self.assertEqual([k for k in (*SHOWN, *SERVER) if f"`{k}`" not in said], [], doc)

    def test_the_command_lines_settings_are_marked(self):
        self.make("--temperature", "0.7", "--parallel", "2", "--api-key", "secret")
        self.assertEqual(self.settings.view(FLASH)["fixed"], ["temperature", "slots"])
        self.settings.save({"name": "x y"})
        command = self.settings.view()["command"]
        self.assertIn('x y.json"', command)
        self.assertIn("--temperature 0.7 --parallel 2 --api-key YOUR_KEY", command)
        self.assertNotIn("secret", command)


class Routes(unittest.TestCase):
    def setUp(self):
        tok = ByteTokenizer()
        self.engine, self.hidden = SleepyEngine(tok), []
        self.engine.hide_gpu = lambda hide: self.hidden.append(hide)
        self.svc = Service(self.engine, tok, ChatTemplate.from_file(Path(__file__).resolve().parents[1] / "chat_template.jinja"))
        self.router = Router([self.svc])
        self.httpd = serve(self.router, port=0)
        self.addCleanup(self.httpd.server_close)
        self.addCleanup(self.httpd.shutdown)

    def call(self, path, body=None, **headers):
        r = urllib.request.Request(f"http://127.0.0.1:{self.httpd.server_address[1]}{path}",
                                   json.dumps(body).encode() if body is not None else None, {"Content-Type": "application/json", **headers})
        try:
            with urllib.request.urlopen(r) as f:
                return f.status, json.load(f)
        except urllib.error.HTTPError as e:
            with e:
                return e.code, json.load(e)

    def test_the_gpu_is_given_back_and_reserved(self):
        self.assertEqual(self.call("/v1/gpu", {"reserve": False}), (200, {"status": "ok"}))
        self.assertEqual(self.call("/v1/gpu", {"reserve": True}), (200, {"status": "ok"}))
        self.assertEqual(self.hidden, [False, True])
        self.assertEqual(self.call("/v1/gpu", {"reserve": "yes"})[0], 400)
        self.assertEqual(self.call("/v1/gpu", {"reserve": True}, Origin="http://elsewhere")[0], 403)

    def test_a_sleeping_engine_takes_the_choice_at_its_wake(self):
        self.svc._sleep_fits = lambda: None
        self.svc.sleep()
        self.assertEqual(self.call("/v1/gpu", {"reserve": False}), (200, {"status": "asleep"}))
        self.assertEqual(self.hidden, [])
        self.svc.load()
        self.assertEqual(self.hidden, [False])

    def test_settings_need_a_config_file(self):
        code, body = self.call("/v1/settings")
        self.assertEqual(code, 400)
        self.assertIn("--config", body["error"]["message"])
        self.assertEqual(self.call("/v1/settings", {"live": {}})[0], 400)
        self.assertIsNone(self.call("/metrics")[1]["settings"])

    def test_settings_over_http(self):
        ran = lambda name: lambda d: {name: d}
        self.router.settings = SimpleNamespace(view=lambda name: {"model": name}, status=lambda: {"phase": None}, edit=ran("edit"),
                                               preview=ran("preview"), load=ran("load"), apply=ran("apply"), save=ran("save"))
        self.assertEqual(self.call("/v1/settings?model=m"), (200, {"model": "m"}))
        self.assertEqual(self.call("/v1/settings", {"values": {}}), (200, {"edit": {"values": {}}}))
        for name in ("preview", "load", "apply", "save"):
            self.assertEqual(self.call(f"/v1/settings/{name}", {"a": 1}), (200, {name: {"a": 1}}))
            self.assertEqual(self.call(f"/v1/settings/{name}", {}, Origin="http://elsewhere")[0], 403)
        self.assertEqual(self.call("/v1/settings/note", {})[0], 404)
        self.assertEqual(self.call("/v1/settings", {"values": {}}, Origin="http://elsewhere")[0], 403)

    def test_the_side_panel_tells_the_settings(self):
        noted = []
        self.router.settings = SimpleNamespace(note=lambda *a: noted.append(a), status=lambda: {"phase": None})
        self.call("/v1/gpu", {"reserve": False})
        self.call("/v1/sleep", {"idle_seconds": 60})
        self.assertEqual(noted, [("exclusive-cuda", False), ("idle-sleep", 60)])


class Claims(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)

    def marker(self, pid, started=0, bus="0000:01:00.0"):
        (self.dir / f"{gpu_claim.PREFIX}{pid}.txt").write_text(f"pid {pid}\nstarted {started}\nbus {bus}\nentry x\n")

    def test_a_marker_counts_as_running_only_with_its_process(self):
        import os
        import psutil
        me = os.getpid()
        self.marker(me, int((psutil.Process(me).create_time() + gpu_claim.FILETIME_EPOCH_S) * 1e7))
        self.marker(me + 10_000_000)
        (self.dir / f"{gpu_claim.PREFIX}bad.txt").write_text("pid x\n")
        found = {c["pid"]: c["running"] for c in gpu_claim.claims(str(self.dir))}
        self.assertEqual(found, {me: True, me + 10_000_000: False})
        self.marker(me, 5)                                           # the pid of an earlier process
        self.assertFalse(next(c for c in gpu_claim.claims(str(self.dir)) if c["pid"] == me)["running"])

    def watch(self, found, loading=False):
        svc = SimpleNamespace(loading=loading, gpu_hidden=None, engine=SimpleNamespace(spawn=("eng", ["--exclusive-cuda"]), proc=SimpleNamespace(pid=7)))
        w = gpu_claim.Watch(SimpleNamespace(services=[svc]), "eng")
        self.enterContext(mock.patch.object(gpu_claim, "claims", side_effect=lambda: list(found)))
        self.release = self.enterContext(mock.patch.object(gpu_claim, "release", side_effect=lambda e: found.clear() or "given back"))
        return w, svc

    def test_the_engines_own_reservation(self):
        w, svc = self.watch([{"pid": 7, "bus": "b", "running": True}, {"pid": 8, "bus": "c", "running": True}])
        self.assertFalse(w.look(False))
        self.assertEqual(w.state(svc), {"wanted": True, "reserved": True, "left": False, "note": None, "others": [8]})
        self.release.assert_not_called()

    def test_a_dead_engines_card_is_given_back_on_the_second_look(self):
        w, svc = self.watch([{"pid": 7, "bus": "b", "running": False}])
        left = w.look(False)
        self.release.assert_not_called()                             # a starting engine does it itself
        self.assertTrue(w.state(svc)["left"])
        with mock.patch("builtins.print"):
            w.look(left)
        self.assertEqual((w.state(svc)["left"], w.state(svc)["note"]), (False, "given back"))

    def test_not_while_a_model_loads(self):
        w, _ = self.watch([{"pid": 7, "bus": "b", "running": False}], loading=True)
        w.look(w.look(False))
        self.release.assert_not_called()


if __name__ == "__main__":
    unittest.main()
