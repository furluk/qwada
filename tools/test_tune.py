"""CPU-only checks for the local config tuner."""
import io
import json
import sys
import tempfile
import unittest
from contextlib import nullcontext, redirect_stderr
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from tools import tune
from tools.tune import Sample, Setting
from tools.tune_search import Decode, Result, accepts, keeps, pressure, reserve_trial


class Tuning(unittest.TestCase):
    def setUp(self):
        self.base = Setting(16, .45)
        self.prompts = tune.fixtures("Qwen3.8-Flash-Next")
        output = patch.object(sys, "stdout", io.StringIO())
        output.start()
        self.addCleanup(output.stop)

    def test_real_fixtures(self):
        for model in ("Qwen3.8-Flash-Next", "Qwen4-35B-A3B", "Mistral-5-Nano"):
            self.assertEqual(list(map(len, tune.fixtures(model))), [2048, 1024, 2048, 4096, 6144])

    def test_combined_pick_and_paired_validation(self):
        calls = []
        def run(s, ids, count):
            if count == 64:
                calls.append((s, ids))
            return Sample(100 - 10 * (s.workers == 12) - 8 * (s.share == .25), 20, (1,))
        winner = tune.tune(run, self.base, self.prompts)
        self.assertEqual(winner, Setting(12, .25))
        for i, prompt in enumerate(self.prompts[1:]):
            pair = [(self.base, prompt), (winner, prompt)]
            self.assertEqual(calls[2*i:2*i+2], pair[::-1] if i % 2 else pair)

    def test_noise_and_decode_regression_keep_baseline(self):
        baseline = Sample(100, 20, (1,))
        for times, decode in [([98]*4, 20), ([85]*4, 21), ([70, 70, 101, 101], 20)]:
            self.assertFalse(tune.compare([(baseline, Sample(t, decode, (1,))) for t in times]))

    def test_changed_tokens_from_worker_only_trial(self):
        def run(s, ids, count):
            return Sample(80 if s.workers == 12 else 100, 20, (s.workers,))
        self.assertEqual(tune.tune(run, self.base, self.prompts), self.base)

    def test_isolated_engine_arguments(self):
        a = SimpleNamespace(mock_engine=False, gpu="0", model="demo",
                            alias="alias", vision="off", vision_max_tokens=None)
        words = ["--exclusive-cuda", "--vram-reserve-mib", "-550", "--ple-io", "ssd",
                 "--expert-profile-save", "profile", "--conversation-cache-dir", "live",
                 "--adapt-swaps", "160", "--exp", "qwen4_early_fusion=1"]
        plan = {"devices": "0", "cards": [{}], "max_context": 8192}
        with (patch.object(tune, "model_plan", return_value=plan),
              patch.object(tune, "model_config", side_effect=lambda s, e: {"args": list(s.engine_words)})):
            cfg, _ = tune.prepare("engine", a, words, "ram", "scratch")
            args = cfg["args"]
            self.assertIn("--exclusive-cuda", args)
            self.assertIn("qwen4_early_fusion=1", args)
            self.assertEqual(tune.flag_value(args, "--vram-reserve-mib"), "-550")
            self.assertEqual(tune.flag_value(args, "--ple-io"), "ram")
            self.assertEqual(tune.flag_value(args, "--conversation-cache-dir"), "scratch")
            self.assertEqual(tune.flag_value(args, "--adapt-swaps"), "0")
            self.assertNotIn("--expert-profile-save", args)
            self.assertNotIn("live", args)
            self.assertNotIn("ssd", args)
            self.assertIn("ssd", words)
            cfg, _ = tune.prepare("engine", a, [*words, "--batch", "4"], None, "scratch")
            self.assertEqual(tune.flag_value(cfg["args"], "--batch"), "4")
            with self.assertRaises(ValueError):
                tune.prepare("engine", a, [*words, "--no-pool"], None, "scratch")
            plan["cards"].append({})
            with self.assertRaises(ValueError):
                tune.prepare("engine", a, words, None, "scratch")

    def test_bad_trials(self):
        def proc(done):
            return SimpleNamespace(stdin=io.StringIO(), stdout=io.StringIO(
                "PROBE end workers=16\nT 4\n" + done + "\n"))
        for done in ("ERR bad prompt", "DONE 1 1 5 3 length 0 0 1 0 0 0 0 0 1",
                     "DONE 1 1 nan 3 length 0 0 0 0 0 0 0 0 1", "DONE 1 1 5 3 eos 0 0 0 0 0 0 0 0 1"):
            with self.assertRaises(ValueError):
                tune.measure(proc(done), self.base, ["3"], 1)
        with self.assertRaises(ValueError):
            tune.set_live(proc(""), 0, 12)

    def test_config_scope_and_no_clobber(self):
        with tempfile.TemporaryDirectory() as td:
            original = Path(td) / "a.json"
            output = Path(td) / "b.json"
            raw = {"version": 2, "engine": {"pool-workers": 16, "exclusive-cuda": True},
                   "models": [{"model": "first", "alias": "one", "prefill_cpu_share": .45},
                              {"model": "second", "alias": "two"}]}
            original.write_text(json.dumps(raw))
            argv = ["tune", "--config", str(original), "--output", str(output), "--model", "one", "--stages", "cpu"]
            plan = {"model": "test", "cards": [{"name": "example"}], "share": True}
            with (patch.object(sys, "argv", argv), patch.object(tune, "refused_flags", return_value=set()),
                  patch.object(tune, "prepare", return_value=({}, plan)),
                  patch.object(tune, "session", return_value=nullcontext(None)),
                  patch.object(tune, "set_live", return_value=16),
                  patch.object(tune, "tune", return_value=Setting(12, .25))):
                tune.main()
                self.assertEqual(json.loads(original.read_text()), raw)
                raw["models"][0].update({"pool-workers": 12, "prefill_cpu_share": .25})
                self.assertEqual(json.loads(output.read_text()), raw)
                with self.assertRaises(SystemExit), redirect_stderr(io.StringIO()):
                    tune.main()
                self.assertEqual(json.loads(output.read_text()), raw)

    def test_experiments_and_overrides(self):
        entry = {"exp": "x=3,dmtp_min_prob=0.5", "dflash2": "file", "adapt_every": 4}
        changes = {"exp.dmtp_min_prob": .99, "exp.prefill_hybrid_max": 6656, "dflash2": None, "adapt-every": 1}
        words = tune.changed_words(["--dflash2", "file", "--adapt-every", "4", "--exp", "x=3"], changes)
        self.assertNotIn("--dflash2", words)
        self.assertEqual(words.count("--adapt-every"), 1)
        self.assertIn("x=3", words)
        self.assertIn("dmtp_min_prob=0.99", words)
        tune.apply_changes(entry, changes)
        self.assertEqual(entry, {"exp": "x=3,dmtp_min_prob=0.99,prefill_hybrid_max=6656", "adapt_every": 1})

    def test_reserve_bounds(self):
        self.assertEqual(reserve_trial(-550, 160), -422)
        self.assertIsNone(reserve_trial(-550, 3000))
        self.assertIsNone(reserve_trial(700, None))
        self.assertEqual(reserve_trial(700, 700), 444)
        self.assertEqual(reserve_trial(300, 700), 256)
        self.assertEqual(reserve_trial(-550, 100, -500), -500)
        for reserve in (-600, 50):
            with self.assertRaises(ValueError):
                reserve_trial(-550, 100, reserve)

    def test_slots_decoding_at_once(self):
        start = "".join(f"T 5\nDONE 1 4 10.0 0 length 0\nBADM {b} 1\n" for b in range(2))
        decode = "BT 0 7\nBT 1 7\nBT 0 7\nBDONE 0 3 length 5 0 0\nBT 1 7\nBDONE 1 3 length 6 0 0\n"
        proc = SimpleNamespace(stdin=io.StringIO(), stdout=io.StringIO((start + decode) * 2))
        samples = tune.crowd(proc, 2, [["3", "4"], ["5"]], count=6, rounds=1)
        self.assertEqual((len(samples), samples[0].prefill, len(samples[0].ids)), (1, 20, 6))
        self.assertGreater(samples[0].decode, 0)
        sent = proc.stdin.getvalue().splitlines()
        self.assertEqual([line.split()[:2] for line in sent], [["BGEN", "0"], ["BGEN", "1"]] * 2)
        self.assertTrue(sent[0].endswith(" 3,4") and sent[2].endswith(" 5"))
        for bad in ("BWAIT 0 room\n", "ERR BGEN\n", ""):
            with self.assertRaises(ValueError):
                tune.crowd(SimpleNamespace(stdin=io.StringIO(), stdout=io.StringIO(bad)), 2, [["3"]])

    def test_pick_must_hold_with_slots(self):
        def result(decode):
            return Result([Sample(10, decode, (0,) * 4)] * 3, 400, 500)
        self.assertTrue(keeps(result(100), result(101)))
        self.assertFalse(keeps(result(100), result(110)))
        opt = SimpleNamespace(engine="test", ple_io=None)
        cfg = {"model": "Qwen3.8-Flash-Next", "cards": [{}]}
        with (patch.object(tune, "prepare", return_value=({}, cfg)) as prepared,
              patch.object(tune, "session", return_value=nullcontext(None)),
              patch.object(tune, "probe", return_value={"slots": "400"}),
              patch.object(tune, "crowd", side_effect=[result(110).samples, result(100).samples])):
            self.assertTrue(tune.holds_with_slots(opt, None, ["--batch", "4"], ".", {}))
            self.assertTrue(tune.holds_with_slots(opt, None, [], ".", {"adapt-every": 4}))
            prepared.assert_not_called()
            self.assertFalse(tune.holds_with_slots(opt, None, ["--batch", "4"], ".", {"adapt-every": 4}))

    def test_process_memory_migration(self):
        proc = SimpleNamespace(stdin=io.StringIO(), stdout=io.StringIO(
            "PROBE end mode=mtp dedicated=19000 shared=1000\n"
            "PROBE end mode=mtp dedicated=18900 shared=1000\n"
            "PROBE end mode=mtp dedicated=18800 shared=1090\n"))
        tune.probe(proc)
        tune.probe(proc)
        with self.assertRaises(tune.Paging):
            tune.probe(proc)

    def test_startup_comparison(self):
        def sample(p, d, free=500):
            return Result([Sample(p, d, (1, 2), 2)] * 3, 500, free)
        old = sample(500, 500)
        self.assertTrue(accepts(old, sample(495, 450)))
        self.assertFalse(accepts(old, sample(460, 506)))
        self.assertFalse(accepts(old, sample(500, 390, 40)))
        self.assertTrue(accepts(sample(500, 500, 40), sample(500, 390, 36)))
        self.assertTrue(pressure(old, sample(900, 1200)))
        self.assertFalse(pressure(old, sample(500, 510)))

    def test_hybrid_stops_at_first_loss_and_restores(self):
        changes = []
        def run(proc, ids, count, hybrid):
            self.assertIn(len(ids), (6145, 6657))
            return Sample(90 if hybrid == 6144 else 100, 20, (3,))
        with (patch.object(tune, "probe", side_effect=lambda p, cmd: changes.append(cmd)),
              patch.object(tune, "timed", side_effect=run)):
            maximum = tune.hybrid_trials(None, {"model": "Qwen3.8-Flash-Next", "max_context": 32768})
        self.assertEqual(maximum, 6144)
        self.assertEqual(changes[-1], "set hybrid=0")

    def test_live_policy_retest_and_pinned_swaps(self):
        plan = {"model": "Qwen4-35B-A3B"}
        state = dict(mode="dmtp", prob=".9", scale="1.75", swaps="96", every="1", decay=".85",
                     adaptive="1", misses="0")
        seen = []
        def trial(proc, plan, state, policy, prompts):
            seen.append(policy)
            return Result([Sample(20, 90 if policy.prob == .99 else 100, (1,))] * 3, 8000, 500)
        with patch.object(tune, "policy_suite", side_effect=trial):
            self.assertEqual(tune.policy_search(None, plan, state, {"draft", "adapt"}), {"exp.dmtp_min_prob": .99})
        self.assertEqual(seen[0], Decode.from_probe(state))
        self.assertEqual(seen[-1], seen[0])
        self.assertTrue(all(s.swaps == 96 for s in seen))

    def test_workers_by_decode_without_a_prompt_share(self):
        state = dict(mode="mtp", scale="1.75", workers="16", misses="1", slots="500")
        base = Decode.from_probe(state)
        self.assertEqual((base.workers, base.every, base.prob), (16, 0, 0))
        def trial(proc, plan, state, policy, prompts):
            return Result([Sample(20, 90 if policy.workers == 12 else 100, (1,))] * 3, 500, 500)
        plan = {"model": "Mistral-5-Nano", "cards": [{}]}
        with patch.object(tune, "policy_suite", side_effect=trial):
            self.assertEqual(tune.policy_search(None, plan, state, {"cpu", "adapt"}), {"pool-workers": 12})
            for other in (dict(state, misses="0"), dict(state, share="0.6")):
                self.assertEqual(tune.policy_search(None, plan, other, {"cpu"}), {})
        sent = []
        with (patch.object(tune, "probe", side_effect=lambda p, cmd: sent.append(cmd)),
              patch.object(tune, "timed", return_value=Sample(1, 1, (1,)))):
            tune.policy_suite(None, plan, state, base, [["1"]])
        self.assertEqual(sent, ["set workers=16", "set draft=1.75"])

    def test_only_the_flags_the_model_has(self):
        a = SimpleNamespace(mock_engine=False, gpu="0", model="demo", alias="alias", vision="off", vision_max_tokens=None)
        lacks = {"--decode-timing", "--adapt-swaps", "--peer-adapt-swaps", "--exp", "--prefill-cpu-share"}
        with (patch.object(tune, "model_plan", return_value={"model": "demo", "devices": "0", "cards": [{}],
                                                                "max_context": 8192}),
              patch.object(tune, "refused_flags", return_value=lacks),
              patch.object(tune, "model_config", side_effect=lambda s, e: {"args": list(s.engine_words)})):
            cfg, plan = tune.prepare("engine", a, ["--spec", "4"], None, "scratch")
        self.assertFalse(plan["share"] or lacks & set(cfg["args"]))
        self.assertEqual(tune.prefill_search(cfg, plan, [], [], ("cpu", "hybrid")), {})

    def test_short_limit_moves_for_a_clear_gain(self):
        for base, chunk, limit in ((32, 25, 24), (32, 32.5, 32), (32, 50, 48), (0, 25, 24), (40, 10, 0), (16, 200, 96)):
            sent = []
            def run(proc, ids, count):
                return Sample(chunk if sent[-1] == "set short=0" else len(ids), 0, (1,))
            with (patch.object(tune, "probe", side_effect=lambda p, cmd: sent.append(cmd)),
                  patch.object(tune, "generate", side_effect=run)):
                self.assertEqual(tune.short_trials(None, {"model": "Qwen4-35B-A3B"}, base), limit)
            self.assertEqual(sent[-1], f"set short={base}")

    def test_native_and_plain_keep_shared_drafter(self):
        state = {"mode": "dflash2"}
        args = ["--dflash2", "pack", "--spec", "8"]
        opt = SimpleNamespace(drafter=[])
        own = dict(tune.strategy_trials(state, args, {}, opt))
        self.assertEqual(own["plain"], {"dflash2": None, "spec": 0})
        self.assertEqual(own["mtp"], {"dflash2": None, "spec": 8})
        inherited = dict(tune.strategy_trials(state, args, {"dflash2": "pack"}, opt))
        self.assertEqual(inherited, {"dflash2": {"spec": 4}})

    def test_block_width_restores_configured_drafter_after_native_win(self):
        current = {"dflash2": None, "spec": 8, "draft-threshold-scale": 2, "adapt-swaps": 12}
        delta = tune.combine_trial(current, {"spec": 4})
        words = tune.changed_words(["--dflash2", "original", "--spec", "8"], delta)
        self.assertEqual(tune.flag_value(words, "--dflash2"), "original")
        self.assertEqual(tune.flag_value(words, "--spec"), "4")
        self.assertEqual(tune.flag_value(words, "--adapt-swaps"), "12")
        self.assertNotIn("--draft-threshold-scale", words)
        self.assertIsNone(current["dflash2"])

    def test_fresh_repeat_rejects_noisy_winner(self):
        opt = SimpleNamespace(stages=["vram"], engine="test", ple_io=None, reserve_mib=-422)
        state = dict(mode="mtp", prob="0", scale="1.75", swaps="0", every="1", decay=".85",
                     adaptive="0", misses="1", reserve="-550")
        other = dict(state, reserve="-422")
        cfg = {"model": "test", "cards": [{}]}
        def run(t, slots):
            return Result([Sample(10, t, (1,))] * 4, slots, 180)
        with (patch.object(tune, "prepare", return_value=({}, cfg)),
              patch.object(tune, "session", return_value=nullcontext(None)),
              patch.object(tune, "probe", side_effect=[state, other, other, state]),
              patch.object(tune, "timed"),
              patch.object(tune, "policy_suite", side_effect=[
                  run(100, 400), run(94, 380), run(100, 380), run(99, 400)])):
            self.assertEqual(tune.search_sessions(opt, None, [], {}, ".", {}), {})
