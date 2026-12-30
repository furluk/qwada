"""Tune each model on this machine and write a separate QwAda serving config."""
from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
import tempfile
import time
from contextlib import contextmanager
from dataclasses import dataclass, replace
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from serve.config import build_parser, config_name, engine_groups, engine_words, model_settings, read_config
from serve.engine.flags import flag_value
from serve.engine.modelfile import ModelSpec, model_config
from serve.engine.vision import child_env, model_plan, refused_flags
from tools.tune_search import Decode, Result, accepts, keeps, reserve_trial


@dataclass(frozen=True)
class Setting:
    workers: int
    share: float


@dataclass(frozen=True)
class Sample:
    prefill: float
    decode: float
    ids: tuple[int, ...]
    windows: int = 0
    free: int = 0


def candidates(base):
    """Screen each dimension before testing the winning combination."""
    workers = [max(1, round(base.workers * f)) for f in (0.5, 0.75)]
    return list(dict.fromkeys([base, *(Setting(k, base.share) for k in workers),
                               *(Setting(base.workers, s) for s in (0, 0.25, 0.5, 0.75, 1))]))


def gain(a, b):
    return sum(a) / sum(b) - 1


def compare(pairs):
    """Require consistent prefill gains and check decode independently."""
    a, b = zip(*pairs)
    pre = gain([r.prefill for r in a], [r.prefill for r in b])
    dec = gain([r.decode for r in a], [r.decode for r in b])
    wins = sum(x.prefill > y.prefill for x, y in pairs)
    changed = sum(x.ids != y.ids for x, y in pairs)
    print(f"  prefill {pre:+.2%}, decode {dec:+.2%}, {wins}/{len(pairs)} prefill wins, "
          f"{changed} changed continuations", flush=True)
    return pre >= .03 and wins >= .75 * len(pairs) and dec >= -.01


def tune(run, base, prompts):
    run(base, prompts[0], 16)
    trials = {}
    for s in candidates(base):
        sample = run(s, prompts[0], 16)
        trials[s] = sample.prefill
        print(f"  workers={s.workers} share={s.share:g}  {sample.prefill:.1f} ms", flush=True)
    worker = min((s for s in trials if s.share == base.share), key=trials.get)
    share = min((s for s in trials if s.workers == base.workers), key=trials.get)
    both = Setting(worker.workers, share.share)
    if both not in trials:
        trials[both] = run(both, prompts[0], 16).prefill
    best = min(trials, key=trials.get)
    if best == base:
        return base
    print(f"  validating workers={best.workers} share={best.share:g}", flush=True)
    pairs = []
    for i, ids in enumerate(prompts[1:]):
        order = (base, best) if i % 2 == 0 else (best, base)
        samples = {s: run(s, ids, 64) for s in order}
        pairs.append((samples[base], samples[best]))
    passed = compare(pairs)
    if base.share == best.share and any(a.ids != b.ids for a, b in pairs):
        print("  changed tokens with a fixed CPU share, keeping baseline")
        return base
    return best if passed else base


def request(proc, cmd, end):
    if cmd:
        proc.stdin.write(cmd + "\n")
        proc.stdin.flush()
    tokens = []
    for line in proc.stdout:
        if line.startswith("ERR") and cmd == "PROBE tune":
            raise ValueError("PROBE tune failed. Check that the engine was rebuilt. " + line.strip())
        if line.startswith("ERR"):
            raise ValueError(line.strip())
        if line.startswith("T "):
            tokens.append(int(line.split()[1]))
        if line.startswith(end):
            return line.split(), tuple(tokens)
    raise ValueError("engine exited before " + end)


def probe(proc, command="tune"):
    f, _ = request(proc, "PROBE " + command, "PROBE end")
    state = dict(item.split("=", 1) for item in f[2:] if "=" in item)
    if command == "tune":
        if "mode" not in state:
            raise ValueError("rebuild the engine for PROBE tune")
        dedicated, shared = int(state.get("dedicated", -1)), int(state.get("shared", -1))
        if min(dedicated, shared) >= 0:
            last, previous = getattr(proc, "gpu_memory", (dedicated, shared))
            drop = last - dedicated
            if drop >= 64 and shared - previous >= drop / 2:
                raise Paging(f"dedicated memory fell {drop} MiB and shared rose {shared - previous} MiB")
            proc.gpu_memory = dedicated, shared
    return state


def set_live(proc, share, workers=None):
    cmd = f"PROBE set share={share}" + (f" workers={workers}" if workers is not None else "")
    fields, _ = request(proc, cmd, "PROBE end")
    actual = int(dict(item.split("=", 1) for item in fields[2:]).get("workers", 0))
    if actual <= 0 or (workers is not None and actual != workers):
        raise ValueError("engine could not set the requested worker count")
    return actual


def measure(proc, setting, ids, count):
    set_live(proc, setting.share, setting.workers)
    return generate(proc, ids, count)


def generate(proc, ids, count):
    f, tokens = request(proc, f"GEN {count} temperature=0 " + ",".join(ids), "DONE ")
    if (len(f) < 15 or int(f[1]) != count or len(tokens) != count or f[5] != "length"
            or int(f[2]) != len(ids) or int(f[8]) or int(f[14]) != len(ids)):
        raise ValueError("incomplete or cached request: " + " ".join(f))
    times = float(f[3]), float(f[4])
    if not all(math.isfinite(t) and t > 0 for t in times):
        raise ValueError("invalid engine timings")
    return Sample(*times, tokens)


def timed(proc, ids, count, hybrid=None):
    sample = generate(proc, ids, count)
    state = probe(proc)
    if hybrid is not None and int(state["hybrid_rows"]) != hybrid:
        raise Unavailable("requested hybrid layout did not fit")
    return replace(sample, windows=int(state["windows"]), free=int(state["free_mib"]))


def crowd(proc, slots, prompts, count=160, rounds=3):
    """Every slot decoding at once: per round, the reads' time and the time `count` tokens take while all are active."""
    samples = []
    for r in range(rounds + 1):                 # the first round warms up
        tokens, read, end = 0, 0.0, None
        for b in range(slots):
            ids = prompts[(r + b) % len(prompts)]
            proc.stdin.write(f"BGEN {b} {count + 32 * (slots - b)} temperature=0 " + ",".join(ids) + "\n")
            proc.stdin.flush()
            for line in proc.stdout:
                f = line.split() or [""]
                if f[0] in ("ERR", "BWAIT", "BDONE"):
                    raise Unavailable("a slot could not start: " + line.strip())
                if f[0] == "DONE":
                    read += float(f[3])
                if f[0] == "BADM":
                    break
        begin, active = time.perf_counter(), slots
        for line in proc.stdout:
            f = line.split() or [""]
            if f[0] == "ERR":
                raise ValueError(line.strip())
            if f[0] == "BT" and end is None:
                tokens += 1
            if f[0] == "BDONE":
                end = end or time.perf_counter()
                active -= 1
                if not active:
                    break
        if active or not tokens:
            raise ValueError("engine exited while its slots were decoding")
        if r:
            samples.append(Sample(read, 1000 * (end - begin) * count / tokens, (0,) * count))
    return samples


class Unavailable(ValueError):
    """A particular candidate cannot run on this configuration."""


class Paging(Unavailable):
    """The entire engine session must be discarded."""


@contextmanager
def session(cfg):
    with tempfile.TemporaryFile(mode="w+b") as log:
        proc = subprocess.Popen([cfg["engine_bin"], "--serve", *cfg["args"]], env=child_env(cfg),
                                stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=log, text=True,
                                encoding="utf-8", errors="replace")
        try:
            request(proc, "", "READY")
            yield proc
        except Unavailable:
            raise
        except (ValueError, OSError):
            log.seek(max(0, log.seek(0, 2) - 1500))
            print(log.read(1500).decode("utf-8", errors="replace"), file=sys.stderr)
            raise
        finally:
            if proc.poll() is None:
                try:
                    proc.stdin.write("QUIT\n")
                    proc.stdin.flush()
                except OSError:
                    pass
            try:
                proc.stdin.close()
            except OSError:
                pass
            # Drain any remaining response before the engine releases exclusive CUDA.
            for _ in proc.stdout:
                pass
            proc.stdout.close()
            proc.wait()
        if proc.returncode:
            raise ValueError(f"engine exited with status {proc.returncode}")
        log.seek(0)
        if any(b"of engine memory to system RAM" in line for line in log):
            raise Paging("engine reported VRAM paging")


def fixture(model, name):
    folder = ROOT / "data" / "bench"
    if (folder / model).is_dir():
        folder /= model
    tokens = (folder / (name + ".ids")).read_text().strip().replace("\n", ",").split(",")
    if any(not token.isdigit() for token in tokens):
        raise ValueError(f"invalid {name} fixture in {folder}")
    return tokens


def fixtures(model):
    text = fixture(model, "prefill")
    prompts = []
    for n, off, name in [(2048, 0, "conv"), (1024, 2048, "struct"), (2048, 3072, "prose"),
                         (4096, 5120, "conv"), (6144, 9216, "struct")]:
        tail = fixture(model, name)
        off = min(off, len(text) - n + len(tail))
        ids = text[max(0, off):off + n - len(tail)] + tail
        if len(ids) != n:
            raise ValueError(f"{model}'s fixtures are too short")
        prompts.append(ids)
    return prompts


def hybrid_trials(proc, plan):
    model = plan["model"]
    text = fixture(model, "prefill")
    def run(rows, offset, enabled):
        tail = fixture(model, ("conv", "struct", "prose", "conv")[offset])
        start = offset * 2048
        ids = text[start:start + rows + 1 - len(tail)] + tail
        if len(ids) != rows + 1:
            raise ValueError("hybrid fixture too short")
        probe(proc, "set hybrid=" + str(rows if enabled else 0))
        return timed(proc, ids, 32, rows if enabled else 0)

    cutoff = 0
    try:
        for rows in (6144, 6656, 7168, 7680, 8192):
            if rows + 33 > plan["max_context"]:
                break
            if not cutoff:
                for enabled in (False, True):
                    run(rows, 0, enabled)
            pairs = []
            print(f"  hybrid through {rows} rows", flush=True)
            for i in range(4):
                order = (True, False) if i % 2 else (False, True)
                samples = {s: run(rows, i, s) for s in order}
                pairs.append((samples[False], samples[True]))
            if not compare(pairs):
                break
            cutoff = rows
    except Paging:
        raise
    except Unavailable as e:
        print(f"  stopping hybrid sweep: {e}")
    finally:
        probe(proc, "set hybrid=0")
    return cutoff


def short_trials(proc, plan, base):
    """The longest prompt part decode windows should read instead of one chunk: `base` moves only for a clear gain."""
    text = fixture(plan["model"], "prefill")
    at = len(text) // 2

    def gain_of_windows(rows, reads=16):
        nonlocal at
        times = {0: [], rows: []}
        for i in range(reads):
            way = rows if (i + i // 2) % 2 else 0       # chunk, windows, windows, chunk
            probe(proc, f"set short={way}")
            sample = generate(proc, text[at:at + rows], 1)      # its last rows are in the first decode window
            times[way].append(sample.prefill + sample.decode)
            at = at + rows if at + 2 * rows <= len(text) else 0
        chunk, windows = median(times[0]), median(times[rows])
        print(f"  {rows} tokens: chunk {chunk:.1f} ms, windows {windows:.1f} ms", flush=True)
        return chunk / windows - 1

    print("  warming up", flush=True)
    gain_of_windows(32, 48)
    steps, limit = (0, 16, 24, 32, 48, 64, 96), base
    for rows in (s for s in steps if s > base):
        if gain_of_windows(rows) < .03:
            break
        limit = rows
    if limit == base:
        for rows in sorted({base, *(s for s in steps if s < base)} - {0}, reverse=True):
            if gain_of_windows(rows) > -.03:
                break
            limit = max(s for s in steps if s < rows)
    probe(proc, f"set short={base}")
    return limit


def prepare(engine, a, words, ple_io, work, pinned=True):
    if a.mock_engine or "--no-pool" in words:
        raise ValueError("tuning needs an enabled CPU pool")
    # Avoid writes to live profiles, caches and diagnostic files.
    omit = {"--expert-profile-save", "--conversation-cache-dir", "--draft-log", "--ppl-out",
            "--prompt-cache", "--conversation-cache-mib", "--conversation-cache-disk-mib"}
    if pinned:
        omit.update(("--adapt-swaps", "--peer-adapt-swaps"))
    if ple_io:
        omit.add("--ple-io")
    args = [v for group in engine_groups(words) if group[0] not in omit for v in group]
    own = [["--prompt-cache", "0"], ["--conversation-cache-mib", "0"], ["--conversation-cache-disk-mib", "0"],
           ["--conversation-cache-dir", work], ["--decode-timing"]]
    if pinned:
        own += [["--adapt-swaps", "0"], ["--peer-adapt-swaps", "0"], ["--exp", "pcie_balance=0"]]
    share = ["--prefill-cpu-share", "0.5"]
    lacks = refused_flags(engine, a.model, [*own, share])
    args += [v for group in own if group[0] not in lacks for v in group]
    if ple_io:
        args += ["--ple-io", ple_io]
    plan = {**model_plan(engine, a.model, a.gpu, args), "share": share[0] not in lacks}
    if len(plan["cards"]) != 1 or int(plan["max_context"]) < 6208:
        raise ValueError("tuning needs one GPU and at least 6,208 context tokens")
    spec = ModelSpec(a.model, a.alias, a.gpu, False if a.vision == "off" else a.vision,
                     a.vision_max_tokens, engine_words=tuple(args))
    cfg = model_config(spec, engine)
    cfg["gpu"] = plan["devices"]
    cfg["args"] += ["--gpu", "0"]
    return cfg, plan


def update(entry, base, result):
    for name, old, new in [("pool-workers", base.workers, result.workers),
                           ("prefill-cpu-share", base.share, result.share)]:
        if old != new:
            keys = [k for k in entry if config_name(k) == name]
            entry[keys[-1] if keys else name] = new


def gpu_metric(card, metric):
    if card.get("smi", -1) < 0:
        return None
    try:
        return subprocess.check_output(
            ["nvidia-smi", "-i", str(card["smi"]), "--query-gpu=" + metric, "--format=csv,noheader"],
            stderr=subprocess.DEVNULL, text=True, timeout=10).strip()
    except (OSError, subprocess.SubprocessError):
        return None


def power_limit(card):
    return gpu_metric(card, "power.limit")


def headroom(card, samples):
    # CUDA's budget and physical VRAM can disagree on a managed device.
    reported = gpu_metric(card, "memory.free")
    physical = int(reported.split()[0]) if reported and reported.split()[0].isdigit() else None
    readings = [s.free for s in samples if s.free > 0]
    if physical is not None:
        readings.append(physical)
    return min(readings) if readings else None


def apply_changes(entry, changes):
    for name, value in changes.items():
        flag, _, experiment = name.partition(".")
        key = next((k for k in reversed(entry) if config_name(k) == flag), flag)
        if experiment:
            parts = [x for x in str(entry.get(key, "")).split(",") if x and x.partition("=")[0] != experiment]
            value = ",".join([*parts, f"{experiment}={value}"])
        if value is None:
            entry.pop(key, None)
        else:
            entry[key] = value


def changed_words(words, changes):
    """Apply a model override to the flattened server arguments for a trial."""
    args = [v for group in engine_groups(words) if group[0][2:] not in changes for v in group]
    for key, value in changes.items():
        if value is None:
            continue
        if key.startswith("exp."):
            args += ["--exp", f"{key[4:]}={value}"]
        else:
            args += engine_words(key, value, Path.cwd())
    return args


def policy_suite(proc, plan, state, policy, prompts, *, count=96):
    if "share" not in state and policy.workers:
        probe(proc, f"set workers={policy.workers}")
    if state.get("adaptive") == "1":
        probe(proc, f"adapt swaps={policy.swaps} every={policy.every} decay={policy.decay}")
    if policy.mode == "mtp":
        probe(proc, f"set draft={policy.scale}")
    elif policy.mode == "dmtp":
        probe(proc, f"set dmtp={policy.prob}")
    samples = [timed(proc, ids, count) for ids in prompts]
    return Result(samples, int(state["slots"]), headroom(plan["cards"][0], samples))


def policy_search(proc, plan, state, stages):
    """Run paired decode comparisons with the configured placement and drafter."""
    base = Decode.from_probe(state)
    current = base
    prompts = [fixture(plan["model"], name) for name in ("conv", "prose", "struct")]
    adapts = state.get("adaptive") == "1" and state["misses"] == "1"
    if "adapt" in stages and not adapts:
        print("  adaptive search skipped (disabled or all experts resident)", flush=True)
    for stage in ("cpu", "draft", "adapt"):
        if stage not in stages:
            continue
        if stage == "cpu":      # with a CPU share of the prompt, prefill_search picks the workers
            if "share" in state or state["misses"] != "1":
                continue
            options = [replace(current, workers=max(1, round(current.workers * f))) for f in (.5, .75)]
        elif stage == "adapt":
            if not adapts:
                continue
            options = [replace(current, every=e, swaps=min(current.swaps, s), decay=d)
                       for e, s, d in [(1, 12, .85), (4, 96, .85), (64, 256, .7)]]
        elif current.mode == "mtp":
            options = [replace(current, scale=f) for f in (1., 1.5, 2.)]
        elif current.mode == "dmtp":
            options = [replace(current, prob=f) for f in (.9, .97, .99, 1.)]
        else:
            continue
        def run(setting):
            result = policy_suite(proc, plan, state, setting, prompts)
            print(f"  {stage} {setting.changes(current) or 'control'}  {result.summary()}", flush=True)
            return result
        a = run(current)
        trials = [(s, run(s)) for s in dict.fromkeys(options) if s != current]
        if not trials:
            continue
        best, b = min(trials, key=lambda item: item[1].decode)
        if not accepts(a, b, decode=True):
            continue
        second, control = run(best), run(current)
        if accepts(control, second, decode=True):
            current = best
    return current.changes(base)


def prefill_search(cfg, plan, prompts, words, stages):
    changes = {}
    hybrid = "hybrid" in stages and plan["model"] == "Qwen3.8-Flash-Next"
    if not plan["share"] or not hybrid and "cpu" not in stages:
        return changes
    if hybrid:
        cfg["args"] += ["--exp", "prefill_hybrid_max=8192"]
    with session(cfg) as proc:
        if hybrid:
            if probe(proc)["hybrid_max"] != "8192":
                raise ValueError("engine lacks hybrid prefill support")
            probe(proc, "set hybrid=0")
        share = float(flag_value(words, "--prefill-cpu-share") or "0.6")
        base = Setting(set_live(proc, share), share)
        result = tune(lambda *args: measure(proc, *args), base, prompts) if "cpu" in stages else base
        update(changes, base, result)
        if hybrid:
            set_live(proc, result.share, result.workers)
            winner = hybrid_trials(proc, plan)
            if winner:
                changes["exp.prefill_hybrid_max"] = winner
    return changes


def strategy_trials(state, words, shared, opt):
    """Changing the loaded drafter requires a new engine and a fresh cache plan."""
    block = flag_value(words, "--dflash2")
    if block:
        width = int(flag_value(words, "--spec") or 8)
        yield state["mode"], {"spec": 4 if width > 4 else 8}
    if not block or not any(config_name(k) == "dflash2" for k in shared):
        remove = {"dflash2": None} if block else {}
        if state["mode"] != "plain":
            yield "plain", {**remove, "spec": 0}
        if state["mode"] != "mtp":
            yield "mtp", {**remove, "spec": 8}
    for path in opt.drafter:
        yield "block", {"dflash2": str(path.resolve()), "spec": 8}


def combine_trial(current, delta):
    trial = {**current, **delta}
    if "spec" in delta:
        # A width trial belongs to the configured block drafter, even if a
        # previous candidate removed the sidecar or selected another one.
        if "dflash2" not in delta:
            trial.pop("dflash2", None)
        for key in ("exp.dmtp_min_prob", "draft-threshold-scale"):
            trial.pop(key, None)
    return trial


def search_sessions(opt, a, words, shared, work, initial):
    """Use independent processes for changes that affect VRAM allocation."""
    stages = set(opt.stages)
    def config(delta):
        return prepare(opt.engine, a, changed_words(words, delta), opt.ple_io, work, False)

    def bench(proc, plan, state, reverse=False):
        prompts = [fixture(plan["model"], n) for n in ("conv", "struct", "prose")]
        prompts.append(fixtures(plan["model"])[2])
        if reverse:
            prompts.reverse()
        out = policy_suite(proc, plan, state, Decode.from_probe(state), prompts)
        print(f"    {state['mode']}, {out.slots} slots, {out.free} MiB free, {out.summary()}", flush=True)
        return out

    def launch(delta, expected=None, reverse=False):
        print(f"  loading {delta or 'control'}", flush=True)
        cfg, plan = config(delta)
        if expected == "mtp" and not model_plan(opt.engine, a.model, a.gpu, [])["spec"]:
            raise Unavailable("no built-in MTP")
        with session(cfg) as proc:
            state = probe(proc)
            if expected and state["mode"] not in (("dflash2", "dmtp") if expected == "block" else (expected,)):
                raise Unavailable("drafter unavailable")
            if state["reserve"] != str(delta.get("vram-reserve-mib", state["reserve"])):
                raise Unavailable("engine changed the requested reserve")
            timed(proc, fixtures(plan["model"])[0], 32)
            return bench(proc, plan, state, reverse)

    cfg, plan = config(initial)
    card = plan["cards"][0]
    limit = power_limit(card)
    with session(cfg) as proc:
        state = probe(proc)
        timed(proc, fixtures(plan["model"])[0], 32)
        base = bench(proc, plan, state)
        if "short" in stages and "short" in state:
            limit = short_trials(proc, plan, int(state["short"]))
            if limit != int(state["short"]):
                initial = {**initial, "short-read": limit}
        policy = policy_search(proc, plan, state, stages)
    current = dict(initial)
    result = base
    # Recheck live choices with the flags the output file will actually use.
    pending = []
    if policy:
        pending.append((state["mode"], policy))
    if "draft" in stages:
        pending.extend(strategy_trials(state, words, shared, opt))
    if "vram" in stages and "--expert-cache" not in words:
        reserve = reserve_trial(int(state["reserve"]), base.free, opt.reserve_mib)
        if reserve is not None:
            pending.append(("vram", {"vram-reserve-mib": reserve}))
    for mode, delta in pending:
        trial = combine_trial(current, delta)
        try:
            candidate = launch(trial, None if mode == "vram" else mode)
        except ValueError as e:
            print(f"    skipped: {e}", flush=True)
            continue
        if power_limit(card) != limit:
            raise ValueError("GPU power limit changed during the run")
        if mode == "vram" and candidate.slots == result.slots:
            print("    unchanged slot count, keeping reserve")
            continue
        if accepts(result, candidate):
            current, result = trial, candidate
    if current != initial:
        # Reverse the process and fixture order to confirm the combined choice.
        try:
            again = launch(current, reverse=True)
        except ValueError as e:
            print(f"  combined result could not be repeated: {e}", flush=True)
            return initial
        control = launch(initial, reverse=True)
        if not accepts(control, again):
            print("  combined result did not repeat, keeping original decode and VRAM settings")
            return initial
    return current


def holds_with_slots(opt, a, words, work, changes):
    """The trials decode one request at a time: whether their pick also holds with every slot decoding."""
    slots = int(flag_value(words, "--batch") or 1)
    if slots < 2 or not changes:
        return True
    results = []
    for delta in (changes, {}):
        print(f"  {slots} requests at once, {delta or 'control'}", flush=True)
        cfg, plan = prepare(opt.engine, a, changed_words(words, delta), opt.ple_io, work, False)
        with session(cfg) as proc:
            state = probe(proc)
            samples = crowd(proc, slots, [fixture(plan["model"], n) for n in ("conv", "struct", "prose")])
            results.append(Result(samples, int(state["slots"]), headroom(plan["cards"][0], samples)))
        print("    " + results[-1].summary(), flush=True)
    return keeps(results[1], results[0])


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--model", help="limit tuning to this configured alias")
    ap.add_argument("--engine", default=str(ROOT / "bin" / ("qwada.exe" if sys.platform == "win32" else "qwada")))
    ap.add_argument("--ple-io", choices=["ram"], help="use RAM n-grams for the trials")
    stages = ("cpu", "hybrid", "short", "draft", "adapt", "vram")
    ap.add_argument("--stages", choices=stages, nargs="+", default=stages, help="default: all stages")
    ap.add_argument("--drafter", type=Path, action="append", default=[], help="additional local DFlash2 or DMTP path")
    ap.add_argument("--reserve-mib", type=int, help="compare this VRAM reserve instead of the automatic candidate")
    ap.add_argument("--output", type=Path, help="new file beside the original (default NAME.tuned.json)")
    ap.add_argument("--dry-run", action="store_true", help="check plans without loading weights")
    opt = ap.parse_args()
    try:
        if opt.drafter and (not opt.model or "draft" not in opt.stages or not all(p.exists() for p in opt.drafter)):
            raise ValueError("--drafter needs an existing path, one --model and the draft stage")
        if opt.reserve_mib is not None and "vram" not in opt.stages:
            raise ValueError("--reserve-mib needs the vram stage")
        if opt.output is None:
            opt.output = opt.config.with_suffix(".tuned.json")
        if not opt.dry_run and (opt.output.exists() or opt.output.parent.resolve() != opt.config.resolve().parent):
            raise ValueError("choose a new output filename beside the input config")
        raw = read_config(str(opt.config))
        settings = model_settings(build_parser(), ["--config", str(opt.config)],
                                  lambda path, groups: refused_flags(opt.engine, path, groups))
        selected = [(entry, a, words) for entry, (a, _, words, _) in zip(raw["models"], settings)
                    if not opt.model or a.alias == opt.model]
        if not selected or (opt.model and len(selected) != 1):
            raise ValueError("choose a unique configured alias with --model")
        for entry, a, words in selected:
            with tempfile.TemporaryDirectory() as work:
                cfg, plan = prepare(opt.engine, a, words, opt.ple_io, work)
                prompts = fixtures(plan["model"])
                card = plan["cards"][0]
                limit = power_limit(card)
                print(f"{a.alias or plan['model']} on {card['name']}, power limit {limit or 'unknown'}", flush=True)
                if opt.dry_run:
                    continue
                changes = prefill_search(cfg, plan, prompts, words, opt.stages)
                if set(opt.stages) & {"short", "draft", "adapt", "vram"} or "cpu" in opt.stages and not plan["share"]:
                    changes = search_sessions(opt, a, words, raw.get("engine", {}), work, changes)
                if not holds_with_slots(opt, a, words, work, changes):
                    print("  slower with every slot decoding, keeping the original settings")
                    changes = {}
                if power_limit(card) != limit:
                    raise ValueError("GPU power limit changed during the run")
                apply_changes(entry, changes)
                print(f"  selected {changes}" if changes else "  unchanged", flush=True)
                if changes:
                    print("  Placement and drafting can change outputs. Check quality before deployment.")
        if not opt.dry_run:
            with opt.output.open("x", encoding="utf-8") as out:
                json.dump(raw, out, indent=2, ensure_ascii=False)
                out.write("\n")
            print(f"Wrote {opt.output}")
    except (ValueError, OSError) as e:
        ap.error(str(e))


if __name__ == "__main__":
    main()
