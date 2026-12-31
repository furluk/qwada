"""Runs a speed test: starts the server for each model and number of requests, measures and keeps the results."""
from __future__ import annotations

import http.client
import json
import os
import socket
import statistics
import subprocess
import sys
import threading
import time
from dataclasses import asdict
from pathlib import Path

import psutil

from serve import ROOT
from serve.engine import lifeline
from serve.setup import plan as setup_plan
from serve.setup.catalog import GIB
from serve.speedtest import plan, store, texts
from serve.speedtest.measure import Client, Stopped, measure

START_S, END_S = 900, 120
SMI = ("clocks.sm", "clocks.mem", "power.draw", "memory.used", "temperature.gpu")


def free_ram() -> float:
    return psutil.virtual_memory().available / GIB


def smi(card: str, *fields: str) -> list[str]:
    try:
        out = subprocess.run(["nvidia-smi", "-i", card, f"--query-gpu={','.join(fields)}", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=30).stdout
        return [x.strip() for x in out.strip().split(",")]
    except (OSError, subprocess.SubprocessError):
        return []


def machine(card: str) -> dict:
    """What the numbers were measured on."""
    from serve.util import dram
    from serve.util.telemetry import cpu_name
    got = smi(card, "name", "driver_version", "power.limit", "memory.total")
    gpu = dict(zip(("name", "driver", "power_limit", "memory"), got)) if len(got) == 4 else {}
    return {"gpu": gpu.get("name"), "driver": gpu.get("driver"), "power_limit": gpu.get("power_limit"), "vram_mib": gpu.get("memory"),
            "cpu": cpu_name(), "ram": psutil.virtual_memory().total / GIB, "dram": dram.describe(),
            "system": sys.platform}


def environment() -> dict:
    """The test's processes write UTF-8, a line at a time."""
    return {**os.environ, "PYTHONIOENCODING": "utf-8", "PYTHONUNBUFFERED": "1"}


def claim(run: dict, state: str) -> None:
    """The run is this process's from now on."""
    me = psutil.Process()
    run.update(state=state, pid=me.pid, pid_time=me.create_time(), ended=None)
    store.save(run)


def new(raw: dict, file: Path, ask: plan.Ask, state: str = "running") -> dict:
    """A run that is kept from now on, with the whole config as it is."""
    me = psutil.Process()
    run = {"state": state, "pid": me.pid, "pid_time": me.create_time(), "started": time.time(), "ended": None,
           "config": {"name": file.name, "path": str(file), "raw": raw}, "ask": asdict(ask), "machine": None, "version": None,
           "loads": [], "left_out": [], "results": [], "problems": [], "now": None}
    store.create(run)
    return run


class Gpu:
    """The card's figures while a model is measured."""

    def __init__(self, card: str):
        self.rows: list[list[float]] = []
        try:
            self.proc = lifeline.popen(["nvidia-smi", "-i", card, f"--query-gpu={','.join(SMI)}", "--format=csv,noheader,nounits", "-l", "2"],
                                       stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
        except OSError:
            self.proc = None
            return
        threading.Thread(target=self._read, daemon=True).start()

    def _read(self) -> None:
        for line in self.proc.stdout:
            try:
                self.rows.append([float(x) for x in line.split(",")])
            except ValueError:
                pass

    def stop(self) -> dict | None:
        """Clocks under load, and the most power, VRAM and heat."""
        if self.proc is not None:
            self.proc.kill()
            self.proc.wait()
        rows = list(self.rows)
        if not rows:
            return None
        top = max(r[2] for r in rows)
        busy = [r for r in rows if r[2] > top / 2]
        return {"core_mhz": statistics.median(r[0] for r in busy), "memory_mhz": statistics.median(r[1] for r in busy),
                "power_w": top, "vram_mib": max(r[3] for r in rows), "temperature": max(r[4] for r in rows)}


def get(port: int, path: str, timeout: float = 10):
    """What the server under test answers; None when it does not."""
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout)
    try:
        conn.request("GET", path)
        return json.loads(conn.getresponse().read())
    except (OSError, http.client.HTTPException, ValueError):
        return None
    finally:
        conn.close()


class Server:
    """The server under test: this program's own, with one model, on a free port of this PC."""

    def __init__(self, engine: str, config: dict, folder: Path, name: str):
        self.log = folder / f"{name}.log"
        file = folder / f"{name}.json"
        file.write_text(setup_plan.text_of(config), encoding="utf-8")
        with socket.create_server(("127.0.0.1", 0)) as s:
            self.port = s.getsockname()[1]
        with open(self.log, "a", encoding="utf-8") as out:
            self.proc = lifeline.popen([sys.executable, "-m", "serve.server", "--config", str(file), "--engine-bin", engine, "--port", str(self.port)],
                                       cwd=str(ROOT), stdin=subprocess.DEVNULL, stdout=out, stderr=subprocess.STDOUT, env=environment())

    def ready(self, stopped: threading.Event) -> None:
        """Until the model is loaded; RuntimeError with the reason when it is not."""
        end = time.monotonic() + START_S
        while time.monotonic() < end:
            if stopped.is_set():
                raise Stopped
            if self.proc.poll() is not None:
                raise RuntimeError(self.why())
            seen = get(self.port, "/health") or {}
            if seen.get("loaded") and not seen.get("loading"):
                return
            stopped.wait(.5)
        raise RuntimeError("the model did not load in time")

    def why(self) -> str:
        """The server's last error line."""
        lines = [x.strip() for x in self.log.read_text(encoding="utf-8", errors="replace").splitlines() if x.strip()]
        return next((x for x in reversed(lines) if "error" in x.lower()), lines[-1] if lines else "the server ended")[-400:]

    def stop(self) -> None:
        """Ends it the clean way, which gives the GPU and the RAM back."""
        if self.proc.poll() is None:
            conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=10)
            try:
                conn.request("POST", "/v1/stop", '{"now": true}', {"Content-Type": "application/json"})
                conn.getresponse().read()
                self.proc.wait(END_S)
            except (OSError, http.client.HTTPException, subprocess.TimeoutExpired):
                pass
            finally:
                conn.close()
        if self.proc.poll() is None:
            from serve.setup.steps import end_tree
            end_tree(self.proc.pid)
            self.proc.wait(END_S)


def stay_awake(on: bool) -> None:
    """Windows: no sleep while the test runs."""
    if sys.platform == "win32":
        import ctypes
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000001 if on else 0x80000000)


def key(r: dict) -> tuple:
    return r["alias"], r["slots"], r["text"], r["n"], r["rep"]


class Runner:
    """Measures what a kept run still lacks. `say` gets a line for each step."""

    def __init__(self, run: dict, engine: str, say=print):
        self.run, self.engine, self.say = run, engine, say
        self.folder, self.raw = store.folder(run["id"]), run["config"]["raw"]
        self.ask = plan.Ask.read(run["ask"], self.raw)
        self.stopped, self.client, self.port = threading.Event(), None, None
        self.left, self.total = 0.0, None               # seconds, measurements

    def stop(self) -> None:
        self.stopped.set()
        if self.client is not None:
            self.client.stop()

    def _now(self, step: str, **more) -> None:
        self.run["now"] = {"step": step, "since": time.time(), "left_s": round(self.left), "total": self.total, "port": self.port, **more}
        store.save(self.run)

    def _problem(self, alias: str, slots: int, text: str) -> None:
        self.run["problems"].append({"alias": alias, "slots": slots, "text": text})
        self.say(f"  ! {text}")

    def execute(self) -> str:
        """All of it; the state it ends in."""
        run, state = self.run, "failed"
        run.update(problems=[], left_out=[], machine=machine(plan.card_of(self.raw, next(iter(self.ask.models)))))
        claim(run, "running")
        self.before = plan.earlier(store.runs(plan.EARLIER))
        stay_awake(True)
        try:
            self._now("starting")
            for alias in self.ask.models:
                for slots in self.ask.slots:
                    self._combo(alias, slots)
            state = "done"
        except (Stopped, KeyboardInterrupt):
            state = "stopped"
        finally:
            stay_awake(False)
            run.update(state=state, ended=time.time(), now=None)
            store.save(run)
        return state

    def _done(self) -> set:
        return {key(r) for r in self.run["results"]}

    def _combo(self, alias: str, slots: int) -> None:
        done, free = self._done(), free_ram()
        lengths = self.ask.lengths(alias)
        if all((alias, slots, k, n, i) in done for n in lengths for k in self.ask.texts for i in range(self.ask.repeats(n))):
            return
        found = plan.combo(self.raw, alias, slots, self.ask, free)
        for out in found.left_out:
            self.run["left_out"].append({"alias": alias, "slots": slots, **out, "free": free})
            self.say(f"{alias}, {slots} at once: prompts of {out['n']:,} tokens left out, they need {out['need']:.0f} GiB of RAM and "
                     f"{self.ask.limit(free):.0f} GiB is there for the test")
        for load in found.loads:
            if self.stopped.is_set():
                raise Stopped
            todo = [(n, k, i) for n in load.lengths for i in range(self.ask.repeats(n)) for k in self.ask.texts
                    if (alias, slots, k, n, i) not in done]
            if todo:
                self._measure_all(load, todo, free)

    def _rest(self, begun: float = 0) -> None:
        """What is left of the whole test, in seconds; `begun`: what of it the present load has behind it."""
        left = plan.missing(self.ask, plan.combos(self.raw, self.ask, max(free_ram(), self.free)), self._done())
        self.left = plan.duration(self.raw, left, self.before) - begun
        self.total = len(self.run["results"]) + sum(len(x) for _, x in left)

    def _measure_all(self, load: plan.Load, todo: list, free: float) -> None:
        run, alias, slots = self.run, load.alias, load.slots
        self.free = free
        self._rest()
        about = {**asdict(load), "free": free, "at": time.time(), "load_s": None, "gpu": None}
        run["loads"].append(about)
        self.say(f"{alias}, {slots} at once: loading, {free:.0f} GiB of RAM free")
        server = Server(self.engine, plan.config_for(self.raw, Path(run["config"]["path"]).parent, load), self.folder, f"{len(run['loads']):02d}-{slots}-{load_name(alias)}")
        self.port = server.port
        gpu, began = None, time.monotonic()
        known: dict = {}                                # what was last measured, for who watches
        try:
            self._now("loading", alias=alias, slots=slots)
            server.ready(self.stopped)
            about["load_s"] = time.monotonic() - began
            run["version"] = (get(server.port, "/props") or {}).get("build_info") or run["version"]
            self.client = client = Client(server.port, alias)
            if self.stopped.is_set():
                raise Stopped
            pieces, gpu = texts.Texts(self.ask.own), Gpu(plan.card_of(self.raw, alias))
            pieces.taken = 100 * len(run["loads"])      # a run that goes on takes other places
            begun = plan.load_seconds(plan.known(self.raw, plan.entry_of(self.raw, alias)), self.before)
            self._rest(begun)
            self._now("warming up", alias=alias, slots=slots, for_s=plan.WARM_S)
            kind = self.ask.texts[0]
            client.warm_up(pieces, kind, texts.KINDS[kind].first, slots, plan.WARM_S)
            for n, kind, rep in todo:
                self._rest(begun + plan.WARM_S)
                step = {"alias": alias, "slots": slots, "n": n, "text": kind, "rep": rep, "of": self.ask.repeats(n)}

                def tell(part, step=step, **speeds):
                    known.update(speeds)
                    self._now("measuring", part=part, **known, **step)
                tell("prompts")
                spec = texts.KINDS[kind]
                got = measure(client, pieces, kind, spec, slots, min(n, load.context - 2 * spec.reply - plan.MARGIN), tell)
                known.update(read=got["prefill"], write=got["decode"])
                run["results"].append({"alias": alias, "slots": slots, "text": kind, "n": n, "rep": rep, "load": len(run["loads"]) - 1, **got})
                store.save(run)
                self.say(f"  {size(n):>5} {kind:7} read {got['prefill']:7,.0f} tok/s, write {got['decode'] or 0:6,.0f} tok/s, first token "
                         f"after {clock(got['first'])}, of the follow-up after {clock(got['next'])}")
        except RuntimeError as e:
            self._problem(alias, slots, f"{alias}, {slots} at once: {e}")
        finally:
            self.client = self.port = None
            if gpu is not None:
                about["gpu"] = gpu.stop()
            if not self.stopped.is_set():
                self._now("unloading", alias=alias, slots=slots, wrote=known.get("wrote"))
            server.stop()


def load_name(alias: str) -> str:
    return "".join(c if c.isalnum() or c in ".-" else "_" for c in alias)[:60]


def size(n: int) -> str:
    return f"{n >> 20}M" if n >= 1 << 20 and n % (1 << 20) == 0 else f"{n >> 10}K" if n % 1024 == 0 else f"{n:,}"


def clock(seconds: float | None) -> str:
    """A time as people say it: 6.55 s, 15 min 03 s, 1 h 02 min."""
    if seconds is None:
        return "-"
    if seconds < 59.95:
        return f"{seconds:.{1 if seconds >= 10 else 2}f} s"
    whole, minutes = round(seconds), round(seconds / 60)
    return f"{whole // 60} min {whole % 60:02} s" if whole < 3600 else f"{minutes // 60} h {minutes % 60:02} min"


def summary(run: dict) -> list[dict]:
    """The medians: a row for each model, number of requests, text and prompt length."""
    rows: dict = {}
    for r in run["results"]:
        rows.setdefault((r["alias"], r["slots"], r["text"], r["n"]), []).append(r)
    out = []
    for (alias, slots, text, n), found in rows.items():
        row = {"alias": alias, "slots": slots, "text": text, "n": n, "reps": len(found)}
        for name in ("prompt", "prefill", "decode", "first", "last", "next", "reply"):
            values = [r[name] for r in found if r.get(name) is not None]
            row[name] = statistics.median(values) if values else None
        out.append(row)
    return out
