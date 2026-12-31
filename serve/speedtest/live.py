"""Speed tests started from the web page. The test is the `qwada speedtest` program in a process of its own; the server's model
ends for it and starts again after it, with the settings it had."""
from __future__ import annotations

import subprocess
import sys
import threading
import time

from serve import ROOT
from serve.config import PARALLEL_MAX
from serve.engine import lifeline
from serve.engine.errors import ModelBusy
from serve.speedtest import plan, run, store, texts

REFUSAL = "a speed test is running: try again when it has ended"
END_S = 90
LIVE_S = 3                                  # seconds the page waits for the server under test
SLOT = ("id", "state", "tok_s", "generated", "max_tokens", "prompt_tokens", "prefill_done", "prefill_tok_s", "last_reply")


class SpeedTests:
    def __init__(self, router, engine_bin: str):
        self.router, self.engine_bin = router, engine_bin
        self.lock = threading.Lock()
        self.lines: dict = {}                           # by run: (store.changed(), its line in the list)
        self.id, self.turn, self.proc, self.stopping = None, None, None, False
        self.ended = threading.Event()
        self.ended.set()

    def answer(self, what: str, req: dict) -> dict:
        """The page's requests, by the name in their address."""
        do = {"": self.view, "live": self.live, "run": self.show, "plan": self.plan, "start": self.start, "continue": self.go_on, "stop": self.stop,
              "delete": self.delete, "wiki": self.wiki, "text": self.text}.get(what)
        if do is None:
            raise ValueError("no such request")
        return do(req)

    # ---- what the page shows

    def running(self) -> dict | None:
        """The test under way."""
        run_id = self.id
        if run_id is None:
            return None
        try:
            found = store.load(run_id)
        except (ValueError, OSError):
            return None
        return {"id": run_id, "waiting": found["state"] == "waiting", "requests": self.router.running, "stopping": self.stopping,
                "now": found["now"], "results": len(found["results"]), "started": found["started"]}

    def live(self, _req=None) -> dict:
        """The test under way and what the engine does at this moment, from the telemetry of the server under test."""
        found = self.running()
        port = ((found or {}).get("now") or {}).get("port")
        seen = run.get(port, "/metrics", LIVE_S) if port else None
        if not seen:
            return {"running": found, "engine": None}
        now, hardware = seen["live"], seen["hardware"]
        slots = (run.get(port, "/slots", LIVE_S) or []) if now["state"] in ("reading", "generating") else []
        return {"running": found, "engine": {
            "state": now["state"], "load": now["load"], "write": now["tok_s"], "read": now["prefill_tok_s_mean"],
            "slots": [{k: s[k] for k in SLOT} for s in slots], "gpus": hardware.get("gpus") or [], "cpu": hardware.get("cpu"),
            "ram_used": hardware.get("ram_used"), "ram_total": hardware.get("ram_total")}}

    def view(self, _req=None) -> dict:
        raw, file, saved = self.router.settings.in_use()
        models = []
        for entry in raw["models"]:
            m, own = plan.known(raw, entry), {**plan.named(raw.get("engine", {})), **plan.named(entry)}
            models.append({"alias": plan.alias_of(entry), "title": m.title if m else plan.alias_of(entry), "known": m is not None,
                           "longest": plan.longest(raw, entry), "slots": int(own.get("parallel", 1))})
        return {"config": file.name, "saved": saved, "models": models, "lengths": plan.LENGTHS, "slots_max": PARALLEL_MAX,
                "keep_free_gib": plan.KEEP_FREE, "tune": self.router.settings.tune_command(), "ram": self.router.settings.ram(), "own": texts.own_texts(),
                "wiki": {"there": texts.wiki_file().is_file(), "bytes": texts.WIKI_BYTES},
                "texts": [{"key": k, "title": t.title, "about": t.about} for k, t in texts.KINDS.items()],
                "running": self.running(), "runs": self._lines()}

    def _lines(self) -> list[dict]:
        """The list of the runs. The page asks often, so an ended run is read only once."""
        lines = {}
        for run_id in store.ids():
            try:
                mark, known = store.changed(run_id), self.lines.get(run_id)
                lines[run_id] = known if known and known[0] == mark and known[1]["state"] not in store.ACTIVE else (mark, self._line(store.load(run_id)))
            except (ValueError, OSError, KeyError):
                pass
        self.lines = lines
        return [line for _, line in lines.values()]

    @staticmethod
    def _line(r: dict) -> dict:
        return {"id": r["id"], "state": r["state"], "started": r["started"], "ended": r["ended"], "config": r["config"]["name"],
                "models": list(r["ask"]["models"]), "slots": r["ask"]["slots"], "texts": r["ask"]["texts"], "results": len(r["results"]),
                "version": r["version"]}

    def show(self, req: dict) -> dict:
        found = store.load(req.get("id"))
        return {**found, "rows": run.summary(found), "running": found["id"] == self.id}

    def _asked(self, req: dict) -> tuple[dict, object, bool, plan.Ask]:
        raw, file, saved = self.router.settings.in_use()
        return raw, file, saved, plan.Ask.read(req, raw)

    def plan(self, req: dict) -> dict:
        raw, _, _, ask = self._asked(req)
        ram = self.router.settings.ram()
        return {**plan.view(raw, ask, ram["free"] + ram["held"], plan.earlier(store.runs(plan.EARLIER))), "ram": ram}

    # ---- the texts

    def wiki(self, _req) -> dict:
        texts.download()
        return self.view()

    def text(self, req: dict) -> dict:
        if not isinstance(req.get("name"), str) or not isinstance(req.get("text"), str):
            raise ValueError("a name and a text are needed")
        return {"name": texts.keep_own(req["name"], req["text"]), "own": texts.own_texts()}

    # ---- running one

    def start(self, req: dict) -> dict:
        raw, file, saved, ask = self._asked(req)
        self._ready(ask)
        with self.lock:
            self._free()
            found = run.new(raw, file, ask, "waiting")
            if not saved:
                found["config"]["changed"] = True
                store.save(found)
            return self._begin(found)

    def go_on(self, req: dict) -> dict:
        found = store.load(req.get("id"))
        self._ready(plan.Ask.read(found["ask"], found["config"]["raw"]))
        with self.lock:
            self._free()
            if found["state"] in store.ACTIVE:
                raise ModelBusy("this speed test runs in another program")
            run.claim(found, "waiting")
            return self._begin(found)

    @staticmethod
    def _ready(ask: plan.Ask) -> None:
        if "prose" in ask.texts and not texts.wiki_file().is_file():
            raise ValueError("the Wikipedia text is not downloaded yet")

    def _free(self) -> None:
        if self.id is not None:
            raise ModelBusy("a speed test is running already")

    def _begin(self, found: dict) -> dict:
        self.id, self.turn, self.proc, self.stopping = found["id"], None, None, False
        self.ended.clear()
        try:
            self.turn = self.router.step_aside(lambda: self._work(found["id"]), REFUSAL)
        except ModelBusy:
            self.id = None
            self.ended.set()
            found.update(state="stopped", ended=time.time())
            store.save(found)
            raise
        print(f"[server] speed test {found['id']}: the model ends for it and starts again after it", flush=True)
        return {"id": found["id"]}

    def _work(self, run_id: str) -> None:
        """The router's job: the test's process, until it ends."""
        folder, code = store.folder(run_id), None
        try:
            with open(folder / "output.txt", "a", encoding="utf-8") as out:
                with self.lock:
                    if not self.stopping:
                        self.proc = lifeline.popen(
                            [sys.executable, "-m", "serve.speedtest", "--engine-bin", self.engine_bin, "--serve-run", run_id], cwd=str(ROOT),
                            stdin=subprocess.PIPE, stdout=out, stderr=subprocess.STDOUT, env=run.environment())
                if self.proc is not None:
                    code = self.proc.wait()
                    with self.lock:
                        self.proc.stdin.close()
        finally:
            self._finished(run_id, code)

    def _finished(self, run_id: str, code: int | None) -> None:
        found = store.load(run_id)
        if found["state"] == "waiting" or code not in (None, 0, 1):
            found.update(state="stopped" if self.stopping else "failed", ended=time.time(), now=None)
            if not self.stopping:
                said = (store.folder(run_id) / "output.txt").read_text(encoding="utf-8", errors="replace").split("\n")
                found["problems"].append({"text": next((x.strip() for x in reversed(said) if x.strip()), "the test did not start")})
            store.save(found)
        print(f"[server] speed test {run_id}: {found['state']}", flush=True)
        self.id = self.turn = self.proc = None
        self.ended.set()

    def stop(self, _req=None) -> dict:
        """What is measured stays; the page can go on with it later."""
        with self.lock:
            run_id = self.id
            if run_id is None:
                return {"status": "not running"}
            self.stopping = True
            if self.turn is not None and self.router.call_off(self.turn):
                self._finished(run_id, None)
            elif self.proc is not None and self.proc.stdin is not None:
                try:
                    self.proc.stdin.close()
                except OSError:
                    pass
        return {"status": "stopping"}

    def close(self) -> None:
        """The server ends: the test's engine first."""
        self.stop()
        self.ended.wait(END_S)

    def delete(self, req: dict) -> dict:
        if req.get("id") == self.id:
            raise ModelBusy("this speed test is running")
        store.delete(req.get("id"))
        return self.view()
