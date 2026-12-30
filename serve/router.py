"""Router: one Service per configured model, one model loaded at a time, requests picking theirs by name.

A swap ends one engine process and starts the next. A request holds a turn from before its model is used until its reply
ends. Turns follow one rule, so mixed traffic cannot starve or thrash:
  * A request for the loaded model goes at once while nothing waits. Once a request for another model waits, later
    arrivals queue behind it, whatever their model.
  * The queue's head decides the next model. Its swap starts when every running request has finished.
  * A loaded model takes all the requests queued for it at that moment, in one batch.
  * A failed load fails that batch with the load's error and the queue moves on; the next request for it tries again.
  * A reload with other settings queues like a request for another model; requests behind it get the new settings.
  * So does a switch to another config file, which replaces the services: requests behind it go to the model of their name.
  * A job of the server's own, the speed test, gets the GPU and the RAM the same way: the loaded model ends for it and
    starts again after it. Requests are refused from the moment it is asked for.
  * A request that names no model takes the one that runs when its turn comes.
"""
from __future__ import annotations

import collections
import threading
import time

from serve.engine.errors import EngineDied, EngineStartError, EngineStuck, GpuBusy, ModelBusy
from serve.free_ram import FreeRam

WAITING, GRANTED, FAILED, LEFT = "waiting", "granted", "failed", "left"


class Turn:
    """A request's place: waiting in the queue, then granted until it leaves. A preload holds nothing once granted."""
    __slots__ = ("svc", "state", "error", "holds", "at", "change", "undo", "to", "named", "job")

    def __init__(self, svc, holds: bool = True, change=None, undo=None, to=None):
        self.svc, self.holds, self.state, self.error, self.at = svc, holds, WAITING, None, time.time()
        self.to = to                                    # a switch's: (the services that take over, the first to start)
        self.change, self.undo = change, undo           # a reload's: called with the engine stopped
        self.named = True                               # the request asked for this model
        self.job = None                                 # step_aside()'s


def load_failure(name: str, e: Exception) -> Exception:
    """The error a waiting request gets for a failed load: the kind the API maps to its status, naming the model."""
    text = f"{name} did not load: {e}"
    if isinstance(e, EngineStartError):
        return EngineStartError(text, e.log)
    return (type(e) if isinstance(e, (GpuBusy, EngineStuck)) else EngineDied)(text)


class Router:
    def __init__(self, services: list):
        self.services = list(services)
        self.front = self.services[0]                   # holds the settings every model shares: key, hosts, image sources
        self.current = self.front if len(self.services) == 1 else None
        self.cv = threading.Condition()
        self.queue: collections.deque[Turn] = collections.deque()
        self.running = 0                                # granted requests that have not left
        self.swap = None                                # the swap under way: {"from", "to", "phase", "since"}
        self.swaps = 0                                  # swaps done since start
        self.errors: dict[int, str] = {}                # id(service) -> its last load's failure, until one succeeds
        self.last = self.front                          # the model used last: what a request that names none gets
        self.refusing = self.stopping = False           # no new requests; then also no engine
        self.refusal = "the server is stopping"        # what the refused ones are told
        self.stopper = None                             # ends the server, where it runs as a program
        self.worker = None
        self.settings = None                            # the page's settings, for a server with a config file
        self.free_ram = FreeRam(self)
        self.speedtests = None                          # the page's speed tests, for a server with a config file
        self.gpu_watch = None                           # who has the GPU reserved, where the engine can do that

    @property
    def multi(self) -> bool:
        return len(self.services) > 1

    def service_for(self, name) -> object | None:
        """The service answering to `name`: a listed name or a model file's name; no name: the model that runs."""
        if name in (None, ""):
            with self.cv:
                return self._present()
        if isinstance(name, str):
            for svc in self.services:
                if name in svc.served_names():
                    return svc
        return None

    def _present(self):
        """The model that runs when a request arriving now gets its turn. Caller holds the lock."""
        if self.swap:
            return self.swap["svc"]
        return next((t.svc for t in self.queue if not t.change and not t.job), self.current or self.last)

    def shown(self):
        """The service the status routes describe: the swap's target, else the loaded model, else the first."""
        with self.cv:
            target = self.swap["svc"] if self.swap else self.current
        return target or self.front

    def models(self) -> list[dict]:
        """What /v1/models lists: every configured model, loaded or not."""
        out = []
        for svc in self.services:
            model = svc.model_entry()
            why = self.errors.get(id(svc))
            if why and model["status"]["value"] == "unloaded":
                model["status"] = {"value": "failed", "error": why}
            out.append(model)
        return out

    def swap_status(self) -> dict | None:
        """The swap under way, for /metrics and /health."""
        with self.cv:
            s = self.swap
            if not s:
                return None
            return {"from": s["from"], "to": s["svc"].model, "phase": s["phase"],
                    "elapsed_s": round(time.time() - s["since"], 1), "waiting": len(self.queue)}

    def metrics(self, svc) -> dict:
        """GET /metrics for `svc`, with the requests waiting for any model's turn and every model's row."""
        m = svc.metrics()
        now = time.time()
        with self.cv:
            waiting = [{"api": None, "model": t.svc.model, "prompt_tokens": None, "waited_s": round(now - t.at, 1)}
                       for t in self.queue if t.holds]
            running = self.running
        m["live"]["queued"] += len(waiting)
        m["live"]["queue"] = m["live"]["queue"] + waiting
        gpu = self.gpu_watch.state(svc) if self.gpu_watch else None
        return {**m, "models": self.models(), "swap": self.swap_status(), "gpu_claim": gpu, "running": running,
                "settings": self.settings.status() if self.settings else None,
                "speedtest": self.speedtests.running() if self.speedtests else None,
                "stopping": self.stopper.status() if self.stopper else None}

    def join(self, svc, named: bool = True) -> Turn:
        """Take a turn for `svc`: granted at once when its model is loaded and nothing waits, else queued. A request that
        named no model takes the one running by now, if that writes its prompts the same way."""
        turn = Turn(svc)
        turn.named = named
        with self.cv:
            if not named and self._alike(self._present(), svc):
                turn.svc = self._present()
            if not self.swap:
                self._follow(turn)
            svc = turn.svc
            if self.refusing:
                turn.state, turn.error = FAILED, EngineDied(self.refusal)
            elif turn.state == FAILED:
                pass
            elif self.current is svc and not self.swap and not self.queue:
                turn.state = GRANTED
                self.running += 1
            else:
                self.queue.append(turn)
                self._start_worker()
                self.cv.notify_all()
        return turn

    def join_loaded_vision(self) -> Turn | None:
        """Reserve the current vision service without ever joining the swap queue."""
        with self.cv:
            svc = self.current
            if (self.refusing or self.swap or self.queue or svc is None or svc.vision is None
                    or svc.loading or not svc.loaded() or svc._vision_down() or getattr(svc.engine, "asleep", False)):
                return None
            turn = Turn(svc)
            turn.state = GRANTED
            self.running += 1
            return turn

    def preload(self, svc) -> None:
        """Load `svc` through the queue, with no request behind it."""
        with self.cv:
            self.queue.append(Turn(svc, holds=False))
            self._start_worker()
            self.cv.notify_all()

    def reload(self, svc, change, undo) -> Turn:
        """Restart the loaded `svc` once the running requests have ended: `change()` between stop and start, `undo()` and
        another start when that fails. The turn tells how it went."""
        with self.cv:
            turn = Turn(svc, holds=False, change=change, undo=undo)
            self.queue.append(turn)
            self._start_worker()
            self.cv.notify_all()
        return turn

    def switch(self, services: list, first, change, undo) -> Turn:
        """Go over to other services once the running requests have ended: `change()` installs them, and `first` of them
        starts if a model was loaded. When it does not start, `undo()` installs the old ones and theirs starts."""
        with self.cv:
            turn = Turn(self.current or self.front, holds=False, change=change, undo=undo, to=(services, first))
            self.queue.append(turn)
            self._start_worker()
            self.cv.notify_all()
        return turn

    def step_aside(self, job, refusal: str) -> Turn:
        """Call `job()` with no engine running, once the running requests have ended; a loaded model starts again after it.
        Until then further requests get `refusal`."""
        with self.cv:
            if self.refusing:
                raise ModelBusy(self.refusal)
            self.refusing, self.refusal = True, refusal
            turn = Turn(self.current or self.front, holds=False)
            turn.job = job
            self.queue.append(turn)
            self._start_worker()
            self.cv.notify_all()
        return turn

    def call_off(self, turn: Turn) -> bool:
        """Whether a job that waited is out of the queue; False once it has begun."""
        with self.cv:
            if turn.state != WAITING:
                return False
            self.queue.remove(turn)
            turn.state = LEFT
            self.refusing = False
            self.cv.notify_all()
            return True

    def install(self, services: list) -> None:
        """The services from now on, none of them loaded; the machine's sampler goes with them."""
        with self.cv:
            sampler, cards = getattr(self.front, "telemetry", None), self._cards()
            self.services, self.front, self.errors = list(services), services[0], {}
            self.current, self.last = None if self.multi else self.front, self.front
            for svc in self.services:
                svc.telemetry = sampler
        if sampler is not None and self._cards() != cards:
            sampler.stop()
            self.start_telemetry()

    def wait(self, turn: Turn, timeout: float | None) -> bool:
        """Whether `turn` is granted after up to `timeout` seconds; raises the load's error when it failed."""
        with self.cv:
            self.cv.wait_for(lambda: turn.state != WAITING, timeout)
            if turn.state == FAILED:
                raise turn.error
            return turn.state == GRANTED

    def leave(self, turn: Turn) -> None:
        """The request ended, or left while queued."""
        with self.cv:
            if turn.state == GRANTED and turn.holds:
                self.running -= 1
            elif turn.state == WAITING:
                self.queue.remove(turn)
            turn.state = LEFT
            self.cv.notify_all()

    def refuse(self) -> None:
        """The server is about to stop: the waiting and all further requests get an error, the running ones go on."""
        with self.cv:
            self.refusing = True
            for turn in self.queue:
                turn.state, turn.error = FAILED, EngineDied(self.refusal)
            self.queue.clear()
            self.cv.notify_all()

    def stop(self) -> None:
        """Shutdown: the waiting requests get an error and no swap starts."""
        self.refuse()
        with self.cv:
            self.stopping = True
            self.cv.notify_all()
        if self.speedtests is not None:
            self.speedtests.close()
        for svc in self.services:
            svc.stop()
        self.stop_telemetry()

    def vram(self, reserve_mib):
        """POST /v1/vram: the reserve is the machine's, so a model loaded later applies it too."""
        active = self.shown()
        for svc in self.services:
            if svc is not active:
                svc.vram_reserve = reserve_mib
        return active.vram(reserve_mib)

    def idle_sleep(self, seconds: float) -> None:
        """POST /v1/sleep with idle_seconds: every model sleeps after that long without requests, 0: none does."""
        for svc in self.services:
            svc.idle_sleep_s = seconds

    def _cards(self) -> list[int]:
        return list(dict.fromkeys(i for svc in self.services for i in (getattr(svc, "gpu_indices", None) or [0])))

    def start_telemetry(self) -> None:
        """One hardware sampler over the cards of every model; the speeds are the shown model's."""
        current = getattr(self.front, "telemetry", None)
        if current is None or current.stopped():
            from serve.util.telemetry import Telemetry
            sampler = Telemetry(extra=lambda: self.shown().telemetry_extra(), gpu_indices=self._cards())
            for svc in self.services:
                svc.telemetry = sampler

    def stop_telemetry(self) -> None:
        sampler = getattr(self.front, "telemetry", None)
        if sampler is not None:
            sampler.stop()

    def _start_worker(self) -> None:
        if self.worker is None:
            self.worker = threading.Thread(target=self._run, daemon=True, name="router")
            self.worker.start()

    def _grant_batch(self, svc) -> None:
        """Every queued request for `svc` goes now, up to a reload. Caller holds the lock."""
        for turn in list(self.queue):
            if turn.change or turn.job:
                break
            if turn.svc is not svc:
                continue
            self.queue.remove(turn)
            turn.state = GRANTED
            self.running += bool(turn.holds)
        self.cv.notify_all()

    def _fail_batch(self, svc, error: Exception) -> None:
        for turn in [t for t in self.queue if t.svc is svc and not t.change and not t.job]:
            self.queue.remove(turn)
            turn.state, turn.error = FAILED, error
        self.cv.notify_all()

    def _reload(self, turn: Turn) -> Exception | None:
        """End the engine and start it with the turn's change; the failure of a start that left no engine, or None."""
        svc, tries = turn.svc, turn.svc.start_tries
        svc.start_tries = 1                             # settings that fail once fail again
        failure = self._swap(svc, svc, len(self.queue), turn.change)
        if failure is None or self.stopping:
            turn.state, turn.error = (FAILED, failure) if failure else (GRANTED, None)
        else:
            print("[server] warning: going back to the settings from before", flush=True)
            svc.start_tries = tries
            turn.error = failure
            failure = self._swap(None, svc, len(self.queue), turn.undo)
            turn.state = FAILED
        svc.start_tries = tries
        return failure

    def _switch(self, turn: Turn, old) -> tuple:
        """The switch of switch(): (the service that is loaded or loads next, its failure)."""
        services, new = turn.to
        both = [*self.services, *services]
        failure = None
        if old is None or not old.loaded():
            turn.change()
            now = self.current
        else:
            tries, new.start_tries = new.start_tries, 1
            failure, now = self._swap(old, new, len(self.queue), turn.change), new
            new.start_tries = tries
        turn.error = failure
        if failure is not None and not self.stopping:
            print("[server] warning: going back to the config file from before", flush=True)
            self.swap["svc"] = old
            failure, now = self._swap(None, old, len(self.queue), turn.undo), old
        for svc in both:                                # those out of use now
            if svc in self.services:
                continue
            svc.stop()
            for part in (svc.engine, svc.vision):
                if hasattr(part, "close"):
                    part.close()
        with self.cv:
            turn.state = FAILED if turn.error else GRANTED
            for waiting in list(self.queue):
                self._follow(waiting)
                if waiting.state == FAILED:
                    self.queue.remove(waiting)
        return now, failure

    @staticmethod
    def _alike(a, b) -> bool:
        """Whether both write their prompts the same way."""
        return type(getattr(a, "dialect", None)) is type(getattr(b, "dialect", None))

    def _follow(self, turn: Turn) -> None:
        """A request whose service was replaced goes to the model of the same name; it fails when there is none or when
        that writes its prompts another way. Caller holds the lock."""
        old = turn.svc
        if old in self.services or turn.change or turn.job:
            return
        first = [] if turn.named else [self.swap["svc"] if self.swap else self.current or self.last]
        turn.svc = next((s for s in first + self.services if s in self.services and self._alike(s, old)
                         and (s.model == old.model or not turn.named)), None)
        if turn.svc is None:
            turn.svc = old
            turn.state, turn.error = FAILED, ValueError(f"{old.model} is not served any more: the server went over to another config file")

    def _aside(self, turn: Turn) -> None:
        """The job of step_aside(), between the end of the loaded model and its next start."""
        was, refusal = self.current, self.refusal
        if was is not None and not was.loaded():
            was = None
        try:
            if was is not None:
                was.swap_out()
            with self.cv:
                if self.multi:
                    self.current = None
                self.swap["phase"] = "speed test"
            turn.job()
        except Exception as e:  # noqa: BLE001 - the job tells its own errors; the server goes on
            print(f"[server] error: {e}", flush=True)
            turn.error = e
        with self.cv:
            if self.refusal is refusal and not self.stopping:   # a stop meanwhile has its own
                self.refusing = False
            again = was is not None and not self.refusing
            self.swap = {**self.swap, "svc": was, "from": None, "phase": "loading", "since": time.time()} if again else None
            self.cv.notify_all()
        if again:
            self._ended(was, self._swap(None, was, len(self.queue)))

    def _ended(self, svc, failure: Exception | None) -> None:
        """The swap to `svc` is over: its requests go, or fail with it."""
        with self.cv:
            if failure is None or not self.multi:
                self.current = self.last = svc
            if failure is None:
                self.swaps += 1
                self.errors.pop(id(svc), None)
                self._grant_batch(svc)
            else:
                self.errors[id(svc)] = str(failure)
                self._fail_batch(svc, load_failure(svc.model, failure))
            self.swap = None
            self.cv.notify_all()

    def _run(self) -> None:
        while True:
            with self.cv:
                while True:
                    if self.stopping:
                        return
                    first = self.queue[0] if self.queue else None
                    head = first.svc if first else None
                    if first and first.job:
                        if self.running == 0:
                            break
                        self.cv.wait()
                    elif first and first.change and not first.to and head is not self.current:   # unloaded meanwhile: the next load has it
                        self.queue.popleft()
                        first.change()
                        first.state = GRANTED
                    elif head is not None and head is self.current and not first.change:
                        self._grant_batch(head)
                    elif head is not None and self.running == 0:
                        break
                    else:
                        self.cv.wait()
                if first.to:
                    head = first.to[1]
                self.swap = {"svc": head, "from": self.current.model if self.current else None,
                             "phase": "unloading" if self.current else "loading", "since": time.time()}
                old, waiting = self.current, len(self.queue)
                if first.change or first.job:
                    self.queue.popleft()
                if first.job:
                    first.state = GRANTED
            if first.job:
                self._aside(first)
                continue
            if first.to:
                head, failure = self._switch(first, old)
            else:
                failure = self._reload(first) if first.change else self._swap(old, head, waiting)
            self._ended(head, failure)

    def _swap(self, old, new, waiting: int, between=None) -> Exception | None:
        """End `old`, call `between`, start `new`; the failure, or None."""
        t = time.time()
        new.load_kind, new.loading = "weights", True    # the status routes show the load from now on
        if hasattr(new.engine, "load_status"):
            new.engine.load_status = {}
        what = "reloading" if old is new else f"swap {old.model} ->" if old else "loading"
        print(f"[server] {what} {new.model} ({waiting} waiting)", flush=True)
        try:
            if old is not None:
                old.swap_out()                          # at its QUIT the engine spills its conversations to disk
                with self.cv:
                    self.current = None
                    self.swap["phase"] = "loading"
            if between is not None:
                between()
            new.load()
        except Exception as e:  # noqa: BLE001 - any failure ends in the batch's error, and the server stays up for the others
            print(f"[server] error: {new.model} did not load: {e}", flush=True)
            return e
        finally:
            new.loading = False
        print(f"[server] swap: {new.model} ready in {time.time() - t:.1f} s", flush=True)
        return None
