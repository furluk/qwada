"""The server's end. From the first sign of it, new requests are refused with a 503.

  * Ctrl+C, Ctrl+Break, SIGTERM, a closed terminal or the page's "now": running replies end short, then the engine quits,
    which writes its conversations to disk and gives a reserved GPU back.
  * The page's other choice lets the running requests end first.
  * Ctrl+C or Ctrl+Break during the stop ends everything at once.
  * A restart is a stop, by either of the page's choices, after which serve/restart.py starts the server again. Any
    other stop meanwhile takes its place.
"""
from __future__ import annotations

import os
import signal
import subprocess
import threading
import time

from serve import restart
from serve.engine import gpu_claim, lifeline
from serve.engine.errors import EngineStuck, ModelBusy

RUNNING, AFTER_REQUESTS, NOW = 0, 1, 2
POLL_S = 0.2                                            # signal handlers only set the level: a lock there could deadlock
CLOSE_S = 4.0                                           # Windows ends a program about 5 s after its window was closed
KILL_S = 10.0
CTRL_C, CTRL_BREAK, CTRL_CLOSE = 0, 1, 2


def say(text: str) -> None:
    try:
        print(f"[server] {text}", flush=True)
    except (OSError, ValueError, RuntimeError):         # the terminal is gone, or a signal interrupted a print
        pass


class Stopper:
    def __init__(self, router, engine_bin: str | None = None):
        self.router, self.engine_bin = router, engine_bin
        self.level, self.killed, self.ended = RUNNING, False, threading.Event()
        self.again = None                               # a restart's command line
        self.replaced = False                           # the restarted server answers the console now
        router.stopper = self

    def ask(self, now: bool) -> None:
        """Stop the server; a later "now" overrides the wait for the running requests."""
        self.again, self.router.refusal = None, "the server is stopping"
        self.level = max(self.level, NOW if now else AFTER_REQUESTS)

    def restart(self, words: list[str], now: bool) -> None:
        """Stop the server and start `words` in its place."""
        if self.level != RUNNING and self.again is None:
            raise ModelBusy("the server is stopping")
        self.ask(now)
        self.again, self.router.refusal = words, "the server is restarting: try again in a few seconds"

    def interrupt(self) -> None:
        """Ctrl+C or Ctrl+Break: stop, and again: at once."""
        if self.level == NOW and self.again is None:
            self.kill()
        self.ask(now=True)

    def status(self) -> dict | None:
        """The stop under way, for the page."""
        if self.level == RUNNING:
            return None
        return {"now": self.level == NOW, "running": self.router.running, "restart": self.again is not None}

    def listen(self) -> None:
        """Take the signals and the console's events over. Main thread only."""
        if lifeline.WINDOWS:
            self._listen_console()
            return
        signal.signal(signal.SIGINT, lambda *_: self.interrupt())
        signal.signal(signal.SIGTERM, lambda *_: self.ask(now=True))   # a second one must not cut the engine's QUIT short
        if signal.getsignal(signal.SIGHUP) != signal.SIG_IGN:          # nohup
            signal.signal(signal.SIGHUP, lambda *_: self.ask(now=True))

    def _listen_console(self) -> None:
        """A handler thread per event, so that a second Ctrl+C works while the main thread waits for the engine."""
        import ctypes
        from ctypes import wintypes
        kind = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.DWORD)
        self._handler = kind(self._console)             # kept: Windows holds only its address
        k32 = ctypes.WinDLL("kernel32")
        k32.SetConsoleCtrlHandler.argtypes = (kind, wintypes.BOOL)
        k32.SetConsoleCtrlHandler(self._handler, True)

    def _console(self, event: int) -> bool:
        if self.replaced:
            if event == CTRL_CLOSE:                     # Windows ends this process soon after the window
                time.sleep(KILL_S)
            return True
        if event in (CTRL_C, CTRL_BREAK):
            self.interrupt()
            return True
        if event == CTRL_CLOSE:                         # the process ends when this returns
            lifeline.let_go()                           # an engine that needs longer quits by itself
            self.ask(now=True)
            self.ended.wait(CLOSE_S)
            return True
        return False

    def wait(self, failed=lambda: False) -> int:
        """Until the server is asked to stop (0) or `failed()` (1)."""
        while self.level == RUNNING:
            if failed():
                time.sleep(2)                           # the requests waiting for the load get its error
                self.ask(now=True)
                return 1
            time.sleep(POLL_S)
        return 0

    def finish(self, httpd, quiet: bool = False) -> None:
        """Refuse new requests, let the running ones end if asked to, then end the engines and the HTTP server."""
        router = self.router
        router.refuse()
        if self.level == AFTER_REQUESTS and router.running:
            say(f"{'restarting' if self.again else 'stopping'} after the running requests ({router.running}), Ctrl+C: "
                f"{'stop ' if self.again else ''}now")
            while self.level == AFTER_REQUESTS and router.running:
                time.sleep(POLL_S)
        if not quiet:
            say("stopping (Ctrl+C again to force)")
        router.stop()
        for s in router.services:
            proc = getattr(s.engine, "proc", None)
            starting = proc is not None and getattr(s.engine, "loading", False)
            if starting:                                # it reads a QUIT only after its load, and has nothing to save
                proc.kill()
                self._show_gpu([proc])
            for part in (None if starting else s.engine, s.vision):
                try:
                    if hasattr(part, "close"):
                        part.close()
                except EngineStuck as e:
                    say(f"error: {e}")
                    self.kill()
        httpd.shutdown()                                # last: requests get their 503 up to here
        while self.killed:                              # kill() ends the process, once the GPU is given back
            time.sleep(POLL_S)
        say("restarting" if self.again else "stopped")
        self.ended.set()

    def leave(self, httpd, code: int) -> int:
        """The process's exit code, after a restart where one was asked for."""
        if self.again is None:
            return code
        httpd.server_close()                            # the port is the next server's
        self.replaced = True
        return restart.run(self.again)

    def kill(self) -> None:
        """End the engines and this process at once. Called again, it does not even give the GPU back."""
        if self.killed:
            os._exit(130)
        self.killed = True
        say("ended at once, conversations not on disk are lost")
        procs = [getattr(part, "proc", None) for s in self.router.services for part in (s.engine, s.vision)]
        for proc in filter(None, procs):
            try:
                proc.kill()
            except OSError:
                pass
        self._show_gpu(procs)
        os._exit(130)

    def _show_gpu(self, procs: list) -> None:
        """Give back the cards that the ended engines had reserved."""
        ours = {proc.pid for proc in procs if proc}
        until = time.monotonic() + KILL_S
        while (left := [c for c in gpu_claim.claims() if c["pid"] in ours]) and time.monotonic() < until:
            if any(c["running"] for c in left):
                time.sleep(0.05)
                continue
            try:
                gpu_claim.release(self.engine_bin)
            except (OSError, subprocess.SubprocessError) as e:
                say(f"error: the GPU stays hidden from CUDA programs, run: qwada release-gpu ({e})")
            return
