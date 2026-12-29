"""Which engine hides a GPU from other CUDA programs (--exclusive-cuda), read from the marker files it leaves."""
from __future__ import annotations

import subprocess
import tempfile
import threading
import time
from pathlib import Path

import psutil

PREFIX = "qwada-cuda-claim-"                             # src/platform/gpu.cpp writes them
FILETIME_EPOCH_S = 11_644_473_600                        # 1601 to 1970


def _running(pid: int, started: int) -> bool:
    """Whether the process that made the marker still runs: a pid is reused, so its start time counts too."""
    try:
        return abs(psutil.Process(pid).create_time() + FILETIME_EPOCH_S - started / 1e7) < 2
    except psutil.NoSuchProcess:
        return False
    except psutil.Error:
        return True


def claims(folder: str | None = None) -> list[dict]:
    """Each hidden card: {"pid", "bus", "running"}."""
    out = []
    for path in Path(folder or tempfile.gettempdir()).glob(PREFIX + "*.txt"):
        try:
            fields = dict(line.split(" ", 1) for line in path.read_text(encoding="utf-8").splitlines() if " " in line)
            pid = int(fields["pid"])
            out.append({"pid": pid, "bus": fields["bus"], "running": _running(pid, int(fields["started"]))})
        except (OSError, KeyError, ValueError):          # gone meanwhile, or not a marker
            continue
    return out


def release(engine_bin: str) -> str:
    """`qwada release-gpu`: shows the cards of ended engines again; what it said."""
    run = subprocess.run([engine_bin, "release-gpu"], capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=30)
    return run.stdout.strip()


class Watch:
    """Follows the reservations for the web page, and gives back a card an ended engine left hidden."""
    EVERY_S = 2.0

    def __init__(self, router, engine_bin: str):
        self.router, self.engine_bin = router, engine_bin
        self.found: list[dict] = []
        self.note = None                                 # what the last release said, until an engine hides a card again

    def start(self) -> None:
        threading.Thread(target=self._loop, daemon=True, name="gpu-claims").start()

    def _loop(self) -> None:
        left = False                                     # seen on the last round too: a starting engine clears it itself
        while True:
            left = self.look(left)
            time.sleep(self.EVERY_S)

    def look(self, left: bool) -> bool:
        """One round; whether a card is hidden by an ended engine."""
        self.found = claims()
        ended = any(not c["running"] for c in self.found)
        if ended and left and not any(s.loading for s in self.router.services):
            try:
                self.note = release(self.engine_bin)
            except (OSError, subprocess.SubprocessError) as e:
                self.note = f"the GPU could not be given back: {e}"
            print(f"[server] warning: the engine ended with the GPU reserved: {self.note}", flush=True)
            self.found = claims()
        elif any(c["running"] for c in self.found):
            self.note = None
        return ended

    def state(self, svc) -> dict:
        """The reservation as the page shows it: `wanted` by the setting, `reserved` now, `left` by an ended engine."""
        engine = svc.engine
        wanted = svc.gpu_hidden if svc.gpu_hidden is not None else "--exclusive-cuda" in engine.spawn[1]
        pid = getattr(getattr(engine, "proc", None), "pid", None)
        return {"wanted": wanted, "reserved": any(c["running"] and c["pid"] == pid for c in self.found),
                "left": any(not c["running"] for c in self.found), "note": self.note,
                "others": [c["pid"] for c in self.found if c["running"] and c["pid"] != pid]}
