"""What setup needs to know about this machine."""
from __future__ import annotations

import json
import shutil
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path

import psutil

GIB = 1 << 30


@dataclass
class Card:
    index: int                              # as nvidia-smi numbers it
    name: str
    vram: float                             # GiB


@dataclass
class Machine:
    ram: float                              # GiB installed
    free_ram: float                         # GiB programs can still take
    cards: list[Card] = field(default_factory=list)
    problem: str = ""                       # why no card can be used
    windows: bool = sys.platform == "win32"

    def refresh(self) -> None:
        self.free_ram = psutil.virtual_memory().available / GIB


def _run(cmd: list[str]) -> str:
    return subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=60).stdout


def _cards(engine: str) -> tuple[list[Card], str]:
    """The cards the engine can run on, fastest first, or why there are none."""
    try:
        plan = json.loads(_run([engine, "--gpu-plan", "--gpu", "auto"]).strip().splitlines()[-1])
    except (OSError, subprocess.SubprocessError, ValueError, IndexError):
        return [], f"{engine} does not run: build QwAda first"
    if plan.get("error"):
        return [], plan["error"]
    vram = {}
    try:
        for line in _run(["nvidia-smi", "--query-gpu=index,memory.total", "--format=csv,noheader,nounits"]).splitlines():
            index, mib = line.split(",")
            vram[int(index)] = int(mib) / 1024
    except (OSError, subprocess.SubprocessError, ValueError):
        pass
    return [Card(c["smi"], c["name"], vram.get(c["smi"], 0)) for c in plan.get("cards", [])], ""


def read_machine(engine: str) -> Machine:
    mem = psutil.virtual_memory()
    cards, problem = _cards(engine)
    return Machine(mem.total / GIB, mem.available / GIB, cards, problem)


def free_disk(folder: Path) -> int:
    """Bytes free where `folder` is or will be."""
    while not folder.exists() and folder != folder.parent:
        folder = folder.parent
    return shutil.disk_usage(folder).free
