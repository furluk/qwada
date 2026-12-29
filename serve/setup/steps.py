"""What setup does after the config is written: fetch the models, tune, and the state of that work for the page."""
from __future__ import annotations

import os
import subprocess
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import psutil

from serve import ROOT
from serve.engine import lifeline
from serve.setup import plan
from serve.setup.catalog import MODELS, Download, find_drafter

LOG_LINES = 400


@dataclass
class Step:
    title: str
    command: list[str]
    done: Callable[[], None] = lambda: None        # after the command succeeded
    size: int = 0                                  # bytes it brings into `folder`
    folder: Path | None = None
    files: tuple[str, ...] = ()

    def fetched(self) -> int:
        """Bytes of the step's files on the disk so far."""
        if self.folder is None:
            return 0
        parts = [self.folder / f for f in self.files] + list((self.folder / ".cache/huggingface/download").rglob("*.incomplete"))
        total = 0
        for p in parts:
            try:
                total += p.stat().st_size
            except OSError:                        # moved to its place meanwhile
                pass
        return min(total, self.size)


def _download(title: str, d: Download, models_dir: Path) -> Step:
    folder = models_dir / d.folder
    return Step(f"Download {title}", [sys.executable, "-u", "-m", "serve.setup.fetch", d.repo, str(folder), *d.files],
                size=d.size, folder=folder, files=d.files)


def missing(setup: plan.Setup) -> tuple[list[Step], int]:
    """The steps that bring every pack and drafter the settings use, and the disk space they take."""
    steps, size = [], 0
    for key, s in setup.models.items():
        m = MODELS[key]
        if plan.pack_of(m, setup) is None:
            steps.append(_download(m.title, m.download, setup.models_dir))
            size += m.download.size
            out = setup.models_dir / m.file
            part = out.with_name(out.name + ".part")
            for command in m.build:
                words = [w.format(models=setup.models_dir.as_posix(), out=part) for w in command]
                last = command is m.build[-1]
                steps.append(Step(f"Build the {m.title} pack" if last else f"Download {m.title}: {words[words.index('--part') + 1]} tensors",
                                  [sys.executable, "-u", str(ROOT / words[0]), *words[1:], *(["--force"] if last else [])],
                                  done=(lambda part=part, out=out: part.replace(out)) if last else lambda: None))
            size += m.build_size + (m.size if m.build else 0)
        for d in m.drafters:
            if d.key == s.drafter and find_drafter(d, setup.models_dir) is None:
                steps.append(_download(f"{m.title}'s {d.title} drafter", d.download, setup.models_dir))
                size += d.download.size
    return steps, size


def tuning(setup: plan.Setup, engine: str) -> list[Step]:
    """One run of the tuner for each model that has tuning commands; its picks go into the config."""
    raw, steps = plan.load(setup.config), []
    for key in setup.models:
        m = MODELS[key]
        if not m.tunes:
            continue
        entry = plan.entry_of(raw, m)
        out = setup.config.with_name(f"{setup.config.stem}.tuned-{os.getpid()}-{len(steps)}.json")
        steps.append(Step(f"Tune {m.title}", [sys.executable, "-u", str(ROOT / "tools/tune.py"), "--config", str(setup.config),
                                             "--model", entry.get("alias", key), "--engine", engine, "--output", str(out)],
                          done=lambda out=out: out.replace(setup.config)))
    return steps


def end_tree(pid: int) -> None:
    """Ends a step's process and those it started, such as the tuner's engine."""
    try:
        top = psutil.Process(pid)
        tree = [*top.children(recursive=True), top]
    except psutil.NoSuchProcess:
        return
    for p in tree:
        try:
            p.kill()
        except psutil.NoSuchProcess:
            pass


class Job:
    """Steps running one after another on a thread, for the page to follow."""

    def __init__(self, steps: list[Callable[[], list[Step]]]):
        self.parts, self.steps, self.at = steps, [], 0
        self.lines: list[str] = []
        self.state, self.error = "running", ""
        self.proc = None
        self.started = time.time()
        self.lock = threading.Lock()
        threading.Thread(target=self._run, daemon=True).start()

    def _run(self) -> None:
        try:
            for part in self.parts:                 # a part's steps depend on what the last one did
                self.steps += part()
                while self.at < len(self.steps):
                    self._step(self.steps[self.at])
                    self.at += 1
            self.state = "done"
        except (OSError, ValueError, RuntimeError, KeyError) as e:
            if self.state != "stopped":
                self.state, self.error = "failed", str(e)

    def _step(self, step: Step) -> None:
        self.lines.append(f"== {step.title}")
        with self.lock:
            if self.state == "stopped":
                raise RuntimeError("stopped")
            self.proc = lifeline.popen(step.command, cwd=str(ROOT), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                                       encoding="utf-8", errors="replace", env={**os.environ, "PYTHONIOENCODING": "utf-8",
                                                                                "HF_HUB_DISABLE_PROGRESS_BARS": "1"})
        with self.proc.stdout as out:
            for line in out:
                self.lines.append(line.rstrip())
                del self.lines[:-LOG_LINES]
        if self.proc.wait() != 0:
            raise RuntimeError(f"{step.title}: " + next((x for x in reversed(self.lines) if x.strip()), "failed"))
        step.done()

    def stop(self) -> None:
        with self.lock:
            if self.state == "running":
                self.state = "stopped"
                if self.proc is not None:
                    end_tree(self.proc.pid)

    def status(self) -> dict:
        step = self.steps[self.at] if self.at < len(self.steps) else None
        return {"state": self.state, "error": self.error, "log": self.lines[-60:], "elapsed_s": round(time.time() - self.started),
                "steps": [{"title": s.title, "state": "done" if i < self.at else self.state if i == self.at else "waiting"}
                          for i, s in enumerate(self.steps)],
                "bytes": step.fetched() if step else 0, "size": step.size if step else 0}


def run_here(steps: list[Step]) -> None:
    """The steps in this terminal; RuntimeError when one fails."""
    for step in steps:
        print(f"\n== {step.title}", flush=True)
        if subprocess.run(step.command, cwd=str(ROOT)).returncode != 0:
            raise RuntimeError(f"{step.title} failed")
        step.done()
