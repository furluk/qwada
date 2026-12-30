"""The speed tests kept on this PC: a folder each, with everything about it in run.json."""
from __future__ import annotations

import json
import os
import re
import shutil
import time
from pathlib import Path

import psutil

from serve.engine import modelfile

NAME = re.compile(r"\d{8}-\d{6}(-\d+)?")
ACTIVE = ("waiting", "running")                         # before that: requests of the server that runs it end first


def root() -> Path:
    return modelfile.cache_root() / "speedtests"


def folder(run_id: str) -> Path:
    if not isinstance(run_id, str) or not NAME.fullmatch(run_id):
        raise ValueError(f"{run_id!r}: no such speed test")
    return root() / run_id


def create(run: dict) -> str:
    """Keeps a new run; its id."""
    base = time.strftime("%Y%m%d-%H%M%S")
    for n in range(100):
        run_id = f"{base}-{n}" if n else base
        try:
            folder(run_id).mkdir(parents=True)
        except FileExistsError:
            continue
        run["id"] = run_id
        save(run)
        return run_id
    raise OSError("no free name for the speed test")


def save(run: dict) -> None:
    path = folder(run["id"]) / "run.json"
    new = path.with_suffix(".new")
    new.write_text(json.dumps(run, ensure_ascii=False), encoding="utf-8")
    for left in range(20, -1, -1):
        try:
            os.replace(new, path)
            return
        except PermissionError:                         # Windows: the page reads it at this moment
            if not left:
                raise
            time.sleep(.05)


def _alive(run: dict) -> bool:
    try:
        return run.get("pid") is not None and abs(psutil.Process(run["pid"]).create_time() - run["pid_time"]) < 1
    except (psutil.Error, KeyError):
        return False


def load(run_id: str) -> dict:
    path = folder(run_id) / "run.json"
    for left in range(20, -1, -1):
        try:
            run = json.loads(path.read_text(encoding="utf-8"))
            break
        except FileNotFoundError:
            raise ValueError(f"{run_id}: no such speed test") from None
        except PermissionError:                         # Windows: it is replaced at this moment
            if not left:
                raise
            time.sleep(.05)
    if run["state"] in ACTIVE and not _alive(run):      # its process ended without a word
        run.update(state="stopped", now=None)
    return run


def ids() -> list[str]:
    """The newest first."""
    return sorted((path.parent.name for path in root().glob("*/run.json")), reverse=True)


def changed(run_id: str) -> int:
    """A mark that differs once the run is written again."""
    return (folder(run_id) / "run.json").stat().st_mtime_ns


def runs(newest: int | None = None) -> list[dict]:
    """The newest runs, or all; a folder that cannot be read is left out."""
    out = []
    for run_id in ids()[:newest]:
        try:
            out.append(load(run_id))
        except (ValueError, OSError, KeyError):
            pass
    return out


def delete(run_id: str) -> None:
    if load(run_id)["state"] in ACTIVE:
        raise ValueError("this speed test is running")
    shutil.rmtree(folder(run_id))
