"""Start the server again in the same terminal, once it has ended its engine and closed its port.

Linux replaces the process. Windows cannot: there the first server process stays behind to wait, as the one its terminal
knows. Each server after it hands its next command line over in a file and ends.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

from serve.engine.lifeline import WINDOWS

HANDOFF = "QWADA_RESTARTED"                             # what a restarted server has in its environment: that file
AGAIN = 75                                              # the exit code of a server that left a command line there


def restarted() -> bool:
    return HANDOFF in os.environ


def command(options: dict[str, str | None]) -> list[str]:
    """This server's command line with `options` ({name: value, none: without it}) in place of its own."""
    words, skip = [sys.executable], False
    for word in sys.orig_argv[1:]:
        name, eq, _ = word.partition("=")
        if skip:
            skip = False
        elif name.startswith("--") and name[2:] in options:
            skip = not eq
        else:
            words.append(word)
    return words + [w for name, value in options.items() if value is not None for w in (f"--{name}", value)]


def _trim() -> None:
    """The waiting process needs next to no RAM."""
    import ctypes
    from ctypes import wintypes
    k32 = ctypes.WinDLL("kernel32")
    k32.GetCurrentProcess.restype = wintypes.HANDLE
    k32.K32EmptyWorkingSet.argtypes = (wintypes.HANDLE,)
    k32.K32EmptyWorkingSet(k32.GetCurrentProcess())


def run(words: list[str]) -> int:
    """Run `words` in this server's place; the exit code for this process, where it has one left to give."""
    if not WINDOWS:
        os.environ[HANDOFF] = "exec"
        os.execv(words[0], words)
    if restarted():
        Path(os.environ[HANDOFF]).write_text(json.dumps(words), encoding="utf-8")
        return AGAIN
    with tempfile.TemporaryDirectory(prefix="qwada-restart-", ignore_cleanup_errors=True) as folder:
        file = Path(folder) / "next.json"
        while True:
            file.unlink(missing_ok=True)
            child = subprocess.Popen(words, env={**os.environ, HANDOFF: str(file)})
            _trim()
            code = child.wait()
            if code != AGAIN or not file.exists():
                return code
            words = json.loads(file.read_text(encoding="utf-8"))
