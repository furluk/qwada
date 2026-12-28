"""A temporary folder that does not outlive its server for long, however the server ends.

A server that is killed leaves its folder behind. Beside each folder therefore lies a lock file that its server keeps open,
and the next server deletes the folders whose lock nobody holds.
"""
from __future__ import annotations

import contextlib
import shutil
import tempfile
from pathlib import Path

try:
    import fcntl
except ImportError:
    fcntl = None                                # Windows: an open file cannot be deleted, which is the lock


class WorkDir:
    def __init__(self, prefix: str):
        sweep(prefix)
        self.path = Path(tempfile.mkdtemp(prefix=prefix))
        self.lock = Path(f"{self.path}.lock")
        self._held = open(self.lock, "w")
        if fcntl is not None:
            fcntl.flock(self._held, fcntl.LOCK_EX)

    def close(self) -> None:
        shutil.rmtree(self.path, ignore_errors=True)
        self._held.close()
        with contextlib.suppress(OSError):
            self.lock.unlink()


def _abandoned(lock: Path) -> bool:
    try:
        if fcntl is None:
            lock.unlink()
            return True
        with open(lock) as f:
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
            lock.unlink()
            return True
    except OSError:                             # held, or another user's
        return False


def sweep(prefix: str) -> None:
    """Deletes the folders of servers that are gone. A folder without a lock file is not known to be one's: it stays."""
    for lock in Path(tempfile.gettempdir()).glob(f"{prefix}*.lock"):
        if _abandoned(lock):
            shutil.rmtree(lock.with_suffix(""), ignore_errors=True)
