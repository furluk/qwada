"""The engine's log on disk: a full one is set aside under its date, and old ones are deleted (--log-keep-months)."""
from __future__ import annotations

import os
import re
import time
from pathlib import Path

from serve.engine import modelfile

FULL = 16 << 20
MONTH = 365.25 / 12 * 86400
KEEP_MONTHS = 6                         # --log-keep-months: how long the logs set aside stay, 0: for good
ASIDE = re.compile(r"-\d{8}-\d{6}\.log$")


def set_aside(log: str) -> None:
    """Before a start: a full log becomes NAME-DATE-TIME.log. Then the logs set aside too long ago go, those of all
    models' folders. The log in use has no date in its name, so it always stays."""
    path = Path(log)
    try:
        if path.stat().st_size > FULL:
            path.rename(path.with_name(f"{path.stem}-{time.strftime('%Y%m%d-%H%M%S')}.log"))
    except OSError:                     # none yet, or another program has it open
        pass
    if not KEEP_MONTHS:
        return
    for file in {*path.parent.glob(f"{path.stem}-*.log"), *modelfile.cache_root().glob("*/engine-*.log")}:
        try:
            if ASIDE.search(file.name) and time.time() - file.stat().st_mtime > KEEP_MONTHS * MONTH:
                os.unlink(file)
        except OSError:
            pass
