"""The conversations the engines saved on disk (--conversation-cache-disk-mib): how much they take, and deleting them."""
from __future__ import annotations

from pathlib import Path

from serve.engine import modelfile
from serve.engine.flags import flag_value

GIB = 1 << 30
SUFFIXES = (".bcs", ".tmp")                             # an engine's own files: finished ones and writes cut short


def folders(services) -> list[Path]:
    """Every model's folder in the cache, also of model files that are gone, and those the config names."""
    found = set(modelfile.cache_root().glob("*/conversations"))
    for svc in services:
        where = flag_value(getattr(svc.engine, "spawn", (None, []))[1], "--conversation-cache-dir")
        if where:
            found.add(Path(where))
    return sorted(found)


def files(services) -> list[Path]:
    out = []
    for folder in folders(services):
        try:
            out += [p for p in folder.iterdir() if p.suffix in SUFFIXES and p.is_file()]
        except OSError:
            pass
    return out


def view(services) -> dict:
    """GET /v1/saved-chats."""
    size = 0
    for p in files(services):
        try:
            size += p.stat().st_size
        except OSError:                                 # an engine has just dropped it
            pass
    return {"gib": size / GIB}


def clear(services) -> dict:
    """POST /v1/saved-chats/clear. An engine that misses a file reads that conversation's prompt again. One it writes at
    this moment may stay."""
    before = view(services)["gib"]
    for p in files(services):
        try:
            p.unlink()
        except OSError:
            pass
    left = view(services)["gib"]
    print(f"[server] saved chats deleted: {before - left:.1f} GiB", flush=True)
    return {"gib": left, "freed": before - left}
