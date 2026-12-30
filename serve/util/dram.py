"""The kind and speed of the RAM, from the firmware's SMBIOS table."""
from __future__ import annotations

import struct
import sys

KINDS = {0x18: "DDR3", 0x1A: "DDR4", 0x1D: "LPDDR3", 0x1E: "LPDDR4", 0x22: "DDR5", 0x23: "LPDDR5"}
MODULE = 17                                             # the type of the structures that describe the modules


def table() -> bytes:
    """The structures; empty where they cannot be read, as on Linux without root."""
    if sys.platform != "win32":
        try:
            with open("/sys/firmware/dmi/tables/DMI", "rb") as f:
                return f.read()
        except OSError:
            return b""
    import ctypes
    read = ctypes.windll.kernel32.GetSystemFirmwareTable
    provider = int.from_bytes(b"RSMB", "big")
    size = read(provider, 0, None, 0)
    out = ctypes.create_string_buffer(size)
    return out.raw[8:] if size and read(provider, 0, out, size) == size else b""    # after a header of the system's


def modules(raw: bytes) -> list[tuple[str | None, int]]:
    """(kind, million transfers a second) of each module; 0 for a speed the firmware does not know."""
    found, at = [], 0
    while at + 4 <= len(raw):
        kind, length = raw[at], raw[at + 1]
        end = raw.find(b"\0\0", at + length)             # the structure's strings end with an empty one
        if length < 4 or end < 0:
            break
        one = raw[at:at + length]
        if kind == MODULE and length >= 0x17 and struct.unpack_from("<H", one, 0x0C)[0]:    # an empty socket has size 0
            speed = struct.unpack_from("<H", one, 0x15)[0]
            if length >= 0x22:                          # the speed it runs at, not the one it is made for
                speed = struct.unpack_from("<H", one, 0x20)[0] or speed
            if speed == 0xFFFF:
                speed = struct.unpack_from("<I", one, 0x58)[0] if length >= 0x5C else 0
            found.append((KINDS.get(one[0x12]), speed))
        at = end + 2
    return found


def describe(raw: bytes | None = None) -> dict | None:
    """{"name": "DDR5-6000", "modules": 2}, with the slowest module's speed; None when it is not known."""
    found = modules(table() if raw is None else raw)
    speeds = [speed for _, speed in found if speed]
    if not speeds:
        return None
    kind = found[0][0]
    return {"name": f"{kind}-{min(speeds)}" if kind else f"at {min(speeds)} MT/s", "modules": len(found)}
