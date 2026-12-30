"""The RAM's kind and speed, from made-up SMBIOS tables."""
from __future__ import annotations

import struct
import unittest

from serve.util import dram


def structure(kind: int, body: bytes, *strings: bytes) -> bytes:
    return bytes([kind, len(body) + 4]) + b"\1\0" + body + (b"".join(s + b"\0" for s in strings) or b"\0") + b"\0"


def module(size: int, kind: int, made_for: int, runs_at: int | None = None, extended: int = 0) -> bytes:
    body = bytearray(0x5C - 4 if extended else 0x22 - 4 if runs_at is not None else 0x17 - 4)
    struct.pack_into("<H", body, 0x0C - 4, size)
    body[0x12 - 4] = kind
    struct.pack_into("<H", body, 0x15 - 4, made_for)
    if runs_at is not None:
        struct.pack_into("<H", body, 0x20 - 4, runs_at)
    if extended:
        struct.pack_into("<I", body, 0x58 - 4, extended)
    return structure(17, bytes(body), b"DIMM 0", b"Maker")


class Dram(unittest.TestCase):
    def test_the_speed_it_runs_at(self):
        raw = structure(0, b"\0" * 20, b"BIOS") + module(32768, 0x22, 6000, 4800) + module(0, 2, 0, 0) + module(32768, 0x22, 6000, 5200)
        self.assertEqual(dram.modules(raw), [("DDR5", 4800), ("DDR5", 5200)])
        self.assertEqual(dram.describe(raw), {"name": "DDR5-4800", "modules": 2})

    def test_older_and_newer_tables(self):
        self.assertEqual(dram.describe(module(8192, 0x18, 1600)), {"name": "DDR3-1600", "modules": 1})
        self.assertEqual(dram.describe(module(8192, 0x22, 0xFFFF, 0xFFFF, extended=70000)), {"name": "DDR5-70000", "modules": 1})
        self.assertEqual(dram.describe(module(8192, 0x7F, 9000, 9000)), {"name": "at 9000 MT/s", "modules": 1})

    def test_what_is_not_known(self):
        for raw in (b"", b"\x11", module(8192, 0x1A, 0, 0), module(8192, 0x1A, 3200, 3200)[:20], structure(1, b"\0" * 4)):
            with self.subTest(raw):
                self.assertIsNone(dram.describe(raw))
        self.assertIn(type(dram.describe()), (dict, type(None)))


if __name__ == "__main__":
    unittest.main()
