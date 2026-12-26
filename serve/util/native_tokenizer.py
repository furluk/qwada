"""The engine's tokenizer in this process: the shared library that is built next to the engine.

It gives the same ids as tools/tokenizer.py, faster, and releases the interpreter lock while it works, so replies that
are being streamed go on beside a long prompt.
"""
from __future__ import annotations

import ctypes
import sys
from array import array
from pathlib import Path

NAME = "qwada-tokenizer" + (".dll" if sys.platform == "win32" else ".so")
_ERR = 512


class NativeTokenizer:
    """Calling it with a text gives the ids of the text as ordinary text, special-token literals included."""

    def __init__(self, path: Path, vocab: bytes, merges: bytes, types: bytes, pre: str):
        lib = ctypes.CDLL(str(path))
        text = (ctypes.c_char_p, ctypes.c_size_t)
        lib.qwada_tokenizer_open.restype = ctypes.c_void_p
        lib.qwada_tokenizer_open.argtypes = (*text, *text, *text, ctypes.c_char_p, *text)
        lib.qwada_tokenizer_encode.restype = ctypes.c_int64
        lib.qwada_tokenizer_encode.argtypes = (ctypes.c_void_p, *text, ctypes.c_void_p, *text)
        lib.qwada_tokenizer_close.restype = None
        lib.qwada_tokenizer_close.argtypes = (ctypes.c_void_p,)
        self._lib = lib
        err = ctypes.create_string_buffer(_ERR)
        self._handle = lib.qwada_tokenizer_open(vocab, len(vocab), merges, len(merges), types, len(types),
                                                pre.encode("utf-8"), err, _ERR)
        if not self._handle:
            raise ValueError(err.value.decode("utf-8", errors="replace"))

    def __call__(self, text: str) -> array:
        raw = text.encode("utf-8")
        ids = array("i", bytes(4 * len(raw)))       # a token stands for at least one byte
        err = ctypes.create_string_buffer(_ERR)
        n = self._lib.qwada_tokenizer_encode(self._handle, raw, len(raw), ids.buffer_info()[0], err, _ERR)
        if n < 0:
            raise ValueError("tokenizer: " + err.value.decode("utf-8", errors="replace"))
        del ids[n:]
        return ids

    def __del__(self):
        handle, self._handle = getattr(self, "_handle", None), None
        if handle:
            self._lib.qwada_tokenizer_close(handle)


def beside_engine(engine_bin: str | None, files: dict[str, bytes], pre: str) -> tuple[NativeTokenizer | None, str]:
    """(the tokenizer of the library next to `engine_bin`, "") or (None, why there is none)."""
    path = Path(engine_bin or "").resolve().parent / NAME
    if not engine_bin or not path.is_file():
        return None, f"{path.name} not found"
    try:
        return NativeTokenizer(path, files["vocab.json"], files["merges.txt"], files["token_type.json"], pre), ""
    except (OSError, AttributeError, ValueError) as e:
        return None, f"{path.name}: {e}"
