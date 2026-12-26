"""What a request line need not repeat: the engine keeps the token lists it was sent last (INFO id_pages=N)."""
from __future__ import annotations

from array import array


def token_ids(ids) -> array:
    """`ids` as the server keeps token lists: an array('i'), whose slices copy and compare at memory speed. An array
    never equals a list, so ids from outside are converted where they enter."""
    return ids if isinstance(ids, array) else array("i", ids)


def plain_ids(ids) -> str:
    return ",".join(map(str, ids))


def shared_start(a: array, b: array, step: int = 4096) -> int:
    """How many tokens two arrays have in common from their start."""
    n, i = min(len(a), len(b)), 0
    while i < n and a[i:min(i + step, n)] == b[i:min(i + step, n)]:
        i += step
    while i < n and a[i] == b[i]:
        i += 1
    return min(i, n)


class TokenPages:
    """The engine's pages, followed on this side. `encode` gives a list's text and must be called in the order the
    lines are written; a new engine process starts with new pages."""

    PAGED_MIN = 1024     # a shorter list goes as it is
    LOST_MAX = 1024      # a page whose end is dropped keeps its place up to this many tokens; else the list gets its own

    def __init__(self, count: int):
        self.pages = [array("i") for _ in range(count)]
        self.order = list(range(count))     # least recently used first

    def encode(self, ids) -> str:
        ids = token_ids(ids)
        if len(ids) < self.PAGED_MIN or not self.pages:
            return plain_ids(ids)
        keep, page = max((shared_start(p, ids), -b) for b, p in enumerate(self.pages))
        page = -page
        to = page if keep and len(self.pages[page]) - keep <= self.LOST_MAX else self.order[0]
        self.pages[to] = ids[:]
        self.order.remove(to)
        self.order.append(to)
        return f"^{to}:{page}:{keep}:{plain_ids(ids[keep:])}"
