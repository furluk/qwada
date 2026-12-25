"""First-come order for the engine's control lines and the batch slots, with bounded overtaking."""
from __future__ import annotations

import itertools

OVERTAKE_MAX = 4        # times a waiting request may be passed by later ones before it must go next


class Waiter:
    __slots__ = ("ticket", "skipped")

    def __init__(self, ticket: int):
        self.ticket, self.skipped = ticket, 0


class AdmissionQueue:
    """Requests waiting for a free slot, oldest first. The oldest takes the next free slot; a later one may go
    first only when `hit` says its prompt resumes a slot's held prefix, and not past the oldest's overtake budget.
    All calls are made under the caller's lock."""

    def __init__(self, overtake_max: int = OVERTAKE_MAX):
        self.overtake_max, self.waiters, self._tickets = overtake_max, [], itertools.count()

    def join(self) -> Waiter:
        w = Waiter(next(self._tickets))
        self.waiters.append(w)
        return w

    def leave(self, w: Waiter) -> None:
        if w in self.waiters:
            self.waiters.remove(w)

    def may_go(self, w: Waiter, hit: bool = False) -> bool:
        """Whether `w` may take a free slot now; a granted overtake is charged to the oldest waiter."""
        head = self.waiters[0] if self.waiters else w
        if w is head:
            return True
        if hit and head.skipped < self.overtake_max:
            head.skipped += 1
            return True
        return False

    def __len__(self) -> int:
        return len(self.waiters)


class Turn:
    __slots__ = ("arrival", "plen", "gave_way")

    def __init__(self, arrival: int, plen: int, gave_way: bool):
        self.arrival, self.plen, self.gave_way = arrival, plen, gave_way


class ControlQueue:
    """Requests waiting for the engine's control lines, in the order the requests arrived: one that waits again keeps
    its place. A prompt read that gave way lets one waiting prompt under half its length go first. All calls but
    `arrive` are made under the caller's lock."""

    def __init__(self):
        self.turns: list[Turn] = []
        self._arrivals = itertools.count()

    def arrive(self) -> int:
        """A new request's place in the order, for every `join` it makes."""
        return next(self._arrivals)

    def join(self, arrival: int, plen: int, gave_way: bool = False) -> Turn:
        t = Turn(arrival, plen, gave_way)
        self.turns.append(t)
        self.turns.sort(key=lambda w: w.arrival)
        return t

    def leave(self, t: Turn, took: bool = False) -> None:
        """`t` stops waiting; `took`: it has the control lines, so a read that gave way has done so."""
        if t in self.turns:
            self.turns.remove(t)
        if took:
            for w in self.turns:
                w.gave_way = False

    def shorter(self, plen: int) -> Turn | None:
        """The first waiting prompt under half of `plen`."""
        return next((w for w in self.turns if w.plen * 2 <= plen), None)

    def next(self) -> Turn | None:
        head = self.turns[0] if self.turns else None
        return (self.shorter(head.plen) or head) if head is not None and head.gave_way else head

    def __len__(self) -> int:
        return len(self.turns)
