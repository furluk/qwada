"""First-come order for the engine's control lines and the batch slots, with bounded overtaking."""
from __future__ import annotations

import itertools
from array import array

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


def common_start(a: array, b: array) -> int:
    """How many tokens `a` and `b` have in common from the start."""
    same, end = 0, min(len(a), len(b))
    while same < end:
        mid = (same + end + 1) // 2
        if a[same:mid] == b[same:mid]:
            same = mid
        else:
            end = mid - 1
    return same


class Turn:
    """A place in the queue. `plen`: the tokens its prompt still has to read. `prompt`: the token ids of a request that still needs a slot and may be read together with
    others; `slot` and `read` ((reused tokens, ms), or None) are set when that happened while it waited."""
    __slots__ = ("arrival", "plen", "gave_way", "room", "prompt", "wants_slot", "slot", "read")

    def __init__(self, arrival: int, plen: int, gave_way: bool, prompt: array | None = None, wants_slot: bool = False):
        self.arrival, self.plen, self.gave_way = arrival, plen, gave_way
        self.room = plen // 2       # the tokens it still lets others read first, once it gave way
        self.prompt, self.wants_slot, self.slot, self.read = prompt, wants_slot, None, None


JOINT_MIN = 65          # with fewer unread tokens the next prompt reads alone: together they would end no sooner
JOINT_SPREAD = 4        # a prompt joins others only up to this many times the shortest one's unread tokens


def joint_group(first: int, waiting: list[Turn], rows: int, place) -> list[Turn]:
    """The waiting requests to read together with one that has `first` unread tokens, at most `rows` tokens in all.
    `place(prompt)` takes a slot for a prompt and returns (slot, unread tokens, a call that gives it back), or None.
    None goes past an earlier one that does not fit, so the slots are taken in arrival order."""
    group: list[Turn] = []
    total = least = first
    if first < JOINT_MIN or first > rows:
        return group
    for t in waiting:
        if not t.wants_slot or t.slot is not None:
            continue
        got = place(t.prompt) if t.prompt is not None else None
        if got is None:
            break
        slot, unread, back = got
        if total + unread > rows or unread > JOINT_SPREAD * least:
            back()
            break
        total, least, t.slot = total + unread, min(least, max(unread, JOINT_MIN)), slot
        group.append(t)
    return group


class ControlQueue:
    """Requests waiting for the engine's control lines, in the order the requests arrived: one that waits again keeps
    its place. A prompt read that gave way lets the shorter ones that wait go first, up to half of what it has left to
    read. All calls but `arrive` are made under the caller's lock."""

    def __init__(self):
        self.turns: list[Turn] = []
        self._arrivals = itertools.count()

    def arrive(self) -> int:
        """A new request's place in the order, for every `join` it makes."""
        return next(self._arrivals)

    def join(self, arrival: int, plen: int, gave_way: bool = False, prompt: array | None = None,
             wants_slot: bool = False) -> Turn:
        t = Turn(arrival, plen, gave_way, prompt, wants_slot)
        self.turns.append(t)
        self.turns.sort(key=lambda w: w.arrival)
        return t

    def leave(self, t: Turn, took: bool = False) -> None:
        """`t` stops waiting; `took`: it has the control lines, which a read that gave way lent it."""
        if t in self.turns:
            self.turns.remove(t)
        if took:
            for w in self.turns:
                w.room -= t.plen

    def shorter(self, plen: int) -> Turn | None:
        """The first waiting prompt with at most half of `plen` to read."""
        return next((w for w in self.turns if w.plen * 2 <= plen), None)

    def next(self) -> Turn | None:
        head = self.turns[0] if self.turns else None
        return (self.shorter(2 * head.room) or head) if head is not None and head.gave_way else head

    def __len__(self) -> int:
        return len(self.turns)
