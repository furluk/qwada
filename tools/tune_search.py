"""Candidate selection for QwAda's local tuner. All timings are milliseconds."""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Decode:
    mode: str
    every: int
    swaps: int
    decay: float
    scale: float
    prob: float
    workers: int = 0

    @classmethod
    def from_probe(cls, state):
        """What the engine names of these; one without an entry has no such setting."""
        return cls(state["mode"], int(state.get("every", 0)), int(state.get("swaps", 0)), float(state.get("decay", 0)),
                   float(state["scale"]), float(state.get("prob", 0)), int(state.get("workers", 0)))

    def changes(self, old):
        names = {"every": "adapt-every", "swaps": "adapt-swaps", "decay": "adapt-decay",
                 "scale": "draft-threshold-scale", "prob": "exp.dmtp_min_prob", "workers": "pool-workers"}
        return {key: getattr(self, attr) for attr, key in names.items()
                if getattr(self, attr) != getattr(old, attr)}


def reserve_trial(reserve, free, explicit=None):
    """Respect a configured negative reserve as the tightest permitted budget."""
    if explicit is not None:
        if explicit < min(0, reserve) or 0 < explicit < 256:
            raise ValueError("trial reserve outside the allowed range")
        return explicit if explicit != reserve else None
    if free is None:
        return None
    if free < 256:
        # Leave more space for the driver. A positive reserve below the
        # platform floor is invalid, so stop at zero when crossing it.
        if reserve < 0:
            return min(0, reserve + 128)
        return max(256, reserve + 256)
    if reserve > 256 and free >= 448:
        return max(256, reserve - min(256, free - 320))
    return None


@dataclass
class Result:
    samples: list
    slots: int
    free: int | None

    @property
    def prefill(self):
        return sum(s.prefill for s in self.samples)

    @property
    def decode(self):
        return sum(s.decode for s in self.samples)

    @property
    def total(self):
        return self.prefill + self.decode

    def summary(self):
        count = sum(len(s.ids) for s in self.samples)
        windows = sum(s.windows for s in self.samples)
        text = f"{self.prefill:.1f} ms prefill, {1000 * count / self.decode:.1f} decode tok/s"
        if windows:
            text += f", {self.decode / windows:.2f} ms/window, {1000 * windows / self.decode:.1f} passes/s"
        return text


def pressure(old, new):
    """Low headroom or repeated stalls are warning signs, not a page-fault counter."""
    if new.free is not None and new.free < 64 and (old.free is None or new.free < old.free - 32):
        return "less than 64 MiB free"
    slow = sum(b.decode > 1.35 * a.decode and b.prefill > 1.20 * a.prefill
               for a, b in zip(old.samples, new.samples))
    if slow >= 2 or new.total > 1.5 * old.total:
        return "sustained slowdown, possible paging" if new.free is None or new.free < 256 else "sustained slowdown"
    return ""


def accepts(old, new, *, decode=False, exact=False):
    if not old.samples or len(old.samples) != len(new.samples):
        raise ValueError("incomplete comparison")
    pairs = list(zip(old.samples, new.samples))
    if any(len(a.ids) != len(b.ids) for a, b in pairs):
        raise ValueError("unequal output lengths")
    reason = pressure(old, new)
    if reason:
        print("    rejected:", reason)
        return False
    changed = sum(a.ids != b.ids for a, b in pairs)
    p = old.prefill / new.prefill - 1
    d = old.decode / new.decode - 1
    total = old.total / new.total - 1
    print(f"    prefill {p:+.2%}, decode {d:+.2%}, combined {total:+.2%}, "
          f"{changed}/{len(pairs)} changed continuations", flush=True)
    if exact and changed:
        return False
    if decode:
        wins = sum(a.decode > b.decode for a, b in pairs)
        return d >= .03 and total > 0 and wins * 3 >= len(pairs) * 2
    wins = sum(a.decode + a.prefill > b.decode + b.prefill for a, b in pairs)
    return d >= -.01 and total >= .03 and wins * 3 >= len(pairs) * 2


def keeps(old, new):
    """Whether settings picked for one request cost nothing with several: within the noise between two engine loads."""
    reason = pressure(old, new)
    if reason:
        print("    rejected:", reason)
        return False
    d, total = old.decode / new.decode - 1, old.total / new.total - 1
    print(f"    decode {d:+.2%}, combined {total:+.2%}", flush=True)
    return d >= -.03 and total >= -.03
