"""What a speed test runs: which settings of the config change for each number of requests, whether the RAM is enough, how long it takes."""
from __future__ import annotations

import copy
import math
import os
import re
import statistics
from dataclasses import asdict, dataclass, field
from pathlib import Path

from serve.config import PARALLEL_MAX, config_name
from serve.setup import plan as setup_plan
from serve.setup.catalog import GIB, MODELS, Model
from serve.speedtest import texts

LENGTHS = (1024, 4096, 16384, 65536, 262144, 1048576)
KEEP_FREE = 4.0                             # GiB of RAM left to the system, unless asked otherwise
TIGHT = 4.0                                 # GiB: with less to spare, another program can make it fail
MARGIN = 160                                # tokens: the messages around the text
EARLIER = 20                                # runs that tell how long things take
WARM_S, LOAD_S = 40, 60
# not for a test: chats kept on disk, sleep, and what the server block sets
DROPPED = ("conversation-cache-disk-mib", "conversation-cache-dir", "idle-sleep", "idle-unload")
PATHS = ("model", "tokenizer", "dflash2")
# tokens/s read and written, for a first guess of the time: one request, then several
RATES = {"qwen3.8-flash-next": ((4500, 145), (4500, 170)), "qwen4-35b-a3b": ((14000, 380), (13000, 700)), "mistral-5-nano": ((6000, 175), (5500, 280))}


def named(block: dict) -> dict:
    return {config_name(k): v for k, v in block.items()}


def alias_of(entry: dict) -> str:
    own = named(entry)
    return str(own.get("alias") or Path(str(own.get("model", ""))).name)


@dataclass
class Ask:
    """What was asked for."""
    models: dict[str, int]                  # alias -> its longest prompt in tokens
    slots: list[int]
    texts: list[str] = field(default_factory=lambda: ["prose"])
    shortest: int = LENGTHS[0]
    repeat: int | None = None               # None: three times, fewer for long prompts
    ram_gib: float | None = None            # the most the test may take; None: all but `keep_free_gib`
    keep_free_gib: float = KEEP_FREE
    own: str | None = None                  # the text file of "own"

    @classmethod
    def read(cls, data: dict, raw: dict) -> "Ask":
        """From a page or a saved run; ValueError for what cannot be run with the config `raw`."""
        def whole(v, low, high, what):
            if isinstance(v, bool) or not isinstance(v, int) or not low <= v <= high:
                raise ValueError(f"{what}: a whole number from {low:,} to {high:,}")
            return v

        def number(v, what):
            if isinstance(v, bool) or not isinstance(v, (int, float)) or not 0 <= v < 1e5:
                raise ValueError(f"{what}: a number of GiB")
            return float(v)
        have = {alias_of(e): e for e in raw["models"]}
        models, kinds, slots = data.get("models"), data.get("texts", ["prose"]), data.get("slots")
        if not isinstance(models, dict) or not models:
            raise ValueError("choose at least one model")
        if not isinstance(slots, list) or not slots:
            raise ValueError("choose at least one number of requests")
        if not isinstance(kinds, list) or not kinds or not all(isinstance(k, str) and k in texts.KINDS for k in kinds):
            raise ValueError(f"texts: one or more of {', '.join(texts.KINDS)}")
        for alias in models:
            if alias not in have:
                raise ValueError(f"{alias}: not a model of this config")
        shortest = whole(data.get("shortest", LENGTHS[0]), 256, 1 << 20, "the shortest prompt")
        out = cls({a: whole(n, shortest, longest(raw, have[a]), f"{a}, the longest prompt") for a, n in models.items()},
                  sorted({whole(s, 1, PARALLEL_MAX, "requests at once") for s in slots}), list(dict.fromkeys(kinds)), shortest)
        if data.get("repeat") is not None:
            out.repeat = whole(data["repeat"], 1, 20, "repetitions")
        if data.get("ram_gib") is not None:
            out.ram_gib = number(data["ram_gib"], "the RAM for the test")
        out.keep_free_gib = number(data.get("keep_free_gib", KEEP_FREE), "the RAM kept free")
        if "own" in kinds:
            if not isinstance(data.get("own"), str) or not texts.own_file(data["own"]).is_file():
                raise ValueError("choose the text file")
            out.own = data["own"]
        return out

    def lengths(self, alias: str) -> list[int]:
        """From the shortest to the longest prompt, four times as long each step."""
        top = self.models[alias]
        return sorted({n for n in LENGTHS if self.shortest <= n <= top} | {self.shortest, top})

    def repeats(self, n: int) -> int:
        return self.repeat or (3 if n <= 65536 else 2 if n <= 262144 else 1)

    def reply(self) -> int:
        return max(texts.KINDS[k].reply for k in self.texts)

    def limit(self, free: float) -> float:
        """GiB of RAM the test may take with `free` GiB there."""
        rest = max(free - self.keep_free_gib, 0)
        return rest if self.ram_gib is None else min(self.ram_gib, rest)


@dataclass
class Load:
    """One start of a model: the prompts it is measured with and the settings that differ from the config's."""
    alias: str
    slots: int
    lengths: list[int]
    context: int                            # tokens each request can have
    change: dict                            # None: left out
    need: float | None                      # GiB of RAM; None: not known for this model
    status: str                             # "ok", "tight", "unknown"
    notes: list[str]


@dataclass
class Combo:
    """One model with one number of requests at once."""
    alias: str
    slots: int
    loads: list[Load]
    left_out: list[dict]                    # {"n": prompt length, "need": GiB}


def entry_of(raw: dict, alias: str) -> dict:
    return next(e for e in raw["models"] if alias_of(e) == alias)


def known(raw: dict, entry: dict) -> Model | None:
    """The model as setup knows it."""
    return next((m for m in MODELS.values() if setup_plan.entry_of(raw, m) is entry), None)


def longest(raw: dict, entry: dict) -> int:
    """The longest prompt the model can be tested with."""
    m = known(raw, entry)
    return m.max_context if m else int({**named(raw.get("engine", {})), **named(entry)}.get("max-context", 8192))


def fitted(v: dict, m: Model | None, slots: int, n: int, reply: int):
    """The ways to run prompts of `n` tokens, the config's own settings first: (context, changes, GiB of RAM). `v` holds the
    model's settings."""
    hold = 2 * reply + MARGIN
    whole = int(v.get("max-context", 8192))
    context = whole if slots == 1 or v.get("slot-full-context") else whole // slots
    change: dict = {"parallel": slots}
    if m is not None and n + hold > context and (n > context or context - hold < .95 * n):
        context = min(m.max_context, math.ceil((n + hold) / 1024) * 1024)
        change.update({"max-context": context, "slot-full-context": True if slots > 1 else None})
    if m is None:
        yield context, change, None
        return
    kv = v.get("kv") if v.get("kv") in m.cell else m.kv
    cell = m.cell[kv] / GIB
    table = m.table > 0 and v.get("ple-io") == "ram"
    fixed = m.experts + m.buffers + slots * m.slot + (m.image_ram if v.get("vision", "off") != "off" else 0)
    streams = context > setup_plan.ELASTIC_CONTEXT and kv in setup_plan.STREAMED_KV and v.get("kv-resident")
    full = slots * context * cell if streams else 0
    # what the chats of this test hold, with room for whole blocks
    held = min(full, slots * (math.ceil((n + hold) * 1.05 / 4096) + 1) * 4096 * cell)
    given = min(full, int(v["kv-ram-mib"]) / 1024) if v.get("kv-ram-mib") else full
    pools = [max(given, held), held] if streams else [0]
    for in_ram in ([True, False] if table else [False]):
        for pool in dict.fromkeys(pools):
            out = dict(change)
            if streams:
                out["kv-ram-mib"] = v.get("kv-ram-mib") if pool == given else math.ceil(pool * 1024)
            if table and not in_ram:
                out["ple-io"] = "direct"
            yield context, out, fixed + pool + (m.table if in_ram else 0)


def combo(raw: dict, alias: str, slots: int, ask: Ask, free: float) -> Combo:
    entry = entry_of(raw, alias)
    m, v, limit = known(raw, entry), {**named(raw.get("engine", {})), **named(entry)}, ask.limit(free)
    out, groups = Combo(alias, slots, [], []), {}
    for n in ask.lengths(alias):
        ways = list(fitted(v, m, slots, n, ask.reply()))
        best = next((w for w in ways if w[2] is None or w[2] <= limit), None)
        if best is None:
            out.left_out.append({"n": n, "need": min(w[2] for w in ways)})
        else:                                           # one start for all with the n-gram table and the experts in the same places
            copied = bool(m and m.cpu_copy and limit - best[2] >= m.cpu_copy)
            groups.setdefault((best[1].get("ple-io"), copied), []).append((n, best))
    for found in groups.values():
        context, change, need = found[-1][1]            # the longest prompt's settings serve the others too
        notes = []
        if change.get("ple-io"):
            notes.append("The n-gram table is read from the SSD, as the RAM is too small for it.")
        spare = None if need is None else limit - need
        cache = int(v.get("conversation-cache-mib", 0))
        if spare is not None and cache > spare * 1024:  # it only holds chats that are not used any more
            cache = int(spare) * 1024
            change["conversation-cache-mib"] = cache
            if not cache:
                change["conversation-cache-dynamic"] = None
        reserve = v.get("ram-reserve-mib", setup_plan.RESERVE * 1024)
        if reserve > ask.keep_free_gib * 1024:
            change["ram-reserve-mib"] = int(ask.keep_free_gib * 1024)
        if m is not None and m.cpu_copy and spare < m.cpu_copy:
            notes.append(f"{m.cpu_copy - spare:.0f} GiB short of a second copy of the experts, with which replies are faster.")
        change = {k: x for k, x in change.items() if x != v.get(k)}
        out.loads.append(Load(alias, slots, [n for n, _ in found], context, change, need,
                              "unknown" if spare is None else "ok" if spare >= TIGHT else "tight", notes))
    return out


def combos(raw: dict, ask: Ask, free: float) -> list[Combo]:
    return [combo(raw, alias, slots, ask, free) for alias in ask.models for slots in ask.slots]


def config_for(raw: dict, base: Path, load: Load) -> dict:
    """The config of one start: this model alone, with paths that hold anywhere."""
    engine, entry = copy.deepcopy(raw.get("engine", {})), copy.deepcopy(entry_of(raw, load.alias))
    gone = {**dict.fromkeys(DROPPED), **{k: None for k, v in load.change.items() if v is None}}
    for block in (engine, entry):
        setup_plan.put(block, gone)
    own = named(entry)
    setup_plan.put(entry, {k: os.path.abspath(base / os.path.expanduser(own[k])) for k in PATHS if own.get(k)})
    setup_plan.put(entry, {k: v for k, v in load.change.items() if v is not None})
    return {"version": raw.get("version", setup_plan.CONFIG_VERSION), "models": [entry], "engine": engine}


def card_of(raw: dict, alias: str) -> str:
    """The first card the model runs on, as nvidia-smi numbers it."""
    first = re.match(r"\d+", str({**named(raw.get("engine", {})), **named(entry_of(raw, alias))}.get("gpu", "0")))
    return first.group() if first else "0"


# ---- how long

def load_seconds(m: Model | None, before: dict) -> float:
    return before.get(m.key if m else None, LOAD_S)


def seconds(m: Model | None, slots: int, n: int, reply: int, before: dict) -> float:
    """One measurement; `before`: those of earlier tests, as earlier() finds them."""
    if m is not None and (took := before.get((m.key, slots, n))):
        return took
    read, write = RATES.get(m.key if m else "", ((3000, 100), (3000, 150)))[slots > 1]
    return n * slots / read + 2 * reply * slots / write + 3


def earlier(runs: list[dict]) -> dict:
    """The median seconds in earlier tests on this PC: of a measurement by (model as setup knows it, requests, tokens), of a
    load by the model."""
    found: dict = {}
    for run in runs:
        raw = run["config"]["raw"]
        models = {alias: known(raw, entry_of(raw, alias)) for alias in run["ask"]["models"]}
        for r in run["results"]:
            if m := models[r["alias"]]:
                found.setdefault((m.key, r["slots"], r["n"]), []).append(r["took"])
        for load in run["loads"]:
            if load.get("load_s") and (m := models[load["alias"]]):
                found.setdefault(m.key, []).append(load["load_s"])
    return {k: statistics.median(v) for k, v in found.items()}


def missing(ask: Ask, all_combos: list[Combo], done=frozenset()) -> list[tuple[Combo, list]]:
    """What each start has to measure, (tokens, text) each time, without what is in `done`: (alias, slots, text, n, repetition)."""
    found = [(c, [(n, k) for n in load.lengths for k in ask.texts for i in range(ask.repeats(n)) if (c.alias, c.slots, k, n, i) not in done])
             for c in all_combos for load in c.loads]
    return [(c, left) for c, left in found if left]


def duration(raw: dict, all_missing: list[tuple[Combo, list]], before: dict) -> float:
    """Seconds for all of it."""
    total = 0.0
    for c, left in all_missing:
        m = known(raw, entry_of(raw, c.alias))
        total += load_seconds(m, before) + WARM_S + sum(seconds(m, c.slots, n, texts.KINDS[k].reply, before) for n, k in left)
    return total


def view(raw: dict, ask: Ask, free: float, before: dict) -> dict:
    """The plan for the page and the terminal."""
    found = combos(raw, ask, free)
    return {"combos": [asdict(c) for c in found], "limit": ask.limit(free), "free": free, "seconds": duration(raw, missing(ask, found), before),
            "wiki": "prose" in ask.texts and not texts.wiki_file().is_file()}
