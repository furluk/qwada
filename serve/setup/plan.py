"""The settings setup asks for, the memory they take and the config file they make."""
from __future__ import annotations

import json
import math
import os
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path

from serve.config import CONFIG_VERSION, PARALLEL_MAX, config_name, read_config
from serve.setup.catalog import GIB, MODELS, Model, find_drafter, find_pack
from serve.setup.machine import Card, Machine

RESERVE = 2.0                       # GiB of RAM the engine leaves free (its --ram-reserve-mib)
SYSTEM = 4.0                        # GiB of the installed RAM that the system itself keeps
CONFIG_MAX = 1 << 20                # bytes
SPARE = 4.0                         # GiB of free RAM that automatic choices leave alone
ELASTIC_CONTEXT = 32768             # K/V moves between VRAM and RAM in contexts above this
STREAMED_KV = ("fp16", "int8", "fp8")
LOOPBACK = ("127.0.0.1", "localhost", "::1")
MIN_CONTEXT = 4096
PAGING = ("When another program allocates on a full card, Windows moves some of the engine's memory from the card to system "
          "RAM. It stays there, and replies are much slower until the engine restarts.")


@dataclass
class ModelSettings:
    """What one model is served with; None: chosen from the machine's memory."""
    slots: int = 4
    context: int = 131072           # tokens each slot can hold
    image_tokens: int = 4096        # most of one image, 0: no images
    video_tokens: int = 64000
    kv: str | None = None
    table_in_ram: bool | None = None
    drafter: str | None = None      # "pack" or one of the model's drafters
    kv_ram_mib: int | None = None   # RAM all slots share for K/V that leaves the card


def model_defaults(m: Model) -> ModelSettings:
    s = ModelSettings()
    return replace(s, context=min(s.context, m.max_context), image_tokens=min(s.image_tokens, m.image_tokens))


@dataclass
class SharedSettings:
    gpu: str = "0"
    vram_reserve_mib: int | None = None
    exclusive_cuda: bool = False
    cache_ram_mib: int | None = None
    cache_disk_mib: int = 24576
    cache_slots: int | None = None  # idle conversations kept in RAM; None: the engine's default, as for the two reserves
    ram_reserve_mib: int | None = None
    idle_sleep: int = 0
    idle_unload: int = 0
    host: str = "127.0.0.1"
    port: int = 8080
    allowed_hosts: list[str] = field(default_factory=list)


@dataclass
class Setup:
    config: Path
    models_dir: Path
    models: dict[str, ModelSettings]
    shared: SharedSettings = field(default_factory=SharedSettings)


@dataclass
class Memory:
    """One loaded model's RAM and VRAM by use, in GiB."""
    ram: list[tuple[str, float]]
    vram: list[tuple[str, float]]
    ram_total: float
    status: str                     # "ok", "close" (other programs hold what it needs) or "over"
    notes: list[str]


def facts(m: Model) -> dict:
    """What a page needs to offer the model's settings."""
    return {"key": m.key, "title": m.title, "size": m.size, "download": m.download.size + m.build_size, "builds": bool(m.build),
            "max_context": m.max_context, "image_tokens": m.image_tokens, "video": m.video, "table": m.table, "kv": list(m.cell),
            "tunes": m.tunes, "drafters": [{"key": d.key, "title": d.title} for d in m.drafters],
            "defaults": asdict(model_defaults(m))}


# ---- checks

def check(setup: Setup) -> list[str]:
    """What is wrong with the settings, one line each."""
    out = [] if setup.models else ["Choose at least one model."]
    for key, s in setup.models.items():
        m = MODELS[key]
        if not 1 <= s.slots <= PARALLEL_MAX:
            out.append(f"{m.title}: 1 to {PARALLEL_MAX} slots.")
        if not MIN_CONTEXT <= s.context <= m.max_context:
            out.append(f"{m.title}: {MIN_CONTEXT:,} to {m.max_context:,} tokens per slot.")
        if s.image_tokens != 0 and not 64 <= s.image_tokens <= m.image_tokens:
            out.append(f"{m.title}: 64 to {m.image_tokens:,} image tokens, or 0 for no images.")
        if s.kv_ram_mib is not None and s.kv_ram_mib < 0:
            out.append(f"{m.title}: RAM for long conversations cannot be negative.")
        if m.video and s.video_tokens < 2048:
            out.append(f"{m.title}: at least 2,048 video tokens.")
        if s.kv is not None and s.kv not in m.cell:
            out.append(f"{m.title}: K/V format {', '.join(m.cell)}.")
        if s.drafter not in (None, "pack", *(d.key for d in m.drafters)):
            out.append(f"{m.title}: no drafter {s.drafter}.")
    sh = setup.shared
    if not 1 <= sh.port <= 65535:
        out.append("The port is a number from 1 to 65535.")
    if not sh.host.strip():
        out.append("Give an address to listen on.")
    if min(sh.ram_reserve_mib or 0, sh.cache_slots or 0) < 0:
        out.append("The RAM reserve and the number of idle conversations cannot be negative.")
    if min(sh.cache_ram_mib or 0, sh.cache_disk_mib, sh.idle_sleep, sh.idle_unload) < 0:
        out.append("Cache sizes and idle times cannot be negative.")
    return out


# ---- memory

def kv_bytes(m: Model, s: ModelSettings) -> int:
    """One slot's full K/V."""
    return s.context * m.cell[s.kv or m.kv]


def streams_kv(m: Model, s: ModelSettings) -> bool:
    return s.context > ELASTIC_CONTEXT and (s.kv or m.kv) in STREAMED_KV


def kv_pool_mib(m: Model, s: ModelSettings) -> int:
    """The RAM conversations share for K/V that leaves the card: as given, else room for two full slots."""
    if s.kv_ram_mib is not None and streams_kv(m, s):
        return s.kv_ram_mib
    return math.ceil(min(s.slots, 2) * kv_bytes(m, s) / (64 << 20)) * 64 if streams_kv(m, s) else 0


def ram_reserve(shared: SharedSettings) -> float:
    """GiB of RAM the engine leaves free."""
    return RESERVE if shared.ram_reserve_mib is None else shared.ram_reserve_mib / 1024


def ram_uses(m: Model, s: ModelSettings, cache_mib: int, table: bool, reserve: float) -> list[tuple[str, float]]:
    uses = [("Experts", m.experts), ("n-gram table", m.table if table else 0),
            ("Long conversations (K/V)", kv_pool_mib(m, s) / 1024), ("Conversation cache", cache_mib / 1024),
            ("Image encoder", m.image_ram if s.image_tokens else 0), ("Engine and server", m.buffers + s.slots * m.slot),
            ("Kept free", reserve)]
    return [(name, size) for name, size in uses if size > 0]


def total(uses: list[tuple[str, float]]) -> float:
    return sum(size for _, size in uses)


def cache_mib(setup: Setup, machine: Machine) -> int:
    """The conversation cache's RAM: as given, else up to 8 GiB of what every model leaves."""
    if setup.shared.cache_ram_mib is not None:
        return setup.shared.cache_ram_mib
    left = min((machine.free_ram - SPARE - total(ram_uses(MODELS[k], s, 0, bool(s.table_in_ram), ram_reserve(setup.shared)))
                for k, s in setup.models.items()), default=0)
    return next((gib * 1024 for gib in (8, 4, 2) if left >= gib), 0)


def decided(setup: Setup, machine: Machine) -> Setup:
    """`setup` with every open choice made for this machine."""
    models = {}
    for key, s in setup.models.items():
        m = MODELS[key]
        table = s.table_in_ram
        if table is None:
            table = m.table > 0 and total(ram_uses(m, s, 8192, True, ram_reserve(setup.shared))) <= machine.free_ram - SPARE
        drafter = s.drafter or (m.drafters[0].key if m.drafters and table else "pack")
        models[key] = replace(s, kv=s.kv or m.kv, table_in_ram=table and m.table > 0, drafter=drafter, kv_ram_mib=kv_pool_mib(m, s))
    out = replace(setup, models=models, shared=replace(setup.shared))
    out.shared.cache_ram_mib = cache_mib(out, machine)
    return out


def main_card(shared: SharedSettings, machine: Machine) -> Card | None:
    if shared.gpu == "auto":
        return machine.cards[0] if machine.cards else None
    first = shared.gpu.split(",")[0].strip()
    return next((c for c in machine.cards if str(c.index) == first), None)


def memory(key: str, setup: Setup, machine: Machine) -> Memory:
    """What the model takes once loaded, for settings that are decided()."""
    m, s = MODELS[key], setup.models[key]
    ram = ram_uses(m, s, setup.shared.cache_ram_mib or 0, bool(s.table_in_ram), ram_reserve(setup.shared))
    need, notes = total(ram), []
    short = need - machine.free_ram
    status = "ok" if short <= 0 else "close" if need <= machine.ram - SYSTEM else "over"
    if status == "close":
        notes.append(f"{short:.0f} GiB more RAM must be free when it loads. Close other programs, or lower the settings.")
    elif status == "over":
        beyond = need - (machine.ram - SYSTEM)
        notes.append(f"This does not fit in the RAM: {beyond:.0f} GiB too much. " +
                     ("Experts that do not fit are read from the SSD, which is much slower." if m.mirror else
                      "The engine will not start."))
    if m.cpu_copy and short + m.cpu_copy > 0:
        notes.append(f"With {m.cpu_copy:.0f} GiB more free RAM the engine keeps a second copy of the experts and replies faster.")
    if m.table and not s.table_in_ram:
        notes.append(f"The n-gram table ({m.table:.0f} GiB) is read from the SSD. In RAM, long prompts start sooner.")

    card, vram = main_card(setup.shared, machine), []
    one = kv_bytes(m, s) / GIB
    if card is not None and card.vram > 0:
        reserve = max(setup.shared.vram_reserve_mib if setup.shared.vram_reserve_mib is not None else 700, 0) / 1024
        fixed = 0 if s.context > ELASTIC_CONTEXT else one * s.slots
        experts = card.vram - m.vram - fixed - reserve
        vram = [(n, v) for n, v in (("Weights and buffers", m.vram), ("K/V", fixed), ("Experts", experts), ("Kept free", reserve)) if v > 0]
        if experts < 1:
            notes.append(f"The card's {card.vram:.0f} GiB of VRAM is too little for this model with these settings.")
        elif not fixed and one > 0.5:
            notes.append(f"A full conversation of {s.context:,} tokens can take up to {one:.1f} GiB of VRAM from the experts.")
    return Memory(ram, vram, need, status, notes)


def warnings(setup: Setup, machine: Machine, download: int, free: int) -> list[str]:
    """What the user should know about the settings as a whole; `download` and `free` are bytes of disk."""
    s, out = setup.shared, []
    if machine.problem:
        out.append(f"No usable GPU: {machine.problem}")
    elif main_card(s, machine) is None:
        out.append(f"GPU {s.gpu} is not one the engine can use.")
    if download > free:
        out.append(f"The downloads need {download / GIB:.0f} GiB of disk space, {free / GIB:.0f} GiB is free.")
    if machine.windows and not s.exclusive_cuda:
        out.append(PAGING + " Keep other GPU programs closed while it runs, or turn on exclusive CUDA against CUDA programs.")
    if not machine.windows and s.exclusive_cuda:
        out.append("Exclusive CUDA exists on Windows only. The engine will not start with it.")
    if s.host not in LOOPBACK:
        out.append("Other devices can reach the server at this address. Set a key of your own in the command's --api-key.")
    if s.idle_sleep and s.idle_unload and s.idle_unload <= s.idle_sleep:
        out.append("The model unloads before it would go to sleep.")
    return out


# ---- the config file

def _path(path: Path, base: Path) -> str:
    try:
        return Path(os.path.relpath(path, base)).as_posix()
    except ValueError:                                   # another drive
        return path.as_posix()


def pack_of(m: Model, setup: Setup) -> Path | None:
    """The model's pack: in the models folder, else where the config file has it."""
    found = find_pack(m, setup.models_dir)
    if found is None:
        entry = entry_of(load(setup.config) or {"models": []}, m)
        path = setup.config.parent / str(entry.get("model", "")) if entry else None
        found = path if path is not None and path.name == m.file and path.is_file() else None
    return found


def entry_values(key: str, setup: Setup) -> dict:
    """The model entry's settings; None: the engine's default, so the key is left out."""
    m, s, base = MODELS[key], setup.models[key], setup.config.parent
    stream = streams_kv(m, s)
    drafter = next((d for d in m.drafters if d.key == s.drafter), None)
    return {
        "model": _path(pack_of(m, setup) or setup.models_dir / m.file, base),
        "alias": key,
        "max-context": s.context,
        "parallel": s.slots,
        "slot-full-context": True if s.slots > 1 else None,
        "kv": s.kv,
        "kv-resident": "auto" if stream else None,
        "kv-ram-mib": kv_pool_mib(m, s) or None,
        "ple-io": "ram" if s.table_in_ram else None,
        "dflash2": _path(find_drafter(drafter, setup.models_dir) or setup.models_dir / drafter.download.folder, base)
        if drafter else None,
        "vision": "dynamic" if s.image_tokens else None,
        "vision-max-tokens": s.image_tokens or None,
        "video-max-tokens": s.video_tokens if m.video and s.image_tokens else None,
    }


# what a key left out of an entry means, where the file's "engine" block says otherwise
OFF = {"slot-full-context": False, "kv-resident": 0, "kv-ram-mib": 0, "ple-io": "direct", "vision": "off"}


def shared_values(setup: Setup) -> tuple[dict, dict]:
    """The "engine" and "server" blocks' settings; None as in entry_values()."""
    s = setup.shared
    engine = {
        "gpu": s.gpu,
        "vram-reserve-mib": s.vram_reserve_mib,
        "exclusive-cuda": s.exclusive_cuda or None,
        "conversation-cache-mib": s.cache_ram_mib or None,
        "conversation-cache-dynamic": True if s.cache_ram_mib else None,
        "conversation-cache-disk-mib": s.cache_disk_mib or None,
        "conversation-cache-slots": s.cache_slots,
        "ram-reserve-mib": s.ram_reserve_mib,
        "idle-sleep": s.idle_sleep or None,
        "idle-unload": s.idle_unload or None,
    }
    return engine, {"host": s.host if s.host != "127.0.0.1" else None, "port": s.port if s.port != 8080 else None,
                    "allowed-host": s.allowed_hosts or None}


def put(block: dict, values: dict) -> None:
    """Sets `values` in a config block, whichever way it spells the names; None removes one."""
    names = {config_name(k): k for k in block}
    for name, value in values.items():
        if value is None:
            block.pop(names.get(name, name), None)
        else:
            block[names.get(name, name)] = value


def entry_of(raw: dict, m: Model) -> dict | None:
    """The file's entry for the model: the one with its pack, else its alias."""
    entries = raw["models"]
    return (next((e for e in entries if Path(str(e.get("model", ""))).name == m.file), None)
            or next((e for e in entries if e.get("alias") == m.key), None))


def make_config(setup: Setup, raw: dict | None = None) -> dict:
    """The config for decided() settings: `raw`, a file read before, with them changed and the rest kept, or a new one."""
    raw = json.loads(json.dumps(raw)) if raw else {"version": CONFIG_VERSION, "models": []}
    engine, server = shared_values(setup)
    block = raw.setdefault("engine", {})
    put(block, engine)
    inherited = {config_name(k): v for k, v in block.items()}
    for key in setup.models:
        values, entry = entry_values(key, setup), entry_of(raw, MODELS[key])
        if entry is None:
            raw["models"].append(entry := {})
        else:
            values["alias"] = entry.get("alias", key)
            here = {config_name(k): v for k, v in entry.items()}
            for name in ("model", "dflash2"):            # the same file where the entry has it already
                old, new = here.get(name), values[name]
                if isinstance(old, str) and new and Path(old).name == Path(new).name and (setup.config.parent / old).exists():
                    values[name] = old
        if MODELS[key].mirror and not {"expert-mirror", "resident-experts"} & {*inherited, *map(config_name, entry)}:
            values["expert-mirror"] = "auto"
        for name, value in values.items():
            if name in inherited:
                want = OFF.get(name) if value is None else value
                values[name] = None if want is None or want == inherited[name] else want
        own = {config_name(k): v for k, v in entry.items()}
        put(entry, {**{name: None for name, value in engine.items() if own.get(name) != value}, **values})
    put(raw.setdefault("server", {}), server)
    return {k: v for k, v in raw.items() if v != {}}


def read_setup(config: Path, models_dir: Path, raw: dict | None) -> Setup:
    """The settings a config file has, for the models setup knows; the defaults without a file."""
    out = Setup(config, models_dir, {})
    if raw is None:
        return out
    engine = {config_name(k): v for k, v in raw.get("engine", {}).items()}
    server = {config_name(k): v for k, v in raw.get("server", {}).items()}
    first: dict = {}
    for m in MODELS.values():
        entry = entry_of(raw, m)
        if entry is None:
            continue
        own = {config_name(k): v for k, v in entry.items()}
        v = {**engine, **own}
        first = first or v
        slots = int(v.get("parallel", 1))
        context = int(v.get("max-context", 8192))
        drafter = Path(str(v.get("dflash2", ""))).name
        out.models[m.key] = ModelSettings(
            slots=slots, context=context if v.get("slot-full-context") or slots == 1 else context // slots,
            image_tokens=min(int(v.get("vision-max-tokens", 4096)), m.image_tokens) if v.get("vision", "off") != "off" else 0,
            video_tokens=int(v.get("video-max-tokens", 64000)), kv=v.get("kv") if v.get("kv") in m.cell else None,
            table_in_ram=v.get("ple-io") == "ram",
            drafter=next((d.key for d in m.drafters if d.download.folder == drafter), "pack"),
            kv_ram_mib=int(v["kv-ram-mib"]) if v.get("kv-ram-mib") else None)
    v = first or engine
    hosts = server.get("allowed-host", [])
    out.shared = SharedSettings(
        gpu=str(v.get("gpu", "0")), vram_reserve_mib=v.get("vram-reserve-mib"), exclusive_cuda=bool(v.get("exclusive-cuda")),
        cache_ram_mib=int(v.get("conversation-cache-mib", 0)), cache_disk_mib=int(v.get("conversation-cache-disk-mib", 0)),
        cache_slots=v.get("conversation-cache-slots"), ram_reserve_mib=v.get("ram-reserve-mib"),
        idle_sleep=int(v.get("idle-sleep", 0)), idle_unload=int(v.get("idle-unload", 0)), host=str(server.get("host", "127.0.0.1")),
        port=int(server.get("port", 8080)), allowed_hosts=hosts if isinstance(hosts, list) else [hosts])
    return out


def load(config: Path) -> dict | None:
    """The config file as written, None when there is none; ValueError when it is not one."""
    return read_config(str(config)) if config.exists() else None


def known_configs(folder: Path) -> list[str]:
    """The config files in `folder`."""
    out = []
    for path in sorted(folder.glob("*.json")):
        try:
            if path.stat().st_size > CONFIG_MAX:         # a tokenizer's or a dataset's
                continue
            read_config(str(path))
        except (ValueError, OSError):
            continue
        out.append(str(path))
    return out


def text_of(raw: dict) -> str:
    return json.dumps(raw, indent=2, ensure_ascii=False) + "\n"


def backup_path(config: Path) -> Path:
    """A free name beside the file for the version about to be replaced."""
    n = 0
    while (path := config.with_name(f"{config.name}.bak{n or ''}")).exists():
        n += 1
    return path


def write_config(config: Path, raw: dict) -> Path | None:
    """Writes the file; the one it replaces is kept beside it, and returned."""
    backup = backup_path(config) if config.exists() else None
    if backup is not None:
        config.replace(backup)
    config.parent.mkdir(parents=True, exist_ok=True)
    config.write_text(text_of(raw), encoding="utf-8")
    return backup


def serve_command(setup: Setup, engine: str, base: Path) -> str:
    """The line that serves the config, as typed in `base`."""
    def word(path: Path) -> str:
        text = _path(path, base)
        text = str(path) if text.startswith("..") else text
        text = text.replace("/", os.sep)
        return f'"{text}"' if " " in text else text
    key = "" if setup.shared.host in LOOPBACK else " --api-key YOUR_KEY"
    exe = word(Path(engine))
    return f"{exe if os.sep in exe else os.path.join('.', exe)} serve --config {word(setup.config)}{key}"


def as_json(setup: Setup) -> dict:
    return {"config": str(setup.config), "models_dir": str(setup.models_dir),
            "models": {k: asdict(s) for k, s in setup.models.items()}, "shared": asdict(setup.shared)}


def from_json(data: dict) -> Setup:
    """as_json()'s inverse; ValueError for a value of the wrong kind."""
    def numbers(cls, values):
        out = {}
        for name, f in cls.__dataclass_fields__.items():
            if name not in values:
                continue
            v, kind = values[name], str(f.type)
            if v is None and "None" in kind:
                pass
            elif kind.startswith("int") and (isinstance(v, bool) or not isinstance(v, int)):
                raise ValueError(f"{name.replace('_', ' ')}: a whole number is needed")
            elif kind.startswith("str") and not isinstance(v, str) or kind.startswith("bool") and not isinstance(v, bool):
                raise ValueError(f"{name}: wrong kind of value")
            elif kind.startswith("list") and not (isinstance(v, list) and all(isinstance(x, str) for x in v)):
                raise ValueError(f"{name}: a list of names")
            out[name] = v
        return cls(**out)
    models = data.get("models", {})
    if not set(models) <= set(MODELS):
        raise ValueError("unknown model")
    return Setup(Path(data["config"]), Path(data["models_dir"]), {k: numbers(ModelSettings, models[k]) for k in MODELS if k in models},
                 numbers(SharedSettings, data.get("shared", {})))
