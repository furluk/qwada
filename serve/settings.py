"""The web page's settings. The server keeps a draft of a config: read from a file, edited on the page, put to work and
written to a file, each on its own. What runs may differ from every file.
Options of the server apply at once; those the engine starts with reload the model once the running requests have ended."""
from __future__ import annotations

import copy
import os
import re
import shutil
import sys
import threading
from argparse import Namespace
from dataclasses import asdict, replace
from pathlib import Path

from serve import ROOT
from serve.api.safeguards import permivox_problem
from serve.config import SAMPLING_KEYS, build_parser, config_name, load_config_file, read_config, sampling_defaults_from_config
from serve.engine.errors import ModelBusy
from serve.engine.flags import flag_value
from serve.engine.vision import check_gpu, child_env
from serve.security import allowed_hosts_of, exposed_without_key
from serve.setup import plan
from serve.setup.catalog import GIB, MODELS
from serve.setup.machine import read_machine

LIVE = ("temperature", "top-p", "top-k", "min-p", "repetition-penalty", "presence-penalty", "frequency-penalty", "max-tokens",
        "reasoning-budget-tokens", "thinking-loop-tokens", "idle-sleep", "idle-unload")
DEFAULTS = {"repetition-penalty": 1, "thinking-loop-tokens": 256}     # where neither the model file nor 0 says it
FIT = "fit-max-tokens"                                   # a switch of a model
SWITCH = "exclusive-cuda"                                # applies at once too
SHARED = ("idle-sleep", "idle-unload", SWITCH)           # the same for every model
# what the page's reload settings are called in the config file
LOAD = {"slots": "parallel", "context": "max-context", "image_tokens": "vision-max-tokens", "video_tokens": "video-max-tokens",
        "kv": "kv", "table_in_ram": "ple-io", "drafter": "dflash2", "kv_ram_mib": "kv-ram-mib"}
LOAD_SHARED = {"vram_reserve_mib": "vram-reserve-mib", "cache_ram_mib": "conversation-cache-mib",
               "cache_disk_mib": "conversation-cache-disk-mib", "cache_slots": "conversation-cache-slots", "ram_reserve_mib": "ram-reserve-mib"}
OPEN = ("vram_reserve_mib", "cache_slots", "ram_reserve_mib")        # may be left to the engine; 0 is a value of its own
REVIEW = "local-tool-review"
PERMIVOX = (REVIEW, "permivox-backend", "permivox-dashboard")
# in use after a restart of the server
SERVER = {"host": "127.0.0.1", "port": 8080, "allowed-host": [], "lazy": False, REVIEW: False, "permivox-backend": "auto",
          "permivox-dashboard": False}
SHOWN = {*LIVE, FIT, "gpu", *SHARED, *LOAD.values(), *LOAD_SHARED.values()}
# the options a running model takes; a change to any other starts the engine again
AT_ONCE = {*LIVE, *SHARED, *(k.replace("_", "-") for k in SAMPLING_KEYS), "min-free-vram-mib", FIT, "answer-room"}
NEW_SERVICE = ("model", "alias", "gpu", "grammar")       # what a service is made with

SLOTS = ("parallel", "max-context", "slot-full-context")
FILE_NAME = re.compile(r"[\w][\w .()+-]{0,99}")


def named(block: dict) -> dict:
    """A config block with its names spelled one way."""
    return {config_name(k): v for k, v in block.items()}


def effective(raw: dict) -> list[dict]:
    """Each model's settings, those of every model included."""
    shared = named(raw.get("engine", {}))
    return [{**shared, **named(entry)} for entry in raw["models"]]


def same(a: dict, b: dict) -> bool:
    """Whether two configs serve the same models the same way."""
    return effective(a) == effective(b)


def names(raw: dict) -> list[str]:
    return [str(e.get("alias") or Path(str(e.get("model", ""))).name) for e in map(named, raw["models"])]


def short(path) -> str:
    """As it is typed in the folder that the server was started in."""
    path = Path(path)
    return os.path.relpath(path) if path.is_absolute() and path.is_relative_to(Path.cwd()) else str(path)


def line_of(words: list[str]) -> str:
    return " ".join(f'"{w}"' if " " in w else w for w in words)


class Settings:
    """`server` holds the startup's functions, which read a config file the same way here."""

    def __init__(self, server, router, argv: list[str], known, models: list[tuple]):
        self.server, self.router, self.argv, self.known = server, router, list(argv), known
        self.parser = build_parser()
        self.parser.error = server.fail
        cli = self.parser.parse_known_args(self.argv)[0]
        self.started, self.engine_bin = Path(os.path.abspath(cli.config)), cli.engine_bin
        given = {config_name(w.split("=")[0]) for w in self.argv if w.startswith("--")}
        self.fixed = given | {name.removeprefix("no-") for name in given}      # the command line wins
        self.models = [(a, cfg) for a, cfg in models]    # each service's options and checked model, as they are in use
        self.lock = threading.Lock()
        self.machine, self.turn, self.backed_up = None, None, set()
        self.running = read_config(str(self.started))    # the config in use; its "server" until the server restarts
        self.files = {self.started: self.running}        # what each file held when it was last read or written here
        self._take(self.running, self.started)

    # ---- the draft: `base` with the page's `edits` ({(model number or None for all, name): value})

    def _take(self, raw: dict, file: Path) -> None:
        self.base, self.draft, self.edits, self.file = raw, copy.deepcopy(raw), {}, file

    def _at(self, name) -> int:
        """The draft's model `name`; none: the one that runs, else the first."""
        have = names(self.draft)
        if name is None:
            shown = names(self.running)[self._shown()]
            return have.index(shown) if shown in have else 0
        if name not in have:
            raise ValueError(f"{name}: not a model of this config")
        return have.index(name)

    def _shown(self) -> int:
        shown = self.router.shown()
        return self.router.services.index(shown) if shown in self.router.services else 0

    def _setup(self, raw: dict, i: int) -> tuple[str, plan.Setup] | None:
        """The entry's settings as setup reads them, for a model it knows."""
        if not hasattr(self.router.front.engine, "spawn"):
            return None
        for key, m in MODELS.items():
            if plan.entry_of(raw, m) is raw["models"][i]:
                setup = plan.read_setup(self.file, self.file.parent, raw)
                setup.models = {key: setup.models[key]}
                own = effective(raw)[i]
                for name, option in LOAD_SHARED.items():
                    setattr(setup.shared, name, own.get(option, None if name in OPEN else 0))
                return key, setup
        return None

    @staticmethod
    def _load_values(found: tuple[str, plan.Setup]) -> dict:
        key, setup = found
        return {**{k: v for k, v in asdict(setup.models[key]).items() if k in LOAD},
                **{k: getattr(setup.shared, k) for k in LOAD_SHARED}}

    def _values(self, raw: dict, i: int) -> dict:
        """The page's settings of a model in `raw`."""
        own, server, found = effective(raw)[i], named(raw.get("server", {})), self._setup(raw, i)
        hosts = server.get("allowed-host", [])
        return {**{k: own.get(k) for k in LIVE}, FIT: bool(own.get(FIT)), SWITCH: bool(own.get(SWITCH)), "gpu": str(own.get("gpu", "0")),
                **(self._load_values(found) if found else {}), **{k: server.get(k, v) for k, v in SERVER.items()},
                "allowed-host": hosts if isinstance(hosts, list) else [hosts]}

    def edit(self, data: dict) -> dict:
        """POST /v1/settings: changes `values` of the draft's `model`, and nothing else."""
        with self.lock:
            i, values = self._at(data.get("model")), data.get("values")
            if not isinstance(values, dict):
                raise ValueError("values: the settings to change")
            before, edits = self._values(self.base, i), dict(self.edits)
            for name, value in values.items():
                if name not in before:
                    raise ValueError(f"{name}: not a setting")
                where = (i if name in LIVE and name not in SHARED or name in LOAD or name == FIT else None, name)
                edits.pop(where, None)
                if value != before[name] or isinstance(value, bool) != isinstance(before[name], bool):
                    edits[where] = value
            self.draft, self.edits = self._edited(edits), edits
            return self._view(names(self.draft)[i])

    def _edited(self, edits: dict) -> dict:
        """The base with the edits in it; ValueError for a value out of range."""
        raw = copy.deepcopy(self.base)
        for i in range(len(raw["models"])):
            load = {name: v for (k, name), v in edits.items() if name in LOAD and k == i}
            if load:
                raw = self._put_load(raw, i, load)
            for (k, name), value in edits.items():
                if k == i and name in LIVE:
                    self._number(name, value)
                    plan.put(raw["models"][i], {name: value})
                elif k == i and name == FIT:
                    self._boolean(name, value)
                    plan.put(raw["models"][i], {name: None if value == bool(named(raw.get("engine", {})).get(name)) else value})
        for (k, name), value in edits.items():
            if k is None and name not in SERVER:
                self._put_shared(raw, name, value)
        self._put_server(raw, {name: v for (_, name), v in edits.items() if name in SERVER})
        for i in range(len(raw["models"])):
            self._refuse_new(self._setup(self.base, i), self._setup(raw, i))
        return {k: v for k, v in raw.items() if v != {}}

    @staticmethod
    def _refuse_new(old, new) -> None:
        """ValueError for what is wrong with a setup and was not before."""
        errors = [e for e in plan.check(new[1]) if e not in plan.check(old[1])] if old and new else []
        if errors:
            raise ValueError(errors[0])

    @staticmethod
    def _number(name: str, value) -> None:
        if value is not None and (isinstance(value, bool) or not isinstance(value, (int, float))):
            raise ValueError(f"{name}: a number is needed")

    @staticmethod
    def _boolean(name: str, value) -> None:
        if not isinstance(value, bool):
            raise ValueError(f"{name}: true or false")

    def _put_load(self, raw: dict, i: int, load: dict) -> dict:
        """The config with the model's reload settings changed; the rest of the file stays as it is written."""
        key, old = self._setup(raw, i)
        data = plan.as_json(old)
        data["models"][key].update(load)
        new = plan.from_json(data)
        self._refuse_new((key, old), (key, new))
        was, now = (named(plan.make_config(x, raw)["models"][i]) for x in (old, new))
        changed = {k for k in {*was, *now} if was.get(k) != now.get(k)}
        if changed & set(SLOTS):                         # they only mean something together
            changed |= set(SLOTS)
        plan.put(raw["models"][i], {k: now.get(k) for k in changed})
        return raw

    def _put_shared(self, raw: dict, name: str, value) -> None:
        """One value for every model, whatever an entry said before."""
        if name == SWITCH:
            self._boolean(name, value)
        elif name == "gpu":
            try:
                check_gpu(value if isinstance(value, str) and value else "?")
            except ValueError:
                raise ValueError("gpu: numbers like 0 or 0,1, or auto") from None
        else:
            self._number(name, value)
        if name in LOAD_SHARED and isinstance(value, float):
            raise ValueError(f"{LOAD_SHARED[name]}: a whole number is needed")
        option = LOAD_SHARED.get(name, name)
        new = {option: value if name in OPEN else value or None}
        if name == "cache_ram_mib" and not any("conversation-cache-dynamic" in e for e in effective(raw)) or \
                name == "cache_ram_mib" and not value:
            new["conversation-cache-dynamic"] = True if value else None
        for entry in raw["models"]:
            plan.put(entry, dict.fromkeys(new))
        plan.put(raw.setdefault("engine", {}), new)

    def _put_server(self, raw: dict, values: dict) -> None:
        if not values:
            return
        block = raw.setdefault("server", {})
        now = {**SERVER, **named(block), **values}
        for name in ("lazy", REVIEW, "permivox-dashboard"):
            self._boolean(name, now[name])
        if isinstance(now["port"], bool) or not isinstance(now["port"], int) or not 1 <= now["port"] <= 65535:
            raise ValueError("port: a number from 1 to 65535")
        if not isinstance(now["host"], str) or not now["host"].strip():
            raise ValueError("host: an address to listen on")
        allowed_hosts_of(now["allowed-host"])
        if now["permivox-backend"] not in ("auto", "embedded", "classic"):
            raise ValueError("permivox-backend: auto, embedded or classic")
        if values.get(REVIEW) and permivox_problem():
            raise ValueError(permivox_problem())
        if not now[REVIEW]:                              # the others mean nothing without it
            values.update({name: SERVER[name] for name in PERMIVOX})
        elif now["permivox-backend"] == "classic":
            values["permivox-dashboard"] = False
        plan.put(block, {k: None if v == SERVER[k] else v for k, v in values.items()})

    # ---- reading

    def view(self, name=None) -> dict:
        """GET /v1/settings: the draft, seen from one of its models."""
        with self.lock:
            return self._view(name)

    def _view(self, name) -> dict:
        i, have, runs = self._at(name), names(self.draft), names(self.running)
        own, was, cfg = effective(self.draft)[i], None, None
        if have[i] in runs:
            k = runs.index(have[i])
            was, cfg = effective(self.running)[k], self.models[k][1]
        found = self._setup(self.draft, i)
        sampling = sampling_defaults_from_config(cfg) if cfg else {}
        options = {**LOAD, **LOAD_SHARED}
        applied, on_disk = same(self.draft, self.running), self.files.get(self.file)
        return {
            "file": self.file.name, "folder": str(self.file.parent), "files": self._listed(), "command": self._command(),
            "models": have, "model": have[i], "added": [n for n in have if n not in runs], "removed": [n for n in runs if n not in have],
            "values": self._values(self.draft, i), "runs": self._values(self.running, k) if cfg else None, "defaults": {k: sampling.get(k.replace("-", "_"), DEFAULTS.get(k, 0)) for k in LIVE} if cfg else None,
            "facts": plan.facts(MODELS[found[0]]) if found else None,
            "fixed": [k for k in (*LIVE, FIT, SWITCH, "gpu", *options, *SERVER) if options.get(k, k) in self.fixed],
            "exposed": exposed_without_key(self._server(self.draft).get("host", SERVER["host"]), getattr(self.router.front, "api_key", None)),
            "cuda": self.router.gpu_watch is not None, "permivox": permivox_problem(),
            "others": [{"name": k, "value": own.get(k), "was": was.get(k)} for k in sorted({*own, *was} - SHOWN - {"slot-full-context"})
                       if own.get(k) != was.get(k)] if was is not None else [],
            "applied": applied, "saved": on_disk is not None and same(self.draft, on_disk) and self._server(self.draft) == self._server(on_disk),
            "running_saved": self._running_saved(), "outside": self._outside(self.file),
            "reload": not applied and self._will_reload(), "restart": self._needs_restart(), "status": self.status()}

    def _listed(self) -> list[str]:
        return [Path(f).name for f in plan.known_configs(self.started.parent)]

    @staticmethod
    def _server(raw: dict) -> dict:
        return named(raw.get("server", {}))

    def _running_saved(self) -> bool:
        return any(same(self.running, raw) for raw in self.files.values())

    def _outside(self, file: Path) -> bool:
        """Whether someone else changed the file since it was read or written here."""
        try:
            return self.files.get(file) != read_config(str(file))
        except ValueError:
            return True

    def _needs_restart(self) -> list[str]:
        """The server's own settings in the draft, such as the port, that differ from those in use."""
        a, b = self._server(self.running), self._server(self.draft)
        return sorted(k for k in {*a, *b} if a.get(k) != b.get(k) and k not in self.fixed)

    def dashboard_off(self) -> bool:
        """Whether the draft switches the PermiVox dashboard off."""
        server = self._server(self.draft)
        return any(k not in self.fixed and not server.get(k, SERVER.get(k)) for k in ("local-tool-review", "permivox-dashboard"))

    def _will_reload(self) -> bool:
        """Whether the loaded model starts again when the draft is applied."""
        now, new, shown = effective(self.running), effective(self.draft), self.router.shown()
        if not shown.loaded():
            return False
        if [[e.get(k) for k in NEW_SERVICE] for e in now] != [[e.get(k) for k in NEW_SERVICE] for e in new]:
            return True
        k = self._shown()
        skipped = {config_name(flag) for flag in getattr(self.models[k][0], "skipped", ())}
        return any(now[k].get(x) != new[k].get(x) for x in {*now[k], *new[k]} - AT_ONCE - skipped)

    def _command(self) -> str | None:
        """What starts the server with the draft's file, when that is another than it was started with."""
        if self.file == self.started:
            return None
        words, skip = [short(self.engine_bin or "qwada"), "serve"], False
        for word in self.argv:
            flag, eq, _ = word.partition("=")
            if skip:
                skip = False
            elif flag in ("--config", "--engine-bin", "--api-key"):
                skip = not eq
                words += {"--config": [flag, short(self.file)], "--api-key": [flag, "YOUR_KEY"]}.get(flag, [])
            else:
                words.append(word)
        return line_of(words)

    def tune_command(self) -> str:
        """What tunes every model of the running config. The tuner writes a new file beside it."""
        own = Path(self.engine_bin or "qwada")
        engine = [] if own.resolve() == (ROOT / "bin" / own.name).resolve() else ["--engine", short(own)]
        return line_of([short(sys.executable), short(ROOT / "tools" / "tune.py"), "--config", short(self.in_use()[1]), *engine])

    def status(self) -> dict:
        """The reload asked for last: waiting for `running` requests, reloading, or how it failed; whether a file has the
        settings in use; and the file that a restart takes."""
        turn, router, out = self.turn, self.router, {"phase": None, "saved": self._running_saved(), "file": self.file.name}
        if turn is not None and turn.state == "waiting":
            out.update(phase="reloading" if router.swap else "waiting", running=router.running)
        elif turn is not None and turn.state == "failed":
            out.update(phase="failed", error=str(turn.error))
        return out

    def in_use(self) -> tuple[dict, Path, bool]:
        """The running config, the file whose folder its paths start from, and whether a file has it."""
        with self.lock:
            files = [self.file, *self.files]
            return copy.deepcopy(self.running), next((f for f in files if f in self.files and same(self.files[f], self.running)), self.file), \
                self._running_saved()

    def _now(self):
        """This machine, and the GiB of RAM that the loaded model holds."""
        with self.lock:
            current, held = self.router.shown(), None
            if current.loaded() and current in self.router.services:
                held = self._setup(self.running, self.router.services.index(current))
        if self.machine is None:
            self.machine = read_machine(self.engine_bin)
        self.machine.refresh()
        if held is None:
            return self.machine, 0.0
        used = plan.memory(held[0], plan.decided(held[1], self.machine), self.machine).ram_total - plan.ram_reserve(held[1].shared)
        peak = getattr(current.engine, "peak_ram", lambda: None)()      # the plan counts what the model may grow to
        return self.machine, max(min(used, self.machine.ram - self.machine.free_ram, peak / GIB if peak else used), 0.0)

    def ram(self) -> dict:
        """GiB of RAM: all, free now, and what the loaded model would give back."""
        machine, held = self._now()
        return {"total": machine.ram, "free": machine.free_ram, "held": held}

    def preview(self, data: dict) -> dict:
        """What the draft's model takes."""
        with self.lock:
            found = self._setup(self.draft, self._at(data.get("model")))
        if found is None:
            return {}
        machine, held = self._now()                      # what the loaded model holds is free for the reload
        machine, (key, setup) = replace(machine, free_ram=machine.free_ram + held), found
        now = plan.memory(key, plan.decided(setup, machine), machine)
        card = plan.main_card(setup.shared, machine)
        return {"ram": now.ram, "vram": now.vram, "status": now.status, "notes": now.notes, "machine_ram": machine.ram,
                "free_ram": machine.free_ram, "card_vram": card.vram if card else 0,
                "cards": [[str(c.index), c.name] for c in machine.cards]}

    # ---- files

    def _path(self, name) -> Path:
        if not isinstance(name, str) or not FILE_NAME.fullmatch(name) or name.endswith((".", " ")):
            raise ValueError("give a file name of letters, digits, spaces and . _ - ( )")
        return self.started.with_name(name if name.lower().endswith(".json") else f"{name}.json")

    def load(self, data: dict) -> dict:
        """POST /v1/settings/load: the draft becomes the file `config`, or what runs when that is null."""
        with self.lock:
            name = data.get("config")
            if name is None:
                self._take(self.running, self.file)
                return self._view(None)
            before = self.base, self.draft, self.edits, self.file
            if name not in self._listed():
                raise ValueError(f"{name}: not a config file in {self.started.parent}")
            path = self.started.with_name(name)
            load_config_file(str(path), self.parser)     # names and blocks; its models are checked when it is applied or saved
            raw = read_config(str(path))
            self._take(raw, path)
            try:
                self.files[path] = raw
                return self._view(None)
            except (ValueError, TypeError) as e:         # a value of the wrong kind
                self.base, self.draft, self.edits, self.file = before
                raise ValueError(f"{name}: {e}") from None

    def save(self, data: dict) -> dict:
        """POST /v1/settings/save: writes the draft to its file, or to a new one of `name` that it then belongs to.
        "exists" and "changed" ask for `overwrite`."""
        with self.lock:
            path = self.file if data.get("name") is None else self._path(data["name"])
            if path.exists() and data.get("overwrite") is not True:
                if path != self.file:
                    return {"status": "exists", "name": path.name}
                if self._outside(path):
                    return {"status": "changed", "name": path.name}
            if path.exists() and path != self.file and path.name not in self._listed():
                raise ValueError(f"{path.name} is there and not a config file")
            if not same(self.draft, self.running) or self._needs_restart():
                self._parsed(self.draft)                 # refuses what would not start
            self._write(path, plan.text_of(self.draft))
            self.files[path] = self.draft
            self._take(self.draft, path)
            print(f"[server] settings saved: {path}", flush=True)
            return {"status": "saved", "name": path.name}

    def next_start(self) -> tuple[dict[str, str | None], int]:
        """What a restart takes from here: its options, with the draft's file as it is on the disk, and the port. ValueError
        when the server would not start."""
        with self.lock:
            raw = read_config(str(self.file))
            a, have, shown = self._parsed(raw)[0][0], names(raw), self.router.shown()
            if a.local_tool_review and permivox_problem():
                raise ValueError(permivox_problem())
            options, runs = {"config": str(self.file)}, names(self.running)[self._shown()]
            if shown.loaded() and runs in have:
                options["model"] = runs                  # the one that runs starts again
            elif self.parser.parse_known_args(self.argv)[0].model not in have:
                options["model"] = None
            return options, a.port

    def _write(self, path: Path, text: str) -> None:
        if path.exists() and path not in self.backed_up:   # the file as it was before this server's first change
            shutil.copy2(path, plan.backup_path(path))
        self.backed_up.add(path)
        trial = path.with_name(f"{path.name}.new")
        trial.write_text(text, encoding="utf-8")
        os.replace(trial, path)

    def _parsed(self, raw: dict) -> list[tuple]:
        """Each model's options and checked model for a config, by the start's own checks."""
        trial = self.started.with_name(f"{self.started.name}.new")
        try:
            trial.write_text(plan.text_of(raw), encoding="utf-8")
            return self.server.read_models(self.parser, [*self.argv, "--config", str(trial)], self.known)
        except SystemExit as e:
            raise ValueError((getattr(e, "why", None) or str(e)).replace(trial.name, self.file.name)) from None
        finally:
            trial.unlink(missing_ok=True)

    # ---- putting it to work

    def apply(self, data: dict) -> dict:
        """POST /v1/settings/apply: the draft becomes what runs; no file changes. Where the draft lacks the running model,
        its `model` starts."""
        with self.lock:
            if self.turn is not None and self.turn.state == "waiting":
                raise ModelBusy("a reload is under way; try again when it has finished")
            i, raw = self._at(data.get("model")), copy.deepcopy(self.draft)
            if same(raw, self.running):
                return {"status": "unchanged"}
            if any(svc.loading for svc in self.router.services):
                raise ModelBusy("the model is loading; try again when it is ready")
            raw["server"] = self.running.get("server", {})   # the server keeps its own until it restarts
            models = self._parsed(raw)
            if self._made_with(models) == self._made_with(self.models):
                return self._change(raw, models)
            turn, loaded = self._switch(raw, models, i)
        if not loaded:
            self.router.wait(turn, 60)
        return {"status": "reload" if loaded else "applied"}

    @staticmethod
    def _made_with(models: list[tuple]) -> list:
        return [(a.model, cfg.get("model_name"), a.gpu, a.grammar) for a, cfg in models]

    def _switch(self, raw: dict, models: list[tuple], i: int):
        """Other services take over."""
        try:
            services = self.server.make_services(models)
        except SystemExit as e:
            raise ValueError(getattr(e, "why", None) or str(e)) from None
        shown = self.router.shown()
        first = next((s for s in services if s.model == shown.model), services[i])
        before, loaded = (self.router.services, self.running, self.models), shown.loaded()
        print(f"[server] settings applied: models {', '.join(s.model for s in services)}", flush=True)
        self.turn = self.router.switch(services, first, lambda: self._install(services, raw, models), lambda: self._install(*before))
        return self.turn, loaded

    def _install(self, services: list, raw: dict, models: list[tuple]) -> None:
        with self.lock:
            self.router.install(services)
            self.running, self.models = raw, list(models)

    def _change(self, raw: dict, models: list[tuple]) -> dict:
        """The same services with other options."""
        reload = [k for k, (_, cfg) in enumerate(models) if self._differs(k, cfg)]
        before, was = list(self.models), self.running
        self.running = raw
        print("[server] settings applied", flush=True)
        waits = False
        for k, (a, cfg) in enumerate(models):
            svc = self.router.services[k]
            self._set_live(k, a, cfg)
            if k in reload and svc.loaded():
                waits = True
                self.turn = self.router.reload(svc, lambda k=k: self._set_engine(k, models[k][1]), lambda: self._undo(was, before, reload))
                continue
            hidden = self._hides(k)
            self._set_engine(k, cfg)
            if svc.loaded() and self._hides(k) != hidden:
                svc.gpu_hidden = not hidden
                threading.Thread(target=self._hide, args=(svc, not hidden), daemon=True).start()
        return {"status": "reload" if waits else "applied"}

    def _args(self, k: int) -> list[str]:
        return getattr(self.router.services[k].engine, "spawn", (None, []))[1]

    def _hides(self, k: int) -> bool:
        return f"--{SWITCH}" in self._args(k)

    @staticmethod
    def _hide(svc, hide: bool) -> None:
        """Between the running requests."""
        try:
            svc.hide_gpu(hide)
        except (ValueError, RuntimeError) as e:
            print(f"[server] warning: exclusive CUDA not changed ({e})", flush=True)

    def _differs(self, k: int, cfg: dict) -> bool:
        """Whether the engine has to start again for it."""
        if not hasattr(self.router.services[k].engine, "spawn"):
            return False
        now, new = ([w for w in args if w != f"--{SWITCH}"] for args in (self._args(k), self.server.spawn_args(cfg, self.known)))
        return now != new or cfg.get("vision") != self.models[k][1].get("vision")

    def _set_live(self, k: int, a, cfg: dict) -> None:
        svc = self.router.services[k]
        self.server.set_options(svc, a)
        svc.sampling_defaults = self.server.model_sampling(a, cfg)
        self.models[k] = (a, {**cfg, "vision": self.models[k][1].get("vision")})   # the encoder's with the engine's

    def _set_engine(self, k: int, cfg: dict) -> None:
        """What the engine starts with next."""
        svc = self.router.services[k]
        if not hasattr(svc.engine, "spawn"):
            return
        a, now = self.models[k]
        args = self.server.spawn_args(cfg, self.known)
        svc.engine.spawn = (cfg["engine_bin"], args, svc.engine.spawn[2], cfg.get("log"), child_env(cfg))
        svc.engine.max_context = int(flag_value(args, "--max-context") or 0)
        if svc.gpu_hidden is not None:
            svc.gpu_hidden = self._hides(k)
        if cfg.get("vision") != now.get("vision"):
            old, svc.vision = svc.vision, self.server.make_vision(a, cfg, svc.engine, start=False)
            if old is not None:
                old.close()
        self.models[k] = (a, cfg)

    def _undo(self, was: dict, before: list[tuple], reloaded: list[int]) -> None:
        """What ran before a change whose reload failed; the draft stays."""
        with self.lock:
            self.running = was
            for k, (a, cfg) in enumerate(before):
                if k in reloaded:
                    self._set_engine(k, cfg)
                self._set_live(k, a, cfg)

    def note(self, name: str, value) -> None:
        """A setting changed beside the dialog, in the page's side panel: it runs, and the draft has it to be saved."""
        with self.lock:
            running = copy.deepcopy(self.running)
            self._put_shared(running, name, value)
            self.running = {k: v for k, v in running.items() if v != {}}
            for k, (a, cfg) in enumerate(self.models):
                if name == SWITCH and "args" in cfg:
                    args = [w for w in cfg["args"] if w != f"--{SWITCH}"]
                    self.models[k] = (a, {**cfg, "args": [*args, *[f"--{SWITCH}"] * value]})
                    engine = self.router.services[k].engine
                    engine.spawn = (engine.spawn[0], self.server.spawn_args(self.models[k][1], self.known), *engine.spawn[2:])
                elif name != SWITCH:
                    self.models[k] = (Namespace(**{**vars(a), name.replace("-", "_"): value}), cfg)
            edits = {**self.edits, (None, name): value}
            self.draft, self.edits = self._edited(edits), edits
