"""The web page's settings: read from the config file, written back to it, and put to work on the running server. Options of
the server apply at once; those the engine starts with reload the model once the running requests have ended.
The server can also go over to another config file beside the present one."""
from __future__ import annotations

import json
import os
import shutil
import threading
from dataclasses import asdict, replace
from pathlib import Path

from serve.config import build_parser, config_name, read_config, sampling_defaults_from_config
from serve.engine.errors import ModelBusy
from serve.engine.flags import flag_value
from serve.engine.vision import child_env
from serve.setup import plan
from serve.setup.catalog import MODELS
from serve.setup.machine import read_machine

LIVE = ("temperature", "top-p", "top-k", "min-p", "max-tokens", "reasoning-budget-tokens", "idle-sleep", "idle-unload")
SHARED = ("idle-sleep", "idle-unload")                   # the same for every model
# what the page's reload settings are called in the config file
LOAD = {"slots": "parallel", "context": "max-context", "image_tokens": "vision-max-tokens", "video_tokens": "video-max-tokens",
        "kv": "kv", "table_in_ram": "ple-io", "drafter": "dflash2", "kv_ram_mib": "kv-ram-mib"}
LOAD_SHARED = {"vram_reserve_mib": "vram-reserve-mib", "cache_ram_mib": "conversation-cache-mib",
               "cache_disk_mib": "conversation-cache-disk-mib"}

SLOTS = ("parallel", "max-context", "slot-full-context")


class Settings:
    """`server` holds the startup's functions, which read a config file the same way here."""

    def __init__(self, server, router, argv: list[str], known, models: list[tuple]):
        self.server, self.router, self.argv, self.known = server, router, list(argv), known
        self.parser = build_parser()
        self.parser.error = server.fail
        cli = self.parser.parse_known_args(self.argv)[0]
        self.config, self.engine_bin = Path(os.path.abspath(cli.config)), cli.engine_bin
        self.fixed = {config_name(w.split("=")[0]) for w in self.argv if w.startswith("--")}   # the command line wins
        self.models = [(a, cfg) for a, cfg in models]    # each service's options and checked model, as they are in use
        self.lock = threading.Lock()
        self.machine, self.turn, self.backed_up = None, None, False
        self.started_with = read_config(str(self.config)).get("server", {})   # in use until the server restarts

    # ---- reading

    def _find(self, name) -> int:
        svc = self.router.shown() if name is None else self.router.service_for(name)
        if svc is None:
            raise ValueError("model not found")
        if svc not in self.router.services:
            raise ValueError("the server is going over to another config file")
        return self.router.services.index(svc)

    def _setup(self, raw: dict, i: int) -> tuple[str, plan.Setup] | None:
        """The entry's settings as setup reads them, for a model it knows."""
        for key, m in MODELS.items():
            if plan.entry_of(raw, m) is raw["models"][i]:
                setup = plan.read_setup(self.config, self.config.parent, raw)
                setup.models = {key: setup.models[key]}
                return key, setup
        return None

    def _read(self, name) -> tuple[int, dict, tuple[str, plan.Setup] | None]:
        i, raw = self._find(name), read_config(str(self.config))
        if len(raw["models"]) != len(self.router.services):
            raise ValueError("the config file lists other models than this server runs: load it again")
        found = self._setup(raw, i) if hasattr(self.router.services[i].engine, "spawn") else None
        return i, raw, found

    def view(self, name=None) -> dict:
        """GET /v1/settings."""
        with self.lock:
            return self._view(name)

    def _view(self, name) -> dict:
        i = self._find(name)
        svc, (a, cfg) = self.router.services[i], self.models[i]
        about = {"model": svc.model, "config": str(self.config), "files": [Path(f).name for f in plan.known_configs(self.config.parent)],
                 "status": self.status(), "restart": [], "live": None, "load": None}
        try:
            i, raw, found = self._read(name)
        except ValueError as e:                          # another file can still be opened
            return {**about, "error": str(e)}
        own = {config_name(k): v for k, v in {**raw.get("engine", {}), **raw["models"][i]}.items()}
        sampling = sampling_defaults_from_config(cfg)
        out = {**about, "fixed": [], "restart": self._needs_restart(raw),
               "live": {k: own.get(k) for k in LIVE}, "defaults": {k: sampling.get(k.replace("-", "_"), 0) for k in LIVE},
               "load": None}
        out["fixed"] = [k for k in LIVE if k in self.fixed]
        if found is not None:
            key, setup = found
            out["load"] = self._load_values(key, setup)
            out["facts"] = plan.facts(MODELS[key])
            out["fixed"] += [k for k, option in {**LOAD, **LOAD_SHARED}.items() if option in self.fixed]
        return out

    def _needs_restart(self, raw: dict) -> list[str]:
        """The server's own settings in the file, such as the port, that differ from those in use."""
        a, b = ({config_name(k): v for k, v in x.items()} for x in (self.started_with, raw.get("server", {})))
        return sorted(k for k in {*a, *b} if a.get(k) != b.get(k) and k not in self.fixed)

    @staticmethod
    def _load_values(key: str, setup: plan.Setup) -> dict:
        return {**{k: v for k, v in asdict(setup.models[key]).items() if k in LOAD},
                **{k: getattr(setup.shared, k) for k in LOAD_SHARED}}

    def status(self) -> dict:
        """The reload asked for last: waiting for `running` requests, reloading, or how it failed."""
        turn, router = self.turn, self.router
        if turn is None:
            return {"phase": None}
        if turn.state == "waiting":
            return {"phase": "reloading" if router.swap else "waiting", "running": router.running}
        return {"phase": "failed", "error": str(turn.error)} if turn.state == "failed" else {"phase": None}

    # ---- changing

    def _wanted(self, found, load: dict) -> tuple[str, plan.Setup]:
        """The entry's settings with the page's reload settings in them; ValueError for one out of range."""
        key, setup = found
        data = plan.as_json(setup)
        for name, value in load.items():
            if name in LOAD:
                data["models"][key][name] = value
            elif name in LOAD_SHARED:
                data["shared"][name] = value
            else:
                raise ValueError(f"{name}: not a setting")
        new = plan.from_json(data)
        errors = plan.check(new)
        if errors:
            raise ValueError(errors[0])
        return key, new

    def preview(self, data: dict) -> dict:
        """What the reload settings take, without changing anything."""
        with self.lock:
            i, _, found = self._read(data.get("model"))
        if found is None:
            return {"reload": False}
        key, new = self._wanted(found, data.get("load") or {})
        if self.machine is None:
            self.machine = read_machine(self.engine_bin)
        self.machine.refresh()
        machine = self.machine
        svc = self.router.services[i]
        if svc.loaded():                                 # what it holds now is free for the reload
            held = plan.memory(key, plan.decided(found[1], machine), machine).ram_total - plan.RESERVE
            machine = replace(machine, free_ram=min(machine.free_ram + held, machine.ram))
        now = plan.memory(key, plan.decided(new, machine), machine)
        card = plan.main_card(new.shared, machine)
        return {"reload": self._load_values(key, new) != self._load_values(*found) and svc.loaded(), "ram": now.ram, "vram": now.vram,
                "status": now.status, "notes": now.notes, "machine_ram": machine.ram, "free_ram": machine.free_ram,
                "card_vram": card.vram if card else 0}

    def open(self, data: dict) -> dict:
        """POST /v1/settings/open: goes over to `config`, a file beside the present one, or reads the present one again."""
        with self.lock:
            if self.turn is not None and self.turn.state == "waiting":
                raise ModelBusy("a reload is under way; try again when it has finished")
            name = data.get("config")
            if name not in [Path(f).name for f in plan.known_configs(self.config.parent)]:
                raise ValueError(f"{name}: not a config file in {self.config.parent}")
            if any(svc.loading for svc in self.router.services):
                raise ModelBusy("the model is loading; try again when it is ready")
            config = self.config.with_name(name)
            models = self._parse(config)
            try:
                services = self.server.make_services(models)
            except SystemExit as e:
                raise ValueError(getattr(e, "why", None) or str(e)) from None
            shown = self.router.shown()
            loaded, first = shown.loaded(), next((s for s in services if s.model == shown.model), services[0])
            before = (self.router.services, self.config, self.models, self.backed_up)
            print(f"[server] config: {config}", flush=True)
            turn = self.turn = self.router.switch(services, first, lambda: self._install(services, config, models, False),
                                                  lambda: self._install(*before))
        if not loaded:
            self.router.wait(turn, 60)
        return {"status": "reload" if loaded else "applied"}

    def _install(self, services: list, config: Path, models: list[tuple], backed_up: bool) -> None:
        with self.lock:
            self.router.install(services)
            self.config, self.models, self.backed_up = config, list(models), backed_up

    def change(self, data: dict) -> dict:
        """POST /v1/settings: writes the config file, applies what a running model takes and reloads it for the rest."""
        with self.lock:
            if self.turn is not None and self.turn.state == "waiting":
                raise ModelBusy("a reload is under way; try again when it has finished")
            i, raw, found = self._read(data.get("model"))
            old_text, new = self.config.read_text(encoding="utf-8"), raw
            load, live = data.get("load") or {}, data.get("live") or {}
            if load and found is None:
                raise ValueError("this model's engine settings are not known here: change the config file")
            if load and self._load_values(*(wanted := self._wanted(found, load))) != self._load_values(*found):
                new = self._put_load(raw, i, found[1], wanted[1])
            else:
                new = json.loads(json.dumps(raw))
            self._put_live(new, i, live)
            if new == raw:
                return {"status": "unchanged"}
            models = self._parsed(new)
            reload = [k for k, (_, cfg) in enumerate(models) if self._differs(k, cfg)]
            if any(self.router.services[k].loading for k in reload):
                raise ModelBusy("the model is loading; try again when it is ready")
            self._write(plan.text_of(new))
            before = list(self.models)
            for k, (a, cfg) in enumerate(models):
                self._set_live(k, a, cfg)
            print(f"[server] settings changed: {self.config}", flush=True)
            waits = False
            for k in reload:
                if self.router.services[k].loaded():
                    waits = True
                    self.turn = self.router.reload(self.router.services[k], lambda k=k: self._set_engine(k, models[k][1]),
                                                   lambda: self._undo(old_text, before, reload))
                else:
                    self._set_engine(k, models[k][1])
            return {"status": "reload" if waits else "applied"}

    @staticmethod
    def _put_load(raw: dict, i: int, old: plan.Setup, new: plan.Setup) -> dict:
        """The config with what differs between the two setups; the rest of the file stays as it is written."""
        out = json.loads(json.dumps(raw))
        was, now = plan.make_config(old, raw), plan.make_config(new, raw)
        for block, a, b in ((out.setdefault("engine", {}), was.get("engine", {}), now.get("engine", {})),
                            (out["models"][i], was["models"][i], now["models"][i])):
            a, b = ({config_name(k): v for k, v in x.items()} for x in (a, b))
            names = {k for k in {*a, *b} if a.get(k) != b.get(k)}
            if names & set(SLOTS):                       # they only mean something together
                names |= set(SLOTS)
            plan.put(block, {k: b.get(k) for k in names})
        return {k: v for k, v in out.items() if v != {}}

    def _put_live(self, raw: dict, i: int, live: dict) -> None:
        for name, value in live.items():
            if name not in LIVE:
                raise ValueError(f"{name}: not a setting")
            if value is not None and (isinstance(value, bool) or not isinstance(value, (int, float))):
                raise ValueError(f"{name}: a number is needed")
            if name in SHARED:
                for entry in raw["models"]:
                    plan.put(entry, {name: None})
                plan.put(raw.setdefault("engine", {}), {name: value or None})
            else:
                plan.put(raw["models"][i], {name: value})

    def _parsed(self, raw: dict) -> list[tuple]:
        """Each model's options and checked model for a config not written yet, by the start's own checks."""
        trial = self.config.with_name(f"{self.config.name}.new")
        try:
            trial.write_text(plan.text_of(raw), encoding="utf-8")
            return self._parse(trial)
        finally:
            trial.unlink(missing_ok=True)

    def _parse(self, config: Path) -> list[tuple]:
        try:
            return self.server.read_models(self.parser, [*self.argv, "--config", str(config)], self.known)
        except SystemExit as e:
            raise ValueError(getattr(e, "why", None) or str(e)) from None

    def _write(self, text: str) -> None:
        if not self.backed_up:                           # the file as it was before this server's first change
            shutil.copy2(self.config, plan.backup_path(self.config))
            self.backed_up = True
        trial = self.config.with_name(f"{self.config.name}.new")
        trial.write_text(text, encoding="utf-8")
        os.replace(trial, self.config)

    def _differs(self, k: int, cfg: dict) -> bool:
        """Whether the engine has to start again for it."""
        engine = self.router.services[k].engine
        return hasattr(engine, "spawn") and (engine.spawn[1] != self.server.spawn_args(cfg, self.known)
                                             or cfg.get("vision") != self.models[k][1].get("vision"))

    def _set_live(self, k: int, a, cfg: dict) -> None:
        svc = self.router.services[k]
        self.server.set_options(svc, a)
        svc.sampling_defaults = self.server.model_sampling(a, cfg)
        self.models[k] = (a, {**cfg, "vision": self.models[k][1].get("vision")})   # the encoder's with the engine's

    def _set_engine(self, k: int, cfg: dict) -> None:
        """What the stopped engine starts with next."""
        svc = self.router.services[k]
        a, now = self.models[k]
        args = self.server.spawn_args(cfg, self.known)
        svc.engine.spawn = (cfg["engine_bin"], args, svc.engine.spawn[2], cfg.get("log"), child_env(cfg))
        svc.engine.max_context = int(flag_value(args, "--max-context") or 0)
        if cfg.get("vision") != now.get("vision"):
            old, svc.vision = svc.vision, self.server.make_vision(a, cfg, svc.engine, start=False)
            if old is not None:
                old.close()
        self.models[k] = (a, cfg)

    def _undo(self, text: str, before: list[tuple], reloaded: list[int]) -> None:
        """The settings from before a change whose reload failed."""
        self._write(text)
        for k, (a, cfg) in enumerate(before):
            if k in reloaded:
                self._set_engine(k, cfg)
            self._set_live(k, a, cfg)
