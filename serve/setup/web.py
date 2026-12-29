"""The setup page's server: this machine only, for as long as the setup runs."""
from __future__ import annotations

import hmac
import json
import os
import secrets
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import psutil

from serve import ROOT
from serve.setup import plan, steps
from serve.setup.catalog import MODELS, find_drafter
from serve.setup.machine import free_disk, read_machine

WEB = ROOT / "serve" / "web"
TYPES = {".css": "text/css; charset=utf-8", ".js": "text/javascript; charset=utf-8", ".svg": "image/svg+xml", ".woff2": "font/woff2"}
MAX_BODY = 1 << 20


def evaluate(setup: plan.Setup, machine) -> dict:
    """Everything the page shows for the settings: what they take, the choices made, the config and the command."""
    errors = plan.check(setup)
    if errors:
        return {"errors": errors}
    try:
        raw = plan.load(setup.config)
    except ValueError as e:
        return {"errors": [f"{setup.config}: {e}"]}
    done = plan.decided(setup, machine)
    todo, size = steps.missing(done)
    models = {}
    for key in done.models:
        m, mem = MODELS[key], plan.memory(key, done, machine)
        pack = plan.pack_of(m, done)
        models[key] = {"ram": mem.ram, "ram_total": mem.ram_total, "vram": mem.vram, "status": mem.status, "notes": mem.notes,
                       "pack": str(pack) if pack else None,
                       "drafters": {d.key: find_drafter(d, done.models_dir) is not None for d in m.drafters}}
    free = free_disk(done.models_dir)
    return {"errors": [], "warnings": plan.warnings(done, machine, size, free), "chosen": plan.as_json(done), "models": models,
            "packs": {k: plan.pack_of(m, done) is not None for k, m in MODELS.items()}, "free_ram": machine.free_ram,
            "todo": [s.title for s in todo], "disk_need": size, "disk_free": free, "exists": raw is not None,
            "config_text": plan.text_of(plan.make_config(done, raw))}


class Page:
    """The state behind the page: one machine, one engine binary, at most one job."""

    def __init__(self, engine: str, base: Path, setup: plan.Setup):
        self.engine, self.base, self.setup = engine, base, setup
        self.machine = read_machine(engine)
        self.job: steps.Job | None = None
        self.token = secrets.token_urlsafe(18)

    def refreshed(self):
        """The machine with the RAM free now."""
        self.machine.refresh()
        return self.machine

    def start(self) -> dict:
        m = self.refreshed()
        return {"machine": {"ram": m.ram, "free_ram": m.free_ram, "windows": m.windows, "problem": m.problem,
                            "cards": [{"index": c.index, "name": c.name, "vram": c.vram} for c in m.cards]},
                "models": [plan.facts(x) for x in MODELS.values()],
                "configs": plan.known_configs(self.setup.config.parent), "setup": plan.as_json(self.setup), "job": self.job is not None}

    def open(self, data: dict) -> dict:
        """The settings of another config file."""
        config = self.path(data["config"])
        self.setup = plan.read_setup(config, self.path(data["models_dir"]), plan.load(config))
        return self.start()

    def files(self, data: dict) -> dict:
        """A folder's subfolders and config files, for the page's file dialog; the drives too at the top."""
        folder = self.path(data["folder"])
        while not folder.is_dir() and folder != folder.parent:
            folder = folder.parent
        found = []
        with os.scandir(folder) as entries:
            for e in entries:
                try:
                    if e.is_dir() and not e.name.startswith((".", "$")):
                        found.append(e.name)
                except OSError:                          # no access
                    pass
        top = folder == folder.parent
        return {"folder": str(folder), "parent": None if top else str(folder.parent), "folders": sorted(found, key=str.casefold),
                "drives": [p.mountpoint for p in psutil.disk_partitions()] if top and self.machine.windows else [],
                "configs": [Path(c).name for c in plan.known_configs(folder)]}

    def path(self, text: str) -> Path:
        if not str(text).strip():
            raise ValueError("give a file name")
        return Path(os.path.abspath(self.base / os.path.expanduser(str(text).strip())))

    def parse(self, data: dict) -> plan.Setup:
        return plan.from_json({**data, "config": self.path(data["config"]), "models_dir": self.path(data["models_dir"])})

    def run(self, data: dict) -> dict:
        """Writes the config, then starts what was asked for: the downloads, the tuner."""
        if self.job is not None and self.job.state == "running":
            raise ValueError("a run is in progress")
        setup, machine = self.parse(data["setup"]), self.refreshed()
        errors = plan.check(setup)
        if errors:
            raise ValueError(errors[0])
        done = plan.decided(setup, machine)
        backup = plan.write_config(done.config, plan.make_config(done, plan.load(done.config)))
        self.setup = done
        parts = []
        if data.get("download"):
            parts.append(lambda: steps.missing(done)[0])
        if data.get("tune"):
            parts.append(lambda: steps.tuning(done, self.engine))
        self.job = steps.Job(parts) if parts else None
        return {"config": str(done.config), "backup": str(backup) if backup else None,
                "command": plan.serve_command(done, self.engine, self.base), "job": bool(parts),
                "missing": [] if data.get("download") else [s.title for s in steps.missing(done)[0]]}


def handler(page: Page):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *args):
            pass

        def send(self, code: int, body: bytes, kind: str) -> None:
            self.send_response(code)
            for name, value in (("Content-Type", kind), ("Content-Length", str(len(body))), ("Cache-Control", "no-store"),
                                ("X-Frame-Options", "DENY"), ("Referrer-Policy", "no-referrer")):
                self.send_header(name, value)
            self.end_headers()
            self.wfile.write(body)

        def json(self, code: int, value) -> None:
            self.send(code, json.dumps(value).encode(), "application/json")

        def allowed(self) -> bool:
            """Only the page this run opened: other sites and programs do not know its token."""
            return hmac.compare_digest(self.headers.get("X-Setup-Token", ""), page.token)

        def do_GET(self):
            path = self.path.split("?")[0]
            if path == "/":
                return self.send(200, (WEB / "setup.html").read_bytes(), "text/html; charset=utf-8")
            if path == "/api/job" and self.allowed():
                return self.json(200, page.job.status() if page.job else {"state": "none"})
            if path == "/api/start" and self.allowed():
                return self.json(200, page.start())
            name = path.removeprefix("/web/").removeprefix("/")
            folder = WEB / "fonts" if name.startswith("fonts/") else WEB
            name = name.removeprefix("fonts/")
            file = folder / name
            if "/" in name or "\\" in name or file.suffix not in TYPES or not file.is_file():
                return self.json(404, {"error": "not found"})
            self.send(200, file.read_bytes(), TYPES[file.suffix])

        def do_POST(self):
            size = int(self.headers.get("Content-Length") or 0)
            body = self.rfile.read(min(size, MAX_BODY))
            if not self.allowed():
                return self.json(403, {"error": "open the address the terminal shows"})
            try:
                data = json.loads(body or b"{}")
                if self.path == "/api/plan":
                    return self.json(200, evaluate(page.parse(data), page.refreshed()))
                if self.path == "/api/open":
                    return self.json(200, page.open(data))
                if self.path == "/api/files":
                    return self.json(200, page.files(data))
                if self.path == "/api/run":
                    return self.json(200, page.run(data))
                if self.path == "/api/stop":
                    if page.job:
                        page.job.stop()
                    return self.json(200, {})
                self.json(404, {"error": "not found"})
            except (ValueError, KeyError, TypeError, OSError) as e:
                self.json(400, {"error": str(e) or "not understood"})

    return Handler


def serve_page(engine: str, base: Path, setup: plan.Setup, port: int, browser: bool) -> None:
    page = Page(engine, base, setup)
    server = ThreadingHTTPServer(("127.0.0.1", port), handler(page))
    server.daemon_threads = True
    url = f"http://127.0.0.1:{server.server_address[1]}/#{page.token}"
    print(f"QwAda setup: {url}\nCtrl+C ends it.", flush=True)
    if browser:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        if page.job:
            page.job.stop()
