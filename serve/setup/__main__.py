"""qwada setup: a page in the browser that fits QwAda to this machine, or the same from the command line.

Without settings it opens the page. With any of them it works in this terminal: it prints what the settings take, writes the
config file and shows the command that serves it. An existing file keeps its other settings, and a copy of it stays beside it."""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

from serve import ROOT
from serve.setup import plan, steps
from serve.setup.catalog import MODELS
from serve.setup.machine import free_disk, read_machine


def parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="qwada setup", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
                                 allow_abbrev=False)
    ap.add_argument("--engine-bin", required=True, help=argparse.SUPPRESS)       # both set by `qwada setup`
    ap.add_argument("--base", type=Path, default=Path.cwd(), help=argparse.SUPPRESS)
    ap.add_argument("--config", type=Path, metavar="FILE", help="the config file to write or change (default qwada_local.json)")
    ap.add_argument("--models-dir", type=Path, metavar="DIR", help="where the models are (default models in QwAda's folder)")
    page = ap.add_argument_group("the page")
    page.add_argument("--page-port", type=int, default=0, metavar="N", help="the page's port (default: any free one)")
    page.add_argument("--no-browser", action="store_true", help="print the page's address without opening it")
    m = ap.add_argument_group("models, each setting for every --model given")
    m.add_argument("--model", action="append", choices=list(MODELS), help="a model to serve (repeatable)")
    m.add_argument("--slots", type=int, metavar="N", help="requests served at once, 1 to 8 (default 4)")
    m.add_argument("--context", type=int, metavar="TOKENS", help="tokens each slot can hold (default 131072)")
    m.add_argument("--image-tokens", type=int, metavar="N", help="most tokens of one image, 0: no images (default 4096)")
    m.add_argument("--video-tokens", type=int, metavar="N", help="most tokens of one video (default 64000)")
    m.add_argument("--table", choices=["ram", "ssd"], help="where the Qwen models' n-gram table is read from (default: RAM when it fits)")
    m.add_argument("--kv-ram-mib", type=int, metavar="N", help="RAM for conversations that leave the card (default: two full slots)")
    m.add_argument("--kv", help="K/V format (default int8, on Mistral fp8)")
    m.add_argument("--drafter", choices=["pack", "dflash2"], help="Qwen4's drafter (default dflash2 with the table in RAM)")
    s = ap.add_argument_group("shared settings")
    s.add_argument("--gpu", help="the cards, as nvidia-smi numbers them, or auto (default 0)")
    s.add_argument("--vram-reserve-mib", type=int, metavar="N", help="VRAM left to other programs (default: the engine's 700)")
    s.add_argument("--exclusive-cuda", action=argparse.BooleanOptionalAction, default=None,
                   help="Windows: hide the card from CUDA programs started later. " + plan.PAGING)
    s.add_argument("--cache-ram-mib", type=int, metavar="N", help="RAM for idle conversations (default: up to 8192 of what is free)")
    s.add_argument("--cache-disk-mib", type=int, metavar="N", help="disk space for idle conversations (default 24576)")
    s.add_argument("--idle-sleep", type=int, metavar="SECONDS", help="free VRAM after this long without requests (0: never)")
    s.add_argument("--idle-unload", type=int, metavar="SECONDS", help="unload the model after this long without requests (0: never)")
    s.add_argument("--host", help="the address to listen on (default 127.0.0.1, this PC only)")
    s.add_argument("--port", type=int, help="the server's port (default 8080)")
    s.add_argument("--allowed-host", action="append", metavar="NAME", help="another name clients reach the server by (repeatable)")
    d = ap.add_argument_group("then")
    d.add_argument("--download", action="store_true", help="download the models that are not there")
    d.add_argument("--tune", action="store_true", help="measure faster settings and put them into the config, about 10 minutes a model")
    d.add_argument("--dry-run", action="store_true", help="print the plan and the config, change nothing")
    return ap


MODEL_FLAGS = {"slots": "slots", "context": "context", "image_tokens": "image_tokens", "video_tokens": "video_tokens", "kv": "kv",
               "kv_ram_mib": "kv_ram_mib",
               "drafter": "drafter"}
SHARED_FLAGS = {"gpu": "gpu", "vram_reserve_mib": "vram_reserve_mib", "exclusive_cuda": "exclusive_cuda",
                "cache_ram_mib": "cache_ram_mib", "cache_disk_mib": "cache_disk_mib", "idle_sleep": "idle_sleep",
                "idle_unload": "idle_unload", "host": "host", "port": "port", "allowed_host": "allowed_hosts"}


def in_terminal(a: argparse.Namespace) -> bool:
    given = [*MODEL_FLAGS, *SHARED_FLAGS, "model", "table"]
    return any(getattr(a, n) is not None for n in given) or a.download or a.tune or a.dry_run


def apply_flags(setup: plan.Setup, a: argparse.Namespace) -> None:
    """The command line's settings over the file's or the defaults."""
    if a.model:
        setup.models = {k: setup.models.get(k) or plan.model_defaults(MODELS[k]) for k in MODELS if k in a.model}
    for key, s in setup.models.items():
        m = MODELS[key]
        for flag, name in MODEL_FLAGS.items():
            value = getattr(a, flag)
            if value is not None and not (flag == "drafter" and value != "pack" and value not in [d.key for d in m.drafters]):
                setattr(s, name, value)
        if a.table and m.table:
            s.table_in_ram = a.table == "ram"
    for flag, name in SHARED_FLAGS.items():
        if getattr(a, flag) is not None:
            setattr(setup.shared, name, getattr(a, flag))


def show(setup: plan.Setup, machine, size: int) -> None:
    for key in setup.models:
        mem = plan.memory(key, setup, machine)
        print(f"\n{MODELS[key].title}: {mem.ram_total:.0f} GiB of RAM needed, {machine.free_ram:.0f} of {machine.ram:.0f} GiB free")
        for kind, uses in (("RAM", mem.ram), ("VRAM", mem.vram)):
            if uses:
                print(f"  {kind:5s}" + ", ".join(f"{name} {gib:.1f}" for name, gib in uses))
        for note in mem.notes:
            print(f"  {'' if mem.status == 'ok' else '! '}{note}")
    for text in plan.warnings(setup, machine, size, free_disk(setup.models_dir)):
        print(f"\n! {text}")


def main(argv: list[str] | None = None) -> int:
    ap = parser()
    a = ap.parse_args(argv)
    a.engine_bin = os.path.abspath(a.engine_bin)
    config = Path(os.path.abspath(a.base / (a.config or ROOT / "qwada_local.json")))
    models_dir = Path(os.path.abspath(a.base / (a.models_dir or ROOT / "models")))
    try:
        raw = plan.load(config)
        setup = plan.read_setup(config, models_dir, raw)
        if not in_terminal(a):
            from serve.setup.web import serve_page
            serve_page(a.engine_bin, a.base, setup, a.page_port, not a.no_browser)
            return 0
        apply_flags(setup, a)
        errors = plan.check(setup)
        if errors:
            ap.error(" ".join(errors) + ("" if setup.models else f" --model {' or '.join(MODELS)}"))
        machine = read_machine(a.engine_bin)
        setup = plan.decided(setup, machine)
        todo, size = steps.missing(setup)
        show(setup, machine, size)
        new = plan.make_config(setup, raw)
        if a.dry_run:
            print(f"\n{config} would be:\n{plan.text_of(new)}", end="")
            return 0
        backup = plan.write_config(config, new)
        print(f"\nWrote {config}" + (f" (the old one is {backup.name})" if backup else ""))
        if a.download:
            steps.run_here(todo)
        elif todo:
            print("Not there yet, --download gets them: " + "; ".join(s.title for s in todo))
        if a.tune:
            steps.run_here(steps.tuning(setup, a.engine_bin))
        print(f"\nServe it with:\n  {plan.serve_command(setup, a.engine_bin, a.base)}")
        return 0
    except (ValueError, OSError, RuntimeError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        return 130


if __name__ == "__main__":
    sys.exit(main())
