"""qwada speedtest: how fast the models of a config file read prompts and write replies on this PC.

For each model and each number of requests at once it starts the server with the config's settings, sends prompts from the
shortest to the longest and prints the speeds a client sees. Settings change only where a test needs it, such as the number of
slots; the plan names them. The results stay on this PC, with the config as it was; the web UI's Speed test page shows them too."""
from __future__ import annotations

import argparse
import os
import re
import sys
import threading
import time
from pathlib import Path

import psutil

from serve.config import CONFIG_VERSION, read_config
from serve.speedtest import plan, run, store, texts

UNITS = {"k": 1 << 10, "m": 1 << 20}


def tokens(text: str) -> int:
    found = re.fullmatch(r"(\d+)([kKmM]?)", text)
    if not found:
        raise argparse.ArgumentTypeError(f"{text!r}: a number of tokens, such as 4096, 64K or 1M")
    return int(found[1]) * UNITS.get(found[2].lower(), 1)


def parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="qwada speedtest", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
                                 allow_abbrev=False)
    ap.add_argument("--engine-bin", required=True, help=argparse.SUPPRESS)       # both set by `qwada speedtest`
    ap.add_argument("--base", type=Path, default=Path.cwd(), help=argparse.SUPPRESS)
    ap.add_argument("--config", type=Path, metavar="FILE", help="the config file whose models are tested")
    ap.add_argument("--model", action="append", metavar="ALIAS[=LONGEST]", help="a model of the config and its longest prompt, such as "
                    "qwen4-35b-a3b=1M (repeatable; default: every model)")
    ap.add_argument("--slots", default="1,4", metavar="N,...", help="requests at once, 1 to 8 (default 1,4)")
    ap.add_argument("--from", dest="shortest", type=tokens, default=plan.LENGTHS[0], metavar="TOKENS", help="the shortest prompt (default 1K)")
    ap.add_argument("--to", dest="longest", type=tokens, default=65536, metavar="TOKENS",
                    help="the longest prompt of models given without one (default 64K); the steps are 1K, 4K, 16K, 64K, 256K, 1M")
    ap.add_argument("--text", default="prose", metavar="KIND,...", help=f"what the prompts hold: {', '.join(texts.KINDS)} (default prose)")
    ap.add_argument("--text-file", type=Path, metavar="FILE", help="the text of the kind own")
    ap.add_argument("--repeat", type=int, metavar="N", help="measurements of each (default 3, 2 at 256K, 1 at 1M)")
    ap.add_argument("--ram-gib", type=float, metavar="N", help="the RAM the test may take (default: what is free, but for --keep-free-gib)")
    ap.add_argument("--keep-free-gib", type=float, default=plan.KEEP_FREE, metavar="N", help="RAM left to the system (default 4)")
    ap.add_argument("--dry-run", action="store_true", help="print the plan and stop")
    ap.add_argument("--download", action="store_true", help="download the Wikipedia text for prose without asking (4.7 MB)")
    ap.add_argument("--continue", dest="again", metavar="ID", help="go on with a stopped test")
    ap.add_argument("--list", action="store_true", help="the tests kept on this PC")
    ap.add_argument("--show", metavar="ID", help="the results of a test")
    ap.add_argument("--serve-run", dest="child", metavar="ID", help=argparse.SUPPRESS)       # for the web UI; ends with its input
    return ap


def say(text: str) -> None:
    print(text, flush=True)


def lasting(seconds: float) -> str:
    minutes = max(1, round(seconds / 60))
    return f"{minutes} min" if minutes < 90 else f"{minutes / 60:.1f} h"


def show_plan(view: dict) -> None:
    say(f"{view['free']:.0f} GiB of RAM free, up to {view['limit']:.0f} for the test. About {lasting(view['seconds'])}.")
    for c in view["combos"]:
        for load in c["loads"]:
            need = "RAM need not known" if load["need"] is None else f"{load['need']:.0f} GiB of RAM, {'enough' if load['status'] == 'ok' else 'TIGHT: close other programs'}"
            say(f"  {c['alias']}, {c['slots']} at once, {', '.join(run.size(n) for n in load['lengths'])}: {need}")
            changed = ", ".join(f"{k} {'off' if v is None else str(v).lower() if isinstance(v, bool) else v}" for k, v in load["change"].items())
            if changed:
                say(f"      changed for this: {changed}")
            for note in load["notes"]:
                say(f"      {note}")
        if c["left_out"]:
            say(f"  {c['alias']}, {c['slots']} at once: TOO LITTLE RAM for " + ", ".join(f"{run.size(x['n'])} ({x['need']:.0f} GiB)" for x in c["left_out"])
                + "; left out")


def show_results(found: dict) -> None:
    where = found["machine"] or {}
    dram, gpu = where.get("dram"), [x["gpu"] for x in found["loads"] if x["gpu"]]
    say(f"\n{found['id']}  {found['state']}  {found['config']['name']}  {where.get('gpu') or 'GPU'} at {where.get('power_limit') or '?'} W, "
        f"{where.get('cpu') or 'CPU'}" + (f", {dram['name']}" if dram else ""))
    if gpu:
        say(f"under load: GPU {max(g['core_mhz'] for g in gpu):,.0f} MHz, VRAM {max(g['memory_mhz'] for g in gpu):,.0f} MHz")
    say("Tokens for each request, tokens per second of all together, times from sending until all have their first token or whole reply")
    say(f"{'':24}{'parallel':>9}  {'':8}{'prompt':>8}{'reply':>7}{'read':>9}{'write':>8}{'first':>14}{'reply':>14}{'follow-up:':>14}")
    say(f"{'model':24}{'requests':>9}  {'text':8}{'tokens':>8}{'tokens':>7}{'tok/s':>9}{'tok/s':>8}{'token':>14}{'done':>14}{'first token':>14}")
    for r in run.summary(found):
        write = "-" if r["decode"] is None else f"{r['decode']:,.0f}"
        reply = "-" if r["reply"] is None else f"{r['reply']:,.0f}"
        say(f"{r['alias'][:23]:24}{r['slots']:>9}  {r['text']:8}{run.size(r['n']):>8}{reply:>7}{r['prefill']:>9,.0f}{write:>8}"
            f"{run.clock(r['first']):>14}{run.clock(r['last']):>14}{run.clock(r['next']):>14}")
    for p in found["problems"]:
        say(f"! {p['text']}")


def engine_runs(engine: str) -> bool:
    name = Path(engine).stem.lower()
    for p in psutil.process_iter(["name", "cmdline"]):
        if Path(p.info["name"] or "").stem.lower() == name and "--serve" in (p.info["cmdline"] or []):
            return True
    return False


def follow(runner: run.Runner) -> str:
    """Runs it so that Ctrl+C ends it the clean way."""
    out: list = []

    def work():
        try:
            out.append(runner.execute())
        except Exception as e:  # noqa: BLE001 - told below
            out.append(e)
    worker = threading.Thread(target=work)
    worker.start()
    while worker.is_alive():
        try:
            worker.join(.5)
        except KeyboardInterrupt:
            say("Stopping. The finished measurements are kept.")
            runner.stop()
    if isinstance(out[0], Exception):
        raise out[0]
    return out[0]


def child(run_id: str, engine: str) -> int:
    """A run prepared by the web UI's server; it ends when that closes our input."""
    runner = run.Runner(store.load(run_id), engine, say)

    def watch():
        while os.read(sys.stdin.fileno(), 64):         # not sys.stdin: its lock would break the program's end
            pass
        runner.stop()
    threading.Thread(target=watch, daemon=True).start()
    return 0 if runner.execute() == "done" else 1


def asked(a: argparse.Namespace, raw: dict) -> plan.Ask:
    have = {plan.alias_of(e): plan.longest(raw, e) for e in raw["models"]}
    models = {}
    for text in a.model or have:
        alias, _, top = text.partition("=")
        if alias not in have:
            raise ValueError(f"{alias}: not a model of this config ({', '.join(have)})")
        models[alias] = tokens(top) if top else min(a.longest, have[alias])
    try:
        slots = [int(x) for x in a.slots.split(",")]
    except ValueError:
        raise ValueError("--slots: whole numbers, such as 1,4,8") from None
    kinds = a.text.split(",")
    if a.text_file:
        kinds = kinds if "own" in kinds else ["own"] if a.text == "prose" else [*kinds, "own"]
    own = texts.keep_own(a.text_file.name, (a.base / a.text_file).read_text("utf-8", "replace")) if a.text_file else None
    return plan.Ask.read({"models": models, "slots": slots, "texts": kinds, "shortest": a.shortest, "repeat": a.repeat, "ram_gib": a.ram_gib,
                          "keep_free_gib": a.keep_free_gib, "own": own}, raw)


def main(argv: list[str] | None = None) -> int:
    ap = parser()
    a = ap.parse_args(argv)
    try:
        if a.child:
            return child(a.child, a.engine_bin)
        if a.list:
            for r in store.runs():
                say(f"{r['id']}  {r['state']:8} {r['config']['name']:32} {', '.join(r['ask']['models'])}; {', '.join(map(str, r['ask']['slots']))} at once")
            return 0
        if a.show:
            show_results(store.load(a.show))
            return 0
        if a.again:
            found = store.load(a.again)
            if found["state"] in store.ACTIVE:
                raise ValueError(f"{a.again} is running")
            raw, ask = found["config"]["raw"], plan.Ask.read(found["ask"], found["config"]["raw"])
        else:
            if a.config is None:
                ap.error(f"--config FILE is needed (version {CONFIG_VERSION}; qwada setup writes one)")
            file = (a.base / a.config).resolve()
            raw, found = read_config(str(file)), None
            ask = asked(a, raw)
        view = plan.view(raw, ask, run.free_ram(), plan.earlier(store.runs(plan.EARLIER)))
        show_plan(view)
        if a.dry_run:
            return 0
        if engine_runs(a.engine_bin):
            raise ValueError("a QwAda engine is running: stop its server first, or start the test on its Speed test page")
        if view["wiki"]:
            if not a.download:
                if not sys.stdin.isatty():
                    raise ValueError("prose needs the Wikipedia text: --download gets it (4.7 MB)")
                if input("Prose needs a text of Wikipedia articles (WikiText-2, 4.7 MB, CC BY-SA, from Hugging Face). Download it? [y/N] ").strip().lower() not in ("y", "yes"):
                    return 1
            texts.download()
        if found is None:
            found = run.new(raw, file, ask)
        say(f"\nSpeed test {found['id']}. Ctrl+C stops it; --continue {found['id']} goes on.")
        began = time.time()
        state = follow(run.Runner(found, a.engine_bin, say))
        show_results(found)
        say(f"\n{state} after {lasting(time.time() - began)}, kept in {store.folder(found['id'])}")
        return 0 if state == "done" else 1
    except (ValueError, OSError, RuntimeError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
