#!/usr/bin/env python3
"""Packs a built tree into the release archive: qwada-<tag>-<platform>.tar.gz (linux-*) or .zip (windows-*).

Run from a tree that has been built (the executables are in bin/). The archive holds one top-level directory with the
executables, server, model tools, configs, expert profiles, bench fixtures, requirements, licences and docs.
Install the runtimes and download model weights separately.

    python tools/package_release.py --tag v0.7.0 --platform linux-x64 [--root DIR] [--out DIR]

Prints the archive's path.
"""
from __future__ import annotations

import argparse
import re
import sys
import tarfile
import zipfile
from pathlib import Path

EXECUTABLES = ("qwada", "qwada-bench", "qwada-probe", "qwada-vision")
FILES = (
    "requirements.txt", "LICENSE", "THIRD_PARTY_LICENSES", "README.md", "README.zh-CN.md",
    "CONTRIBUTING.md", "CONTRIBUTING.zh-CN.md", "qwada_config.json", "example_tuned_qwada_config.json",
    "tools/tokenizer.py", "tools/model_file.py", "tools/gguf_reader.py", "tools/ggufq.py",
    "tools/check_benchmarks.py", "include/qwada/core/model_format.hpp", "src/program/serve/README.md",
)
TREES = ("serve", "tools/convert", "tools/migrations", "data/profiles", "data/bench", "data/draft-vocab", "docs", "assets")
SKIP_DIRS = {"__pycache__", "tests"}


def members(root: Path, windows: bool) -> list[tuple[Path, str, bool]]:
    """(source, archive path inside the top directory, executable) for every file, in a fixed order."""
    out: list[tuple[Path, str, bool]] = []
    for name in EXECUTABLES:
        rel = f"bin/{name}{'.exe' if windows else ''}"
        if not (root / rel).is_file():
            sys.exit(f"package_release: {root / rel} is missing; build first")
        out.append((root / rel, rel, True))
    rel = f"bin/qwada-tokenizer{'.dll' if windows else '.so'}"
    if not (root / rel).is_file():
        sys.exit(f"package_release: {root / rel} is missing; build first")
    out.append((root / rel, rel, True))
    for rel in FILES:
        if not (root / rel).is_file():
            sys.exit(f"package_release: {root / rel} is missing")
        out.append((root / rel, rel, False))
    for tree in TREES:
        base = root / tree
        if not base.is_dir():
            sys.exit(f"package_release: {base} is missing")
        for p in sorted(base.rglob("*")):
            rel_parts = p.relative_to(root).parts
            if not p.is_file() or p.suffix == ".pyc" or p.match("test_*.py"):
                continue
            # the skip list applies below the tree's own directory, not to the tree itself
            if any(part in SKIP_DIRS for part in p.relative_to(base).parts[:-1]):
                continue
            out.append((p, "/".join(rel_parts), False))
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--tag", required=True, help="the release tag, v<major>.<minor>.<patch>")
    ap.add_argument("--platform", required=True, choices=("linux-x64", "windows-x64"))
    ap.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1], help="the built tree")
    ap.add_argument("--out", type=Path, default=Path("dist"))
    a = ap.parse_args()
    if not re.fullmatch(r"v\d+\.\d+\.\d+(-[0-9A-Za-z.]+)?", a.tag):
        sys.exit(f"package_release: expected a tag such as v0.7.0, got {a.tag!r}")
    cmake_text = (a.root / "CMakeLists.txt").read_text(encoding="utf-8")
    version = re.search(r"project\(qwada VERSION (\S+)", cmake_text)
    if not version or a.tag[1:].split("-")[0] != version.group(1):
        sys.exit(f"package_release: tag {a.tag} does not match the CMakeLists version {version and version.group(1)}")
    windows = a.platform.startswith("windows")
    top = f"qwada-{a.tag}-{a.platform}"
    a.out.mkdir(parents=True, exist_ok=True)
    path = a.out / (top + (".zip" if windows else ".tar.gz"))
    files = members(a.root.resolve(), windows)
    if windows:
        with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
            for src, rel, _ in files:
                z.write(src, f"{top}/{rel}")
    else:
        with tarfile.open(path, "w:gz") as t:
            for src, rel, exe in files:
                info = t.gettarinfo(str(src), f"{top}/{rel}")
                info.uid = info.gid = 0
                info.uname = info.gname = "root"
                info.mode = 0o755 if exe else 0o644
                with open(src, "rb") as f:
                    t.addfile(info, f)
    print(path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
