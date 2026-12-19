"""Static checks for session attestations that generate and run Pester suites."""
import hashlib
import re
from pathlib import Path

from serve.api import review_ast
from serve.api.review_commands import PolicyError, require
from serve.api.review_drivers import _lines, _script_text
from serve.api.review_pester import committed, pester
from serve.api.review_powershell import _script, script_mutations
from serve.api.review_reports import _KINDS, _PROJECT

_TYPES = set("""int string string[] bool char regex math byte[] bitconverter text.encoding ordered
io.file pscustomobject io.compression.compressionmode security.cryptography.sha256""".split())
_STATIC = {"[regex]": {"matches", "escape"}, "[math]": {"min", "max"}, "[string]": {"join"},
           "[bitconverter]": {"tostring"}, "[text.encoding]": {"getencoding"},
           "[security.cryptography.sha256]": {"create"}}
_METHODS = set("""trim trimstart contains endswith startswith substring tostring toupper
computehash getbytes getstring split containskey indexof dispose toarray""".split())
_OPS = set("""not postfixplusplus plus minus and or join ieq ine ige igt ilt ilike inotlike imatch
inotmatch ireplace isplit ceq cne dotdot format""".split())
_GIT = {"rev-parse HEAD", "log -1 --format=%B", "show --stat --format= HEAD",
        "show HEAD:tests/tools/porting-verdicts.tsv", "status --porcelain"}
_CONSTRUCTORS = {"'System.Collections.Generic.List[object]'", "IO.MemoryStream", "IO.MemoryStream (, $seg)",
                 "IO.MemoryStream (, [byte[]]@($seg[2..($seg.Length - 1)]))",
                 "IO.Compression.DeflateStream ($ms, [IO.Compression.CompressionMode]::Decompress)"}
_BUFFERS = {"$z": "New-Object IO.Compression.DeflateStream($ms, [IO.Compression.CompressionMode]::Decompress)",
            "$o": "New-Object IO.MemoryStream", "$out": "New-Object 'System.Collections.Generic.List[object]'"}
_SPECIAL = set("repo sp plan suitescmd fmcmd paths names path old new tags tag h f d rf".split())


def _events(source, tree, covered, mode):
    """Keep generator-only language features out of the ordinary report grammar."""
    _lines(source)
    script_mutations(source)
    require(set(tree["kinds"]) <= _KINDS | _PROJECT | {"TryStatement", "CatchClause", "SubExpression"},
            "Unsupported PowerShell statement in attestation.")
    for line, event in zip(tree["locations"], tree["events"], strict=True):
        kind, *args = event
        key = args[0].lower()
        if line in covered:
            continue
        if kind == "var":
            ok = re.fullmatch(r"\w+|script:bad", key) and not key.startswith("ps") and key not in {
                "executioncontext", "myinvocation", "args", "input", "ofs", "outputencoding"}
        elif kind == "type":
            ok = key in _TYPES
        elif kind == "prop":
            ok = key in {"count", "length", "keys", "fullname", "hash", "lastwritetime", "name", "kind",
                         "bytes", "utf8", "decompress"} and (not args[1] or key in {"utf8", "decompress"})
        elif kind == "op":
            ok = key in _OPS and (key != "postfixplusplus" or args[1].lower() in {
                "$script:bad", "$fail", "$st", "$k"})
        elif kind == "call":
            method = args[1].lower()
            if args[2] and key == "[io.file]":
                require(method in {"readalltext", "readallbytes", "readalllines"} and len(args[3]) == 1,
                        f"Line {line}: unverified file operation.")
                yield line, "read", args[3][0]
                continue
            ok = (method in _STATIC.get(key, ()) if args[2] else method in _METHODS or
                  (method == "replace" and key.startswith("([bitconverter]::tostring(") and args[3] == ["'-'", "''"])
                  or mode == "folds" and ((key, method, args[3]) == ("$z", "copyto", ["$o"])
                                         or (key, method) == ("$out", "add")))
        elif kind == "function":
            ok = key in {"main": {"chk"}, "folds": {"streams", "foldhash"}, "check": set()}[mode]
        elif kind in {"param", "local"}:
            ok = key in {"main": {"name", "ok", "detail"}, "folds": {"sha", "path", "stream"},
                         "check": {"tags"}}[mode]
        elif kind == "set":
            ok = re.fullmatch(r"\$(?:\w+|script:bad|map\[\$k\]|rawdiff\[\$h\])", key)
            if mode == "folds" and key in _BUFFERS:
                ok = args[1] == "Equals" and args[2] == _BUFFERS[key]
            elif key[1:] in _SPECIAL:
                yield line, "set", args
                continue
        elif kind == "loop":
            ok = key not in _SPECIAL and not (mode == "folds" and "$" + key in _BUFFERS)
            if not ok:
                yield line, "loop", args
                continue
        elif kind == "cmd":
            name, op, words, pos = args
            require(name and name == words[0] and op == "Unknown", f"Line {line}: dynamic command invocation.")
            if name in {"ForEach-Object", "Where-Object"}:
                ok = len(words) == 2 and words[1].startswith("{") and words[1].endswith("}")
            elif name == "Write-Output" or name == "Chk" and mode == "main":
                ok = not any(w.startswith("-") for w in words[1:])
            else:
                yield line, "cmd", words
                continue
        else:
            ok = False
        require(ok, f"Line {line}: unsupported PowerShell {kind} construct.")


def _bindings(tree, root, pad, mode):
    names = {"sp": pad}
    if mode != "check":
        names["repo"] = root
    if mode == "main":
        names["plan"] = None
    bindings = {}
    for start, _, text in tree["top"]:
        match = re.fullmatch(r"\$(repo|sp|plan) = '([^'\r\n]+)'", text)
        if match:
            name, value = match.groups()
            require(name in names and name not in bindings and (not names[name] or Path(value) == names[name])
                    and not re.search(r"[*?\[\]]", value), f"Line {start}: unexpected script path binding.")
            bindings[name] = value
        elif not text.startswith("$ErrorActionPreference = 'Stop'"):
            break
    require(bindings.keys() == names.keys(), "Missing immutable project or session path.")
    return bindings


def _helper(source, root, pad, mode, tags, external):
    tree = review_ast.parse(source)
    bindings = _bindings(tree, root, pad, mode)
    seen = set()
    enumeration, old_path, prefix = [], None, None
    for line, kind, args in _events(source, tree, set(), mode):
        if kind == "set":
            left, op, value, top, *_ = args
            name = left[1:]
            ok = name in bindings and top and value == "'" + bindings[name] + "'"
            if mode == "check":
                ok = ok or name == "Tags" and value == "@($Tags[0] -split ',')"
                if name == "path":
                    match = re.fullmatch(r'"\$sp\\(cl\d+-rows-)\$Tag\.txt"', value)
                    ok = bool(match)
                    if match:
                        for tag in tags:
                            external(str(pad / (match[1] + tag + ".txt")), "result")
            elif name == "new":
                match = re.fullmatch(r"""@\(Get-ChildItem \$sp -Filter \('(cl\d+)-smoke-out-' \+ \$h \+ '-\*\.pdf'\)\) """
                                  r"""\+ @\(Get-ChildItem \$sp -Filter \('\1-fx-annot-' \+ \$h \+ '\.pdf'\)\)""", value)
                ok = bool(match)
                if ok:
                    prefix = match[1]
            elif name == "old":
                match = re.fullmatch(r"Join-Path \$repo \('\.claude\\(cl\d+)\\' \+ \(\$f.Name -replace "
                                     r"'\^(cl\d+)-', '(cl\d+)-'\)\)", value)
                ok = match and match[1] == match[3] and match[2] == prefix
                if ok:
                    files = list(pad.glob(prefix + "-*.pdf"))
                    require(0 < len(files) <= 256, f"Line {line}: unbounded PDF inputs.")
                    for path in files:
                        external(str(path), "pdf")
                        other = root / ".claude" / match[1] / path.name.replace(match[2], match[1], 1)
                        external(str(other), "archive")
            ok = ok and op == "Equals" and name not in seen
            seen.add(name)
        elif kind == "loop":
            ok = (
                (args[0], args[1]) in {("Tag", "$Tags"), ("Tag", "$Tags[1..($Tags.Count - 1)]")} if mode == "check"
                else (args[0], args[1]) in {("h", "@('5', '7')"), ("f", "$new")})
        elif kind == "read":
            ok = args == "$path" and (mode == "folds" or "path" in seen)
            if mode == "check":
                match = re.fullmatch(r'"\$sp\\(cl\d+-rows-)(?:\$Tag|\$\(\$Tags\[0\]\))\.txt"', args)
                if match:
                    for tag in tags:
                        external(str(pad / (match[1] + tag + ".txt")), "result")
                    ok = True
            else:
                ok = ok or args in {"$f.FullName", "$old"} and "old" in seen
        else:
            cmd = " ".join(args)
            ok = mode == "folds" and (
                cmd in {"Streams $f.FullName", "Streams $old", "FoldHash $sha $sa[$k]", "FoldHash $sha $sb[$k]",
                        "Test-Path $old"} or args[0] == "New-Object" and " ".join(args[1:]) in _CONSTRUCTORS
                or args[0] == "Join-Path" and cmd == old_path
                or args[0] == "Get-ChildItem" and
                (cmd in enumeration or re.fullmatch(r"Get-ChildItem \$sp -Filter 'cl\d+-smoke-out-\*-\*\.pdf'", cmd)))
        if kind == "set" and mode == "folds" and name == "old":
            old_path = value
        if kind == "set" and mode == "folds" and name == "new":
            enumeration = value.replace("@(", "", 1).removesuffix(")").split(") + @(")
        require(ok, f"Line {line}: unsupported helper {kind} or path.")


def inspect(path, source, check, external):
    root, pad = check("."), path.parent
    tree = review_ast.parse(source, generator=True)
    paths = _bindings(tree, root, pad, "main")
    external(paths["plan"], "plan")
    outputs, children, seen, memory = set(), {}, set(), set()

    def output(name, role):
        target = external(str(pad / name), role)
        require(target not in outputs, "Duplicate attestation output path.")
        outputs.add(target)

    covered, runs, tests = pester(tree, root, check, output)
    for line, kind, args in _events(source, tree, covered, "main"):
        if kind == "set":
            left, op, value, top, *_ = args
            name = left[1:]
            ok = (name in paths and name not in seen and top and op == "Equals"
                  and value == "'" + paths[name] + "'")
            seen.add(name)
        elif kind == "loop":
            name, condition, *_ = args
            ok = name == "rf" and condition == "(Get-ChildItem $d -Filter 'result-*.tsv')" and "d" in seen
            if name == "d":
                ok = re.fullmatch(r'@\("\$sp\\[\w-]+", "\$sp\\[\w-]+"\)', condition)
                if ok:
                    for folder in re.findall(r'\\([\w-]+)"', condition):
                        _folder(pad / folder, external)
            ok = ok and name not in seen
            seen.add(name)
        elif kind == "read":
            _read(args, paths, check, external, memory, line)
            continue
        else:
            cmd, words = args[0], args[1:]
            joined = " ".join(words)
            if cmd == "pwsh":
                require(len(children) < 4 and words[:3] == ["-NoProfile", "-NonInteractive", "-File"]
                        and len(words) >= 4, f"Line {line}: unrecognized verification launch.")
                helper = re.fullmatch(r'"\$sp\\([\w-]+-(check|folds)\.ps1)"', words[3])
                if helper:
                    file = external(str(pad / helper[1]), "script")
                    tags = []
                    if helper[2] == "check":
                        require(len(words) == 6 and words[4] == "-Tags" and
                                re.fullmatch(r"'[\w-]+(?:,[\w-]+){0,7}'", words[5]),
                                f"Line {line}: expected literal check tags.")
                        tags = words[5].strip("'").split(",")
                    else:
                        require(len(words) == 4, f"Line {line}: unexpected fold arguments.")
                    child = _script_text(file)
                    _helper(child, root, pad, helper[2], tags, external)
                    digest = hashlib.sha256(child.encode()).hexdigest()
                else:
                    tool = re.fullmatch(r'"\$repo\\tests\\tools\\(Measure-[\w-]+\.ps1)"', words[3])
                    require(tool and words[-2] == "-ReportPath", f"Line {line}: unknown project verification tool.")
                    dest = re.fullmatch(r'"\$sp\\([\w.-]+\.txt)"', words[-1])
                    require(dest, f"Line {line}: expected literal session report.")
                    _script(words.copy(), paths, check, external)
                    output(dest[1], "report")
                    file = check("tests/tools/" + tool[1], file=True, script=True)
                    digest = committed(file, root)
                require(file.name not in children, f"Line {line}: repeated child script.")
                children[file.name] = digest
                continue
            if cmd == "git":
                ok = words[:2] == ["-C", "$repo"] and " ".join(words[2:]) in _GIT
            elif cmd == "Get-ChildItem":
                ok = (joined == "$d -Filter 'result-*.tsv'" and "d" in seen or
                      re.fullmatch(r"\$sp -Filter 'cl\d+-pair\*-err.txt'", joined))
                folder = re.fullmatch(r"\"\$sp\\([\w-]+)\" -Recurse -Filter 'err-\*\.log'", joined)
                if folder:
                    _folder(pad / folder[1], external)
                    ok = True
            elif cmd in {"Get-Item", "Get-FileHash"}:
                ok = len(words) == 1 if cmd == "Get-Item" else words[1:] == ["-Algorithm", "SHA256"]
                if ok:
                    _read(words[0], paths, check, external, memory, line)
            else:
                ok = ((cmd, joined) in {("Out-String", ""), ("Select-Object", "-Skip 1")} or
                      cmd == "Get-Content" and joined == "$rf.FullName" and "rf" in seen)
        require(ok, f"Line {line}: unsupported attestation {kind} or path.")
    return {"operation": "run Pester attestation", "script": str(path), "source": source,
            "pester": runs, "committed_tests": list(tests), "verification_scripts": list(children),
            "memory_reads": sorted(memory), "new_files": sorted(p.name for p in outputs),
            "_snapshot": (tests, children)}


def _folder(folder, external):
    external(str(folder / "probe.txt"), "future_result")
    require(folder.is_dir(), "Missing session test folder.")
    for i, child in enumerate(folder.iterdir()):
        require(i < 512 and child.is_file(), "Unbounded or nested test folder.")
        external(str(child), "result")


def _read(expr, paths, check, external, memory, line):
    match = re.fullmatch(r'"\$sp\\([\w.-]+\.txt)"', expr)
    if match:
        external(str(Path(paths["sp"]) / match[1]), "result")
    elif expr == "$plan":
        external(paths["plan"], "plan")
    elif re.fullmatch(r'"\$repo\\tests\\tools\\[\w-]+\.tsv"', expr):
        check(expr[7:-1], file=True)
    elif re.fullmatch(r'"\$repo\\\.claude\\cl\d+\\[\w.-]+\.txt"', expr):
        external(str(Path(paths["repo"]) / expr[7:-1]), "archive")
    elif re.fullmatch(r"'[^']+\.md'", expr):
        memory.add(external(expr[1:-1], "memory").name)
    else:
        raise PolicyError(f"Line {line}: unsupported file read.")
