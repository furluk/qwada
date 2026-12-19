"""Bounded data flow for local report scripts. Never evaluate a PowerShell expression."""
import hashlib
import re
import shutil
import subprocess
from pathlib import Path

from serve.api import review_ast
from serve.api.review_commands import PolicyError, require
from serve.api.review_powershell import REPORT_EXISTS, _committed, script_mutations

_KINDS = set("""
ArrayExpression ArrayLiteral AssignmentStatement BinaryExpression Command CommandExpression CommandParameter
ConstantExpression ConvertExpression ExpandableStringExpression ForEachStatement Hashtable IfStatement
IndexExpression InvokeMemberExpression MemberExpression NamedBlock ParenExpression Pipeline ScriptBlock
ScriptBlockExpression StatementBlock StringConstantExpression TypeConstraint TypeExpression VariableExpression
UnaryExpression
""".split())
_PROJECT = set("""
Attribute BreakStatement ContinueStatement ForStatement FunctionDefinition NamedAttributeArgument ParamBlock
Parameter ReturnStatement SwitchStatement ThrowStatement WhileStatement
""".split())
_TYPES = set("string int long double bool decimal pscustomobject regex math io.file system.io.file".split())
_METHODS = set("trim trimstart trimend substring contains indexof lastindexof endswith startswith tolowerinvariant".split())
_OPS = set("""
plus minus multiply divide rem format and or not join ieq ine ige igt ile ilt imatch inotmatch isplit
icontains ccontains ireplace is dotdot postfixplusplus
""".split())
_FILTERS = {"where-object", "foreach-object", "sort-object", "select-object", "measure-object",
            "write-output", "out-string", "write-host"}
_DATA = {".txt", ".tsv", ".log", ".json", ".csv", ".md", ".xml"}
_VAR = r"\$(\w+)"
_MAX_CHILDREN = 3


def _tracked_inputs(root, patterns, check_path):
    """Validate the actual tracked paths, including junctions and hard links."""
    git = shutil.which("git")
    require(git and not Path(git).resolve().is_relative_to(root), "Need Git outside the project.")
    try:
        listing = subprocess.run([git, "--no-optional-locks", "--no-lazy-fetch", "--no-replace-objects",
                                  "-c", "core.fsmonitor=false", "ls-files", "-z", "--", *patterns],
                                 cwd=root, check=True, timeout=2, stdin=subprocess.DEVNULL,
                                 stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                                 creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)).stdout
        files = listing.decode("utf-8").split("\0")[:-1]
    except (OSError, UnicodeError, subprocess.SubprocessError) as exc:
        raise PolicyError("Cannot verify tracked report inputs.") from exc
    require(len(files) <= 512, "Too many tracked report inputs.")
    for name in files:
        require(re.fullmatch(r"[\w./-]+\.psm?1", name, re.I), "Ambiguous project source path.")
        check_path(name, file=True)
    return {"read_tracked_sources": patterns, "count": len(files), "paths_sha256": hashlib.sha256(listing).hexdigest()}


def _tracked_bindings(events):
    """Follow direct git listings and maps built exclusively from their loop variables."""
    assignments = {}
    for event in events:
        if event[0] == "set":
            name = event[1].lower().split("[")[0]
            assignments.setdefault(name, []).append(event)
    lists = {name for name, rows in assignments.items() if len(rows) == 1 and rows[0][4]
             and re.fullmatch(r"@\(& git -C \$RepoRoot ls-files(?: '[\w-]+/\*\.psm?1')+\)", rows[0][3])}
    domains = {}
    for event in events:
        if event[0] == "loop":
            domains.setdefault("$" + event[1].lower(), []).append(event)
    tracked = set()
    for var, loops in domains.items():
        if len(loops) != 1 or var in assignments or loops[0][2].lower() not in lists:
            continue
        _, _, _, start, end = loops[0]
        tracked.add(var)
        for name, rows in assignments.items():
            if len(rows) < 2 or rows[0][3] != "@{}":
                continue
            if all(start <= row[5] < end and row[2] == "Equals"
                   and re.fullmatch(r"\$\w+\[\$\w+\]", row[1])
                   and row[3].lower() in {f"@({var})", row[1].lower() + f" + @({var})"} for row in rows[1:]):
                tracked.add(name + "[]")
    return tracked


def syntax(source, project=False):
    """Reject unrecognized constructs even in branches, callbacks and argument expressions."""
    script_mutations(source)
    tree = review_ast.parse(source)
    require(set(tree["kinds"]) <= (_KINDS | _PROJECT if project else _KINDS),
            "Unsupported PowerShell syntax in a report.")
    events = tree["events"]
    for kind, *args in events:
        key = args[0].lower()
        if kind == "var":
            require(re.fullmatch(r"(?:script:)?\w+" if project else r"\w+", key)
                    and key not in {"executioncontext", "psdefaultparametervalues", "psboundparameters",
                                    "psmoduleautoloadingpreference", "myinvocation", "pscmdlet", "args", "input"},
                    "Unsupported PowerShell variable or provider.")
        elif kind == "op":
            require(key in _OPS and (project or key not in {"postfixplusplus", "is", "dotdot"}),
                    "Unsupported PowerShell operator.")
        elif kind == "type":
            require(key in _TYPES or project and (key in {
                "ref", "void", "bool[]", "io.path", "text.encoding", "system.stringcomparer",
                "system.collections.generic.list[string]"} or re.fullmatch(
                    r"system\.management\.automation\.language\.(?:parser|functiondefinitionast|commandast)", key)),
                    "Unsupported PowerShell type.")
        elif kind == "prop":
            require(re.fullmatch(r"\w+", key) and (not args[1] or project and
                    key in {"directoryseparatorchar", "utf8", "ordinalignorecase"}), "Dynamic or static property access.")
        elif kind == "call":
            receiver, member, static, words, pos = args
            name = member.lower()
            if static:
                if key in {"[io.file]", "[system.io.file]"}:
                    continue  # Checked against resolved operands by the caller.
                safe = (key == "[regex]" and name in {"match", "matches", "escape", "ismatch", "split"}
                        or key == "[math]" and name in {"min", "max", "round", "abs"}
                        or project and (key, name) in {
                            ("[io.path]", "getfullpath"), ("[bool[]]", "new"),
                            ("[system.collections.generic.list[string]]", "new"),
                            ("[system.management.automation.language.parser]", "parseinput")})
            else:
                safe = name in _METHODS or project and name in {
                    "add", "containskey", "dequeue", "enqueue", "findall", "getcommandname", "getstring", "ismatch"}
            require(safe, "Unverified PowerShell method or dynamic invocation.")
        elif kind == "cmd":
            name, operator, words, pos = args
            require(name == words[0] and (operator == "Unknown" or
                    project and operator == "Ampersand" and key == "git"),
                    "Dynamic, indirect or dot-sourced command.")
            if key in _FILTERS:
                require(not any(w.startswith("-") and w.lower() not in {
                    "-descending", "-unique", "-first", "-last", "-skip", "-property", "-sum", "-average",
                    "-minimum", "-maximum", "-expandproperty", "-width"} for w in words[1:]),
                    "Unsupported report filter option.")
                require(key != "foreach-object" or len(words) == 2 and words[1].startswith("{"),
                        "Only a script block may filter each item.")
    return events


def _literal(expr):
    match = re.fullmatch(r"""(['"])([^'"$%\x60*?\[\]\r\n]+)\1""", expr)
    require(match, "Expected a literal local PowerShell path.")
    return match[2]


def _join(parent, child):
    require(child and not Path(child).anchor and ".." not in Path(child).parts
            and re.fullmatch(r"[\w .\\/-]+", child), "Ambiguous report path component.")
    return Path(parent) / child


LOOP_REASSIGNED = "Report loop variable was reassigned."
MISSING_OUTPUT = "Missing mandatory -ReportPath for a nested tool."


class Report:
    def __init__(self, script, check_path, external, launch):
        self.root = check_path(".")
        self.pad = script.parent
        self.check = check_path
        self.external = external
        self.launch = launch
        self.reads = set()
        self.outputs = set()
        self.children = []
        self.bindings = {}
        self.loops = {}
        self.assigned = set()
        self.pending = set()
        self._history = None

    def resolve(self, expr, pos, depth=0):
        """Propagate only immutable path bindings and bounded foreach domains."""
        require(depth < 8, "Report path expression too deep.")
        expr = expr.strip()
        var = re.fullmatch(_VAR + r"(\.FullName)?", expr, re.I)
        if var:
            name = var[1].lower()
            if name in self.loops:
                condition, start, end = self.loops[name]
                require(start <= pos < end, "Loop path used outside its body.")
                if var[2]:
                    listing = re.fullmatch(r"(?i)\(Get-ChildItem (.+?) -Filter '([\w.-]+\*\.\w+)'"
                                           r"(?: \| Sort-Object Name)?\)", condition)
                    require(listing, "Unresolved report file enumeration.")
                    return self.enumerate(listing[1], listing[2], start - 1)
                require(re.fullmatch(r"@\(\s*'[\w.-]+'(?:\s*,\s*'[\w.-]+'){0,15}\s*\)", condition),
                        "Expected a bounded literal loop for a report path.")
                return re.findall(r"'([\w.-]+)'", condition)
            require(not var[2] and name in self.bindings, "Unresolved report path variable.")
            value, offset, end = self.bindings[name]
            require(offset < pos < end, "Report path outside its assignment scope.")
            return self.resolve(value, offset, depth + 1)
        join = re.fullmatch(r"(?i)Join-Path (\$\w+) (.+)", expr.removeprefix("(").removesuffix(")")
                            if expr.startswith("(") and expr.endswith(")") else expr)
        if join:
            parents = self.resolve(join[1], pos, depth + 1)
            children = self.resolve(join[2], pos, depth + 1)
            require(len(parents) * len(children) <= 32, "Too many report paths.")
            return [str(_join(p, c)) for p in parents for c in children]
        m = re.fullmatch(r'\((\$\w+) \+ \'([-\w.]+)\'\)', expr)
        if m:
            return [x + m[2] for x in self.resolve(m[1], pos, depth + 1)]
        m = re.fullmatch(r'"(\$\w+)[\\/]([\w .\\/-]+)"', expr)
        if m:
            return [str(_join(x, m[2])) for x in self.resolve(m[1], pos, depth + 1)]
        return [_literal(expr)]

    def one(self, expr, pos):
        values = self.resolve(expr, pos)
        require(len(values) == 1 and Path(values[0]).is_absolute(), "Expected one absolute report path.")
        return Path(values[0])

    def read(self, raw):
        path = Path(raw)
        require(path.is_absolute(), "Reports need absolute or rooted Join-Path operands.")
        if path.is_relative_to(self.pad):
            path = self.external(str(path), "result" if self.launch else "future_result")
        elif path.is_relative_to(self.root):
            require(path.suffix.lower() in _DATA, "Expected project report data.")
            path = self.check(str(path), file=True)
        else:
            path = self.external(str(path), "plan")
        self.reads.add(str(path))
        require(len(self.reads) <= 128, "Too many report inputs.")

    def enumerate(self, expr, pattern, pos):
        require(re.fullmatch(r"[\w-]+\*\.(?:tsv|txt|log|csv|json)", pattern, re.I),
                "Expected a bounded, nonrecursive report filter.")
        files = []
        for raw in self.resolve(expr, pos):
            folder = Path(raw)
            require(folder.parent == self.pad, "Report enumeration must be inside the session.")
            self.external(str(folder / "probe.txt"), "future_result")
            self.reads.add(str(folder / pattern))
            if self.launch:
                require(folder.is_dir(), "Report input directory is missing.")
                for child in folder.glob(pattern):
                    self.read(str(child))
                    files.append(str(child))
        return files

    def compare_refused(self, source, reason, current):
        """Analyze an old version only to verify the refusal and compare effects."""
        self._history = []
        old = self.analyze(source)
        if not self._history or self._history[0] != reason or old["inputs"] != current["inputs"]:
            return False
        if len(old["nested_tools"]) != len(current["nested_tools"]):
            return False
        for before, after in zip(old["nested_tools"], current["nested_tools"]):
            # Only output destinations may change. Existing destinations must be replaced.
            before_path = before["arguments"].pop("reportpath", None)
            after_args = after["arguments"].copy()
            after_path = after_args.pop("reportpath", None)
            if before != dict(after, arguments=after_args):
                return False
            if before_path and (not after_path or Path(before_path).exists() and Path(before_path) == Path(after_path)):
                return False
            if not before_path and after_path and MISSING_OUTPUT not in self._history:
                return False
        return True

    def analyze(self, source):
        events = syntax(source)
        for kind, *args in events:
            if kind == "set":
                left, op, value, top, pos, end = args
                match = re.fullmatch(_VAR, left)
                require(match and op in {"Equals", "PlusEquals", "MinusEquals"}, "Unsupported report assignment.")
                name = match[1].lower()
                if name in self.loops:
                    require(self._history is not None, LOOP_REASSIGNED)
                    self._history.append(LOOP_REASSIGNED)
                    # A conflicting variable cannot resolve a path, even in a historical report.
                    self.loops.pop(name)
                    self.assigned.add(name)
                if name in self.assigned:
                    self.bindings.pop(name, None)
                elif op == "Equals" and (top or value.lower().startswith("join-path ")):
                    self.bindings[name] = value, pos, end
                self.assigned.add(name)
            if kind == "loop":
                name = args[0].lower()
                if name in self.assigned or name in self.loops:
                    self.loops.pop(name, None)
                    self.bindings.pop(name, None)
                    self.assigned.add(name)
                else:
                    self.loops[name] = args[1:]
        for kind, *args in events:
            if kind == "cmd":
                self.command(*args)
            elif kind == "call" and args[2] and args[0].lower() in {"[io.file]", "[system.io.file]"}:
                require(args[1].lower() in {"readalltext", "readallbytes", "readalllines"} and len(args[3]) == 1,
                        "Report scripts may only read local files directly.")
                for raw in self.resolve(args[3][0], args[4]):
                    self.read(raw)
        require(self.reads or self.children, "Scratchpad scripts require verified report inputs.")
        require(not self.outputs.intersection(map(Path, self.reads)), "Report input and output overlap.")
        return {"inputs": sorted(self.reads), "nested_tools": self.children, "outputs": sorted(map(str, self.outputs)),
                "missing_parameters": sorted(self.pending)}

    def command(self, name, operator, words, pos):
        key = name.lower()
        if key in _FILTERS:
            return
        if key == "join-path":
            require(len(words) == 3 and words[1].startswith("$"), "Unexpected Join-Path arguments.")
        elif key == "get-childitem":
            require(len(words) == 4 and words[2].lower() == "-filter", "Expected a filtered session enumeration.")
            self.enumerate(words[1], words[3].strip("'"), pos)
        elif key in {"get-content", "get-filehash"}:
            args = words[1:]
            if args and args[0].lower() in {"-literalpath", "-path"}:
                args = args[1:]
            require(args and [a.lower() for a in args[1:]] in ([], ["-raw"] if key == "get-content"
                    else ["-algorithm", "sha256"]), "Unverified report read arguments.")
            for raw in self.resolve(args[0], pos):
                self.read(raw)
        elif key in {"pwsh", "pwsh.exe"}:
            require(not any(start <= pos < end for _, start, end in self.loops.values()),
                    "Repeated child invocations need manual review.")
            self.child(words[1:], pos)
        else:
            raise PolicyError("Unsupported command in a report script.")

    def child(self, args, pos):
        flags = [w.lower() for w in args[:3]]
        require(len(self.children) < _MAX_CHILDREN and len(args) >= 4 and len(args) % 2 == 0
                and set(flags[:2]) == {"-noprofile", "-noninteractive"} and flags[2] == "-file",
                "Expected a standalone, noninteractive project report tool.")
        path = self.check(str(self.one(args[3], pos)), file=True, script=True)
        opts = {}
        for key, expr in zip(args[4::2], args[5::2]):
            option = key.lower().removeprefix("-")
            require(key.startswith("-") and option in {"reporoot", "planpath", "reportpath", "ledgerpath"}
                    and option not in opts, "Unexpected or duplicate report parameter.")
            value = self.one(expr, pos)
            if option == "reporoot":
                require(value == self.root, "Report project root mismatch.")
            elif option == "reportpath":
                try:
                    self.external(str(value), "report")
                except PolicyError as exc:
                    if self._history is None or str(exc) != REPORT_EXISTS:
                        raise
                    self._history.append(REPORT_EXISTS)
                require(value not in self.outputs, "Duplicate report destination.")
                self.outputs.add(value)
            elif option == "planpath":
                self.reads.add(str(self.external(str(value), "plan")))
            else:
                require(value.is_relative_to(self.root), "Ledger must be project data.")
                self.read(str(value))
            opts[option] = str(value)
        require(path.stat().st_size <= 32768, "Nested verification tool too large.")
        source = path.read_text(encoding="utf-8-sig")
        _committed(path, self.root, source)
        effects = self.inspect_child(source, opts)
        self.children.append({"path": str(path), "arguments": opts, "effects": effects,
                              "sha256": hashlib.sha256(source.encode()).hexdigest()})

    def inspect_child(self, source, opts):
        events = syntax(source, project=True)
        parameters = {e[1].lower(): e[2:] for e in events if e[0] == "param"}
        require(set(opts) <= parameters.keys(), "Undeclared nested tool parameter.")
        effects = []
        inputs = {"$" + k for k in opts if k in {"ledgerpath", "planpath"}}
        missing_report = False
        for name, (declaration, default) in parameters.items():
            if name in opts:
                continue
            if re.search(r"(?i)\bMandatory\b", declaration):
                if name == "reportpath" and (not self.launch or self._history is not None):
                    if self._history is not None:
                        self._history.append(MISSING_OUTPUT)
                    missing_report = True
                    self.pending.add("-ReportPath")
                    continue
                raise PolicyError(MISSING_OUTPUT if name == "reportpath"
                                  else "Missing mandatory parameter for a nested tool.")
            if name == "planpath" and default:
                match = re.fullmatch(r"(?i)\(Join-Path \$HOME '(\.claude/plans/[\w.-]+\.md)'\)", default)
                require(match, "Unresolved default plan location.")
                path = Path.home() / match[1]
                self.external(str(path), "plan")
                self.reads.add(str(path))
                inputs.add("$planpath")
            else:
                require(not default, "Unsupported nested parameter default.")
        functions = {e[1].lower() for e in events if e[0] == "function"}
        require(not functions.intersection({"git", "pwsh", "join-path", "new-object"} | _FILTERS),
                "Overridden report command.")
        tracked = _tracked_bindings(events)
        file_vars = {e[4][0].lower() for e in events if e[0] == "call" and e[3]
                     and e[1].lower() in {"[io.file]", "[system.io.file]"} and e[4] and isinstance(e[4][0], str)}
        file_vars.discard("$reportpath")
        writes = 0
        for kind, *args in events:
            key = args[0].lower()
            if kind in {"local", "loop"}:
                require("$" + key not in file_vars and key not in {"planpath", "reporoot", "reportpath", "ledgerpath", "home"},
                        "Nested tool shadows a path.")
            elif kind == "set":
                require(re.fullmatch(r"(?i)\$(?:script:)?\w+(?:\[.+\])?", key),
                        "Unexpected nested assignment.")
                require(not re.match(r"(?i)^\$(?:script:)?(?:reportpath|planpath|ledgerpath|home)\b", key),
                        "Nested tool reassigns a protected input or output.")
                if key == "$reporoot":
                    require(args[2].lower() == "[io.path]::getfullpath($reporoot)", "Nested tool changes root.")
                if key.split("[")[0].replace("$script:", "$") in file_vars:
                    require(key in file_vars and "reporoot" in opts and args[1] == "Equals",
                            "Nested tool changed a file operand.")
                    literal = re.fullmatch(r"(?i)Join-Path \$RepoRoot '([\w/.-]+)'", args[2])
                    if literal:
                        self.read(str(_join(self.root, literal[1])))
                    else:
                        match = re.fullmatch(
                            r"(?i)Join-Path \$RepoRoot \((\$\w+)(\[\$\w+\]\[0\])? -replace '/', "
                            r"\[IO\.Path\]::DirectorySeparatorChar\)", args[2])
                        require(match and match[1].lower() + ("[]" if match[2] else "") in tracked,
                                "Unverified project file enumeration.")
                    inputs.add(key)
            elif kind == "cmd":
                words = args[2]
                if key in _FILTERS or key in functions:
                    continue
                if key == "git":
                    require("reporoot" in opts and words[1:4] == ["-C", "$RepoRoot", "ls-files"] and len(words) > 4
                            and all(re.fullmatch(r"'[\w-]+/\*\.psm?1'", w) for w in words[4:]),
                            "Only tracked project source enumeration is supported.")
                    effects.append(_tracked_inputs(self.root, [w.strip("'") for w in words[4:]], self.check))
                elif key == "new-object":
                    require(len(words) in (2, 3) and re.fullmatch(
                        r"(?i)(?:System\.Collections\.Generic\.(?:List|HashSet|Queue)\[(?:string|object\[\])\]"
                        r"|(?:System\.)?Text\.UTF8Encoding(?:\(\$(?:true|false)\))?)", words[1].strip("'"))
                        and (len(words) == 2 or words[2] in {"$true", "$false", "([System.StringComparer]::OrdinalIgnoreCase)"}),
                        "Unexpected object construction in a nested report tool.")
                else:
                    require(key == "join-path" and len(words) == 3 and words[1].lower() in {"$reporoot", "$home"},
                            "Unverified nested command or additional script.")
            elif kind == "call" and args[2] and key in {"[io.file]", "[system.io.file]"}:
                method, operands = args[1].lower(), args[3]
                require(operands and isinstance(operands[0], str), "Missing file operand.")
                if method in {"writealllines", "writealltext"}:
                    writes += 1
                    require(writes == 1 and operands[0].lower() == "$reportpath" and
                            ("reportpath" in opts or missing_report), "Unverified nested file write.")
                    effects.append("write new session report")
                else:
                    require(method in {"readalltext", "readalllines", "readallbytes", "exists"} and
                            operands[0].lower() in inputs,
                            "Unverified nested file read.")
                    effects.append("read " + operands[0])
        return effects
