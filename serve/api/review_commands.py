"""Static checks before submitting a command to local model review."""
import re
import shlex


class PolicyError(ValueError):
    """A fixed, log-safe policy explanation."""


def require(ok, reason):
    if not ok:
        raise PolicyError(reason)


def _git_inspection(args, check_path):
    # Only inspection reaches here. Never strip -C before dispatching mutations.
    if args[:1] == ["-C"]:
        require(len(args) >= 3 and args[1] and check_path(args[1]) == check_path("."),
                "Git inspection must use the current workspace.")
        args = args[2:]
    require(args and args[0] in {"status", "diff", "show", "log", "ls-files", "rev-parse", "branch"},
            "Unsupported Git operation.")
    require(args[0] != "branch" or args[1:] == ["--show-current"], "Only the current branch can be queried.")
    if "-S" in args:
        i = args.index("-S")
        require(args[0] == "log" and "--" not in args[:i] and i + 1 < len(args)
                and re.fullmatch(r"[\w.][\w. /:-]{0,255}", args[i + 1]),
                "Expected one literal git log search term.")
        args = args[:i] + args[i + 2:]
    require(all(not a.startswith("-") or re.fullmatch(
        r"--(?:short|stat|name-only|name-status|cached|staged|oneline|check|porcelain(?:=v[12])?|"
        r"show-current|show-toplevel|no-patch|abbrev-ref|no-color|no-ext-diff|no-textconv)?|-[sbuU0-9]+", a)
                for a in args), "Unsupported Git option.")
    return args[1:]


def _inspect(words, check_path):
    head, *args = words
    if head == "git":
        args = _git_inspection(args, check_path)
    elif head == "sed":
        require(len(args) >= 2 and args[0] == "-n" and re.fullmatch(r"\d+(?:,\d+)?p", args[1])
                and all(not arg.startswith("-") for arg in args[2:]),
                "Only sed line-range printing is supported.")
    elif head in {"rg", "grep", "sort", "uniq"}:
        require(head not in {"sort", "uniq"} or not args, "Only a filter without output arguments is supported.")
        require(all(not a.startswith("-") or re.fullmatch(
            r"-[nicIHhFowvrlsE]+|--(?:files|line-number|count|fixed-strings|ignore-case|no-heading)?", a)
                    for a in args), "Unsupported search option.")
    else:
        require(head in {"pwd", "ls", "cat", "head", "tail", "od", "cut", "wc", "stat",
                         "get-location", "get-childitem", "get-content", "select-string", "test-path", "get-item"},
                "Unsupported inspection command.")
        require(all(not a.startswith("-") or re.fullmatch(
            r"--(?:version|help)?|-[a-zA-Z0-9,-]+", a) for a in args),
                "Unsupported inspection option.")
    for arg in args:
        if not arg.startswith("-"):
            check_path(arg)


def _project(words, check_path):
    head, *args = words
    if head in ("python", "python3"):
        require(args[:2] in (["-m", "pytest"], ["-m", "unittest"]), "Only Python test modules are supported.")
        args = args[2:]
    else:
        actions = {"dotnet": {"build", "test"}, "go": {"build", "test"}, "cargo": {"build", "test"},
                   "npm": {"test", "run"}, "pnpm": {"test", "build"}, "yarn": {"test", "build"}}
        require(args and args[0] in actions.get(head, set()), "Unsupported project operation.")
        if head == "npm" and args[0] == "run":
            require(args[1:] in (["build"], ["test"]), "Unsupported npm script.")
            return
        args = args[1:]
    for arg in args:
        require(re.fullmatch(r"[\w./\\ +,=-]+", arg) and (not arg.startswith("-") or arg in {
            "-c", "--configuration", "-f", "--framework", "--filter", "--no-restore", "--no-build",
            "--nologo", "-q", "-v", "--verbosity", "--release", "--locked", "--offline", "--quiet",
            "--all", "--workspace", "-run", "-count=1", "-k", "--maxfail=1", "--disable-warnings"}),
            "Unsupported build or test argument.")
        if not (head == "go" and arg == "./..."):
            check_path(arg)


def _powershell_analysis(cmd, check_path):
    """Check local data processing, including pipelines, loops and in-memory counts."""
    require(not re.search(r"[\u2018-\u201f]", cmd), "Ambiguous PowerShell quotation marks.")
    variables = {}
    for match in re.finditer(r"""(?im)^[ \t]*\$(\w+)\s*=\s*(['"])([^'"$\r\n]+)\2[ \t]*\r?$""", cmd):
        require(len(re.findall(r"(?i)\$" + re.escape(match[1]) + r"\s*=", cmd)) == 1,
                "Reassigned path variable.")
        variables[match[1].lower()] = match[3]
    literals = re.compile(r"'([^']*)'|\"([^\"]*)\"")
    for single, double in literals.findall(cmd):
        value = single or double
        require("$(" not in double and not re.search(r"\$\w+\.|\x60(?![rnt])", double),
                "Nested evaluation inside a string.")
        if re.search(r"[/\\]|^[A-Za-z]:|^\.|^[\w.-]+$", value):
            value = re.sub(r"^\$(\w+)", lambda m: variables.get(m[1].lower(), "$"), value)
            require(not re.search(r"[$*?\[\]\x60]", value), "Cannot resolve a computed path.")
            check_path(value)
    # Only accept literal file operands for sources in a data-processing script.
    source = re.compile(r"\b(?:Get-Content|Get-ChildItem|Select-String|Get-Item|Test-Path)\b", re.I)
    code = literals.sub(lambda m: " " * len(m[0]), cmd)
    for match in source.finditer(code):
        operand = re.match(r"""(?i)[ \t]+(?:-(?:LiteralPath|Path)[ \t]+)?('([^']+)'|"([^"]+)")[ \t]*(?=$|[\r\n;|)]|-)""",
                           cmd[match.end():])
        require(operand, "Expected a quoted workspace path for PowerShell inspection.")
        path = operand[2] or operand[3]
        if operand[3]:
            path = re.sub(r"^\$(\w+)(?=[/\\])", lambda m: variables.get(m[1].lower(), "$"), path)
        require(not re.search(r"[$*?\[\]\x60]", path), "Cannot resolve a computed path.")
        check_path(path)
    require(not re.search(r"['\"&<>:#]|[^\w\s$@.{}()\[\],;|+=!*-]", code.replace("[Math]::Min", "")),
            "Unsupported PowerShell expression.")
    # FileInfo.Replace mutates files. Recognize methods only on a direct
    # Get-Content result with no intervening statements or pipeline.
    transform = re.fullmatch(
        r"""(?i)[ \t]*\$(\w+)[ \t]*=[ \t]*Get-Content[ \t]+(?:-(?:LiteralPath|Path)[ \t]+)?"""
        r"""(?:'[^'\r\n]+'|"[^"\r\n]+")(?:[ \t]+-Raw)?[ \t]*\r?\n[ \t]*\$\1"""
        r"""(?:\.(?:Replace\('[^'\r\n]+',[ \t]*'[^'\r\n]*'\)|Trim\(\))"""
        r"""|[ \t]+-replace[ \t]+'[\w -]+',[ \t]*'[\w -]*')[ \t]*""", cmd.strip())
    if transform:
        return
    allowed = set(("get-content get-childitem get-item test-path select-string select-object measure-object where-object "
                   "sort-object foreach-object group-object foreach if else continue in count length name value "
                   "substring containskey getenumerator math min last first ne eq gt lt ge le and or not split join "
                   "like match literalpath path raw encoding utf8 totalcount tail expandproperty property descending "
                   "unique pattern simplematch").split())
    require(not re.search(r"(?i)(?:^|[\s;])\.\s|(?:^|\s)\.\.(?:\s|$)|\$\{|\$[a-z_]\w*\s*:\s*", code),
            "Dynamic execution or parent path.")
    code = re.sub(r"\$\w+", "", code)
    require(all(token.lower() in allowed for token in re.findall(r"[a-zA-Z]+(?:-[a-zA-Z]+)*", code)),
            "Unsupported PowerShell operation or method.")
    require(source.search(code), "Missing a local inspection command.")


def _commit(words, check_path):
    from serve.api.review_git import _fingerprints, _state, message_text
    require(len(words) >= 6 and words[2] in ("-m", "--message") and words[3].strip() and words[4] == "--",
            "Only git commit -m MESSAGE -- FILE... is eligible.")
    root = check_path(".")
    files = []
    for path in words[5:]:
        require(not path.startswith(("-", ":")) and not re.search(r"[*?\[\]]", path),
                "A commit must name individual files.")
        files.append(check_path(path, file=True).relative_to(root).as_posix())
    require(len(set(files)) == len(files), "A commit requires distinct project files.")
    head, status, index = _state(root)
    require(all(path in status and status[path] in {" M", "M ", "A "} for path in files),
            "Expected modified or staged files without partial staging.")
    return {"operation": "local commit", "files": files, "head": head,
            "message": message_text(words[3].encode()), "_snapshot": (index, _fingerprints(root, files))}


def check_command(name, args, check_path, external):
    from serve.api.review_drivers import archive_command, driver_command
    from serve.api.review_git import guarded, reset
    from serve.api.review_powershell import verification

    cmd = args.get("command")
    require(isinstance(cmd, str) and cmd.strip() and set(args) <= {"command", "description", "timeout", "run_in_background"}
            and isinstance(args.get("run_in_background", False), bool), "Missing command or unsupported parameters.")
    require(not re.search(r"(?i)\x00|(?:https?|ftp)://|\\\\|(?:^|\s)~[/\\]|\$(?:env:|HOME\b|PROFILE\b)", cmd),
            "External resource or environment expansion.")
    require(not re.search(r"(?i)(?:^|[\\/])\.(?:git|ssh|env)\b|\b(?:password|credential|secret|api[_-]?key|access[_-]?token)\b", cmd),
            "Protected configuration or potential secret.")
    if name == "PowerShell" and "scratchpad" in cmd.lower() and "-file" in cmd.lower():
        driver = driver_command(cmd, check_path, external)
        if driver:
            require(not args.get("run_in_background") or driver["operation"] == "run test driver",
                    "Background execution requires a validated test driver.")
            return driver
    require(not args.get("run_in_background"), "Background execution requires a validated test driver.")
    if name == "PowerShell":
        archive = archive_command(cmd, check_path, external)
        if archive:
            return archive
    if name == "PowerShell" and re.search(r"(?im)^\s*(?:\$\w+\s*=\s*)?(?:(?:pwsh|powershell)(?:\.exe)?\s|\(?Get-FileHash\s)", cmd):
        invocation = re.fullmatch(
            r'(?i)pwsh(?:\.exe)? +(?:-NonInteractive +-NoProfile|-NoProfile +-NonInteractive) +-File +"([^"\r\n$%*?\x60]+\.ps1)"',
            cmd.strip())
        if invocation and re.search(r"(?i)[/\\]scratchpad[/\\]", invocation[1]):
            return guarded(external(invocation[1], "script"), check_path, external)
        return verification(cmd, check_path, external)
    angles = re.search(r"[<>]", cmd)
    if name == "PowerShell" and (angles or "$memPath" in cmd):
        from serve.api import review_ast
        from serve.api.review_powershell import message_checks
        tree = review_ast.parse(cmd)  # Reject redirects, including nested ones, before inspecting literals.
        if "$memPath" in cmd:
            return message_checks(cmd, tree, check_path, external)
    elif angles:
        raise PolicyError("Shell redirection is not supported here.")
    require(not re.search(r"(?i)(?:^|[\\/])\.claude\b", cmd), "Protected Claude configuration directory.")
    require(not re.match(r"(?i)^\s*git\s+reset\s+(?!--\s)", cmd.strip()),
            "Reset options and revision changes require manual approval.")
    if name == "PowerShell" and re.search(r"[$;|{}()\r\n]", cmd):
        _powershell_analysis(cmd, check_path)
        return
    require(not re.search(r"[;$\x60{}\r\n()!*?\[\]@~]|(?<!&)&(?!&)|\|\||\\\s|^\s*[-/]|(?:^|\s)#", cmd),
            "Dynamic invocation, chaining or shell expansion is unsupported.")
    require(not (name == "Bash" and "\\" in cmd), "Escaped Bash arguments need manual review.")
    segments = re.split(r"\s*(?:\||&&)\s*", cmd.strip())
    for part in segments:
        words = shlex.split(part.replace("\\", "/") if name == "PowerShell" else part)
        require(words and re.fullmatch(r"[\w./-]+", words[0]), "Cannot identify the command.")
        if name == "PowerShell":
            words[0] = words[0].lower()
            if words[0] == "git":
                require(not re.search(r"[\u2018-\u201f]", part), "Ambiguous PowerShell quotation marks.")
        if words[:2] == ["git", "reset"]:
            require(len(segments) == 1, "A reset must be a standalone command.")
            return reset(words, check_path)
        if words[:2] == ["git", "commit"]:
            require(len(segments) == 1, "A commit must be a standalone command.")
            return _commit(words, check_path)
        elif words[0] in {"dotnet", "python", "python3", "npm", "pnpm", "go", "yarn", "cargo",
                          "pwsh", "powershell", "pwsh.exe", "powershell.exe"} or words[0].endswith(".ps1"):
            require(len(segments) == 1, "A build or test must be a standalone command.")
            if words[0] in {"pwsh", "powershell", "pwsh.exe", "powershell.exe"} or words[0].endswith(".ps1"):
                return verification(("pwsh -File " if words[0].endswith(".ps1") else "") + part, check_path, external)
            _project(words, check_path)
        else:
            _inspect(words, check_path)
            if (len(segments) == 1 and words[:2] == ["git", "-C"] and words[3:4] == ["log"]
                    and words.count("--") == 1 and words[-2] == "--" and words[-1]
                    and not words[-1].startswith("-")):
                return {"operation": "inspect project history", "file": words[-1], "options": words[4:-2]}
