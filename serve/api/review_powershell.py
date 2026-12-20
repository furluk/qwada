"""Validate literal PowerShell verification calls. Never evaluate shell text."""
import json
import re
import shutil
import subprocess
import tempfile
from pathlib import Path
from uuid import UUID

from serve.api.review_commands import PolicyError, require


def session_id(req, header):
    """Use client metadata only, never a path supplied by the proposed tool."""
    try:
        raw = req.get("metadata", {}).get("user_id")
        value = json.loads(raw).get("session_id") if raw else header
        if value and (not header or header == value) and str(UUID(value)) == value:
            return value
    except (ValueError, TypeError, AttributeError):
        pass
    return None


SCRIPT_EXISTS = "Refusing to overwrite a scratchpad script or test output."
REPORT_EXISTS = "Refusing to overwrite an existing scratchpad report."


def project_file(ctx, path, target, memory=False):
    """Resolve only a local project's own transcript or direct Markdown memory files."""
    from serve.api.safeguards import _workspace
    root = _workspace(ctx, "Read")
    require(not ctx.get("is_remote_mode") and ctx.get("_session") and
            not ctx["trusted_directories"].get("block_reads_outside_working_directories"),
            "This session cannot verify external Claude files.")
    project = re.sub(r"[^a-zA-Z0-9]", "-", str(root))
    parent = Path.home()
    for part in (".claude", "projects", project, *(["memory"] if memory else [])):
        parent /= part
        require(not parent.is_symlink() and not getattr(parent, "is_junction", lambda: False)(),
                "Linked Claude project directory.")
    if memory:
        require(path.parent == parent and re.fullmatch(r"[\w-]+\.md", path.name),
                "Only this project's Markdown memory is eligible.")
    else:
        path = parent / (str(UUID(ctx["_session"])) + ".jsonl")
    return target(parent, str(path), file=True)


def check_external(raw, role, ctx, target):
    path = Path(raw)
    require(path.is_absolute() and ".." not in path.parts, "Expected an absolute local path.")
    require(not ctx.get("is_remote_mode"), "External paths require a local session.")
    if role == "memory":
        return project_file(ctx, path, target, memory=True)
    if role == "plan":
        home = Path.home()
        require(not ctx["trusted_directories"].get("block_reads_outside_working_directories"),
                "Client policy forbids reading plans outside the workspace.")
        require(path.parent == home / ".claude" / "plans" and path.suffix.lower() == ".md",
                "Only a Markdown file directly under the local plans directory can be read.")
        parent = home
        for part in (".claude", "plans"):
            parent /= part
            require(not parent.is_symlink() and not getattr(parent, "is_junction", lambda: False)(),
                    "Linked plan directory.")
        return target(parent, raw, file=True)

    session = ctx.get("_session")
    require(session, "Missing or inconsistent session ID for scratchpad access.")
    temp = Path(tempfile.gettempdir())
    require(path.is_relative_to(temp), "Scratchpad must be in the local temporary directory.")
    parts = path.relative_to(temp).parts
    if role in {"archive_pad", "archive_input"}:
        require(not ctx["trusted_directories"].get("block_reads_outside_working_directories")
                and len(parts) in ((4,) if role == "archive_pad" else (5, 6))
                and parts[0] == "claude" and re.fullmatch(r"[a-f0-9]{16}", parts[1])
                and parts[2] == session and parts[3] == "scratchpad",
                "Archive source must be the current session's scratchpad.")
        return target(temp, raw, file=role == "archive_input")
    if role == "pdf":
        require(len(parts) == 5 and parts[0] == "claude" and re.fullmatch(r"[a-f0-9]{16}", parts[1])
                and parts[2] == session and parts[3] == "scratchpad" and re.fullmatch(r"[\w.-]+\.pdf", path.name)
                and not ctx["trusted_directories"].get("block_reads_outside_working_directories"),
                "Only local session PDF inputs are eligible.")
        return target(temp, raw, file=True)
    if role in {"result", "future_result"}:
        require(not ctx["trusted_directories"].get("block_reads_outside_working_directories"),
                "Client policy forbids reading scratchpad files outside the workspace.")
        require(len(parts) in {5, 6} and parts[0] == "claude" and re.fullmatch(r"[a-f0-9]{16}", parts[1])
                and parts[2] == session and parts[3] == "scratchpad"
                and path.suffix.lower() in {".txt", ".tsv", ".log", ".csv", ".json"}
                and all(re.fullmatch(r"[A-Za-z0-9][\w.-]*", item) for item in parts[4:]),
                "Expected a data file in the current session.")
        return target(temp, raw, file=role == "result")
    require(len(parts) == 5 and parts[0] == "claude" and re.fullmatch(r"[a-f0-9]{16}", parts[1])
            and parts[2] == session and parts[3] == "scratchpad" and path.parent.is_dir(),
            "Expected the current session's scratchpad.")
    if role in ("script", "message", "readback"):
        require(not ctx["trusted_directories"].get("block_reads_outside_working_directories"),
                "Client policy forbids reading scratchpad files outside the workspace.")
        suffix = ".txt" if role == "message" else ".ps1"
        require(path.suffix.lower() == suffix, "Unexpected scratchpad file type.")
        # A clone may read back only its own new destination after writing it.
        return target(temp, raw, file=role != "readback")
    if role in ("new_script", "output_dir"):
        if role == "new_script":
            require(path.suffix.lower() == ".ps1", "Expected a PowerShell source file.")
        else:
            require(re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", path.name), "Expected a literal test output directory.")
        target(temp, raw)
        require(not path.exists(), SCRIPT_EXISTS)
        return path
    require(role == "report" and path.suffix.lower() in {".txt", ".tsv", ".csv", ".log", ".json"},
            "Expected a non-executable scratchpad report.")
    target(temp, raw)
    require(not path.exists(), REPORT_EXISTS)
    return path


def _committed(path, root, source):
    """External arguments require a trusted project script unchanged from HEAD."""
    git = shutil.which("git")
    require(git and not Path(git).resolve().is_relative_to(root), "Need a Git installation outside the project.")
    rel = path.relative_to(root).as_posix()
    try:
        def read(*args):
            return subprocess.run([git, "--no-optional-locks", "--no-lazy-fetch", "--no-replace-objects",
                                   "cat-file", *args, "HEAD:./" + rel], cwd=root, timeout=2, check=True,
                                  stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                                  creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)).stdout

        require(int(read("-s")) <= 256 * 1024, "Committed verification script is too large.")
        original = read("blob").decode("utf-8-sig").replace("\r\n", "\n")
    except (OSError, subprocess.SubprocessError, UnicodeError) as exc:
        raise PolicyError("Cannot verify the project script against local Git HEAD.") from exc
    require(original == source, "External paths require a verification script unchanged from HEAD.")


def script_mutations(source):
    """Scan proposed script text as well as existing files, without running either."""
    code = "\n".join(line for line in source.splitlines() if not line.lstrip().startswith("#"))
    git = r"(?im)\bgit(?:\.exe)?\b[^\r\n|;]*?\s"
    require(not re.search(git + r"reset\b", code),
            "Script runs git reset and may unstage unrelated changes. Manual review required.")
    require(not re.search(git + r"(?:add|commit|push|restore|checkout|clean|switch|rebase|merge|stash|apply|update-index)\b", code),
            "Script changes Git state. Review the script and staged files manually.")
    return code


def inspect_script(path, scratch=False, root=None):
    """Detect index changes even in a script that checks HEAD or validates its commit message."""
    require(path.stat().st_size <= 256 * 1024, "Script too large to inspect.")
    try:
        source = path.read_text(encoding="utf-8-sig")
    except UnicodeError as exc:
        raise PolicyError("Cannot inspect non-UTF-8 script.") from exc
    code = script_mutations(source)
    require(not scratch, "Scratchpad scripts require manual approval to execute.")
    if root is not None:
        _committed(path, root, source)
    require(not re.search(r"(?i)\b(?:Invoke-Expression|iex|curl|Invoke-WebRequest|Invoke-RestMethod|Remove-Item|"
                          r"Set-Content|Add-Content|Start-Process|Copy-Item|Move-Item|Out-File)\b", code),
            "Script contains a command with unverified side effects.")
    return code


def _path_value(word, variables):
    if not word.startswith(("'", '"')):
        require(not re.search(r"[#!{}]", word), "Special characters require a quoted literal path.")
    if word.startswith('"') and word.endswith('"'):
        word = word[1:-1]
    elif word.startswith("'") and word.endswith("'"):
        word = word[1:-1]
        require("$" not in word, "PowerShell single-quoted paths cannot interpolate variables.")
    if word.startswith("$"):
        match = re.fullmatch(r"\$(\w+)([/\\].*)?", word)
        require(match and match[1].lower() in variables, "Unknown or computed PowerShell path.")
        word = variables[match[1].lower()] + (match[2] or "")
    require(re.fullmatch(r"(?:[A-Za-z]:)?[\w ./\\#!{}-]+", word) and not word.startswith(("//", "\\\\", "-")),
            "Expected a literal local path without shell expansion.")
    return word


def _script(words, variables, check_path, external):
    while words and words[0].lower() in {"-noprofile", "-noninteractive", "-nologo"}:
        words.pop(0)
    require(len(words) >= 2 and words.pop(0).lower() == "-file", "Expected a literal PowerShell -File invocation.")
    script = _path_value(words.pop(0), variables)
    if "scratchpad" in Path(script).parts:
        inspect_script(external(script, "script"), scratch=True)
    path = check_path(script, file=True, script=True)
    opts = {}
    while words:
        key = words.pop(0).lower()
        require(key != "-updateledger", "Ledger updates require manual review.")
        require(key in {"-reporoot", "-ledgerpath", "-planpath", "-reportpath"}
                and key not in opts and words, "Unknown, duplicate or missing verification parameter.")
        opts[key] = _path_value(words.pop(0), variables)
    outside = "-planpath" in opts or "-reportpath" in opts
    code = inspect_script(path, root=check_path(".") if outside else None)
    if "-reporoot" in opts:
        require(check_path(opts["-reporoot"]) == check_path("."), "RepoRoot must match the working directory.")
    if "-ledgerpath" in opts:
        check_path(opts["-ledgerpath"], file=True)
    if "-planpath" in opts:
        external(opts["-planpath"], "plan")
        require(re.search(r"(?i)::ReadAll(?:Text|Lines|Bytes)\(\s*\$PlanPath\b", code),
                "Could not establish a read of the plan file.")
    if "-reportpath" in opts:
        external(opts["-reportpath"], "report")
    # Only the report may be written by the verification path. Skip the body
    # of a top-level opt-in ledger update when the switch defaults to off.
    if outside:
        require(not re.search(r"(?i)\$ReportPath\s*=", code), "Script reassigns its report path.")
        if re.search(r"(?im)^\s*\[switch\]\$UpdateLedger\s*,", code) and not re.search(
                r"(?i)\$UpdateLedger\s*=", code):
            code = re.sub(r"(?ms)^if \(\$UpdateLedger\) \{\n.*?^\}$", "", code)
        for method, arg in re.findall(r"(?i)::(Write\w*|Append\w*|Delete|Create|Move|Copy)\s*\(\s*([^,\n)]*)", code):
            require("-reportpath" in opts and arg.strip().lower() == "$reportpath" and method.lower().startswith("write"),
                    "Script may write outside the declared report.")
    return sorted(opts)


# Restrict invocation syntax separately from the read-only formatting that follows it.
_WORD = re.compile(r"""(?:"[^"\r\n]*"|'[^'\r\n]*'|[^\s'"]+)(?=\s|$)""")
_RUN = re.compile(r"(?i)(?:\$(\w+)\s*=\s*)?(?:pwsh|powershell)(?:\.exe)?\s+(.+)")
_SET = re.compile(r"""(?i)\$(\w+)\s*=\s*(['"])([^'"$\r\n]+)\2""")
_HASH = re.compile(r"""(?i)(?:\$(\w+)\s*=\s*)?(\()?Get-FileHash\s+(?:-(?:Literal)?Path\s+)?"""
                   r"""("[^"]+"|'[^']+'|\S+?)(?:\s+-Algorithm\s+SHA(?:256|384|512))?(?(2)\)\.Hash)""")
_FILTER = re.compile(r"""(?i)\(\$(\w+)\s+-split\s+"\x60r\??\x60n"\s*\|\s*Where-Object\s*"""
                     r"""\{\s*"\$_"\s+-match\s+'[\w |.-]+'\s*\}\s*\)""")
_PRINT = re.compile(r"""(?i)(?:'[\w .:-]*'\s*\+\s*)?\$(\w+)(?:\.Substring\(\d+,\s*\d+\))?""")


def message_checks(cmd, tree, check_path, external):
    """Recognize read-only commit and project-memory checks. Only emit booleans or a byte count."""
    from serve.api.review_drivers import _lines
    lines = _lines(cmd)
    require(6 <= len(lines) <= 24 and lines == [s for start, end, s in tree["top"] if start == end]
            and len(lines) == len(tree["top"]), "Expected standalone local inspection statements.")
    repo = re.fullmatch(r"\$repo = '([^']+)'", lines[0])
    require(repo and Path(repo[1]) == check_path(".") and not re.search(r"[*?\[\]]", repo[1])
            and lines[1] == r'$msg = [string]::Join("`n", @(git -C $repo log -1 --format=%B))',
            "Expected a single commit message from this project.")
    memory = None
    checks = 0
    for index, line in enumerate(lines[2:], 2):
        path = re.fullmatch(r"\$memPath = '([^']+)'", line)
        if path:
            require(not memory and checks and index + 2 < len(lines)
                    and not re.search(r"[*?\[\]]", path[1])
                    and lines[index + 1] == "$mem = [IO.File]::ReadAllText($memPath)",
                    "Expected one literal memory read.")
            memory = external(path[1], "memory")
            read_line = index + 1
            continue
        if memory and index == read_line:
            continue
        output = re.fullmatch(r"Write-Output \('[\w .:-]{1,80}' \+ (.+)\)", line)
        require(output and ((memory and output[1] == "(Get-Item $memPath).Length") or
                re.fullmatch((r"\$mem" if memory else r"\$msg") + r"\.Contains\('[^'\r\n]{1,512}'\)", output[1])),
                "Expected literal message or memory checks.")
        checks += 1
    require(memory, "Missing local project memory path.")
    return {"operation": "check current commit message and project memory", "memory": memory.name,
            "outputs": checks, "reads_only": True}


def verification(cmd, check_path, external):
    variables, outputs, opts = {}, set(), None
    hashed = False
    for line in cmd.split("\n"):
        line = line.strip(" \t\r")
        if not line:
            continue
        assign = _SET.fullmatch(line)
        run = _RUN.fullmatch(line)
        digest = _HASH.fullmatch(line)
        if assign:
            key = assign[1].lower()
            require(key not in variables and key not in outputs, "Reassigned PowerShell variable.")
            variables[key] = _path_value(assign[2] + assign[3] + assign[2], {})
        elif run or digest:
            key = (run or digest)[1]
            if key:
                key = key.lower()
                require(key not in variables and key not in outputs, "Reassigned PowerShell variable.")
                outputs.add(key)
            if digest:
                check_path(_path_value(digest[3], variables), file=True)
                hashed = True
                continue
            require(opts is None, "Only one project script per verification call.")
            invocation = re.sub(r"(?i)\s*\|\s*Out-String$", "", run[2])
            invocation = re.sub(r"\s+2>&1$", "", invocation)
            require(not re.search(r"[<>|;&]", invocation), "Only a final 2>&1 stderr merge is supported.")
            words = _WORD.findall(invocation)
            require("".join(invocation.split()) == "".join("".join(words).split()), "Malformed script arguments.")
            opts = _script(words, variables, check_path, external)
        else:
            output = _FILTER.fullmatch(line) or _PRINT.fullmatch(line)
            require(output and output[1].lower() in outputs, "Unsupported PowerShell verification statement.")
    require(opts is not None or hashed, "Missing a verification command.")
    return {"operation": "project verification", "script_parameters": opts,
            "plan_read": bool(opts and "-planpath" in opts), "new_session_report": bool(opts and "-reportpath" in opts)}
