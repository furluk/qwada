"""Review project archive reads, literal transformations and isolated test drivers.

The parser describes operations for the reviewer. It never evaluates PowerShell.
"""
import hashlib
import os
import re
import shutil
from pathlib import Path

from serve.api.review_commands import PolicyError, require
from serve.api.review_powershell import _committed, script_mutations

_LIMIT = 16000
_ARCHIVE = re.compile(r"""(?i)(?:^|['"\\/])\.claude[\\/]cl[0-9]+[\\/]""")
_NAME = r"[a-zA-Z0-9][a-zA-Z0-9_.-]*\.ps1"
_PAD = re.compile(r"\$sp\s*=\s*'([^'\r\n]+)'", re.I)
_LOAD = re.compile(r"\$(src|d)\s*=\s*\[IO\.File\]::ReadAllText\('([^'\r\n]+)'\)", re.I)
_SAVE = re.compile(rf"""\[IO\.File\]::WriteAllText\("\$sp[\\/]({_NAME})",\s*\$d,\s*"""
                   r"""\(New-Object Text\.UTF8Encoding\(\$(?:true|false)\)\)\)""", re.I)
_REPLACE = re.compile(r"""\$d\s*=\s*\$(src|d)\s+-replace\s+'([a-zA-Z0-9 _-]+)',\s*'([a-zA-Z0-9 _-]*)'""", re.I)
_LITERAL = re.compile(r"""\$d\s*=\s*\$(src|d)\.Replace\('([^']+)',\s*'([^']*)'\)""", re.I)
_READ = re.compile(r"""(?:Get-Content\s+(?:-(?:Literal)?Path\s+)?(['"])([^'"\r\n]+)\1"""
                   r"""(?:\s+-(?:Raw|TotalCount\s+\d+|Tail\s+\d+))?|"""
                   r"""\[IO\.File\]::ReadAllText\('([^']+)'\))""", re.I)
_LAUNCH = re.compile(r'pwsh(?:\.exe)? +(?:-NonInteractive +-NoProfile|-NoProfile +-NonInteractive) +'
                     r'-File +"([^"\r\n%*?\x60]+\.ps1)"', re.I)


def archive_path(root, raw, target):
    path = root / Path(raw)
    require(path.is_relative_to(root), "Archive must belong to this project.")
    parts = path.relative_to(root).parts
    require(len(parts) >= 3 and parts[0].lower() == ".claude" and re.fullmatch(r"cl[0-9]+", parts[1], re.I)
            and path.suffix.lower() in {".ps1", ".txt", ".md", ".log", ".tsv", ".csv", ".json", ".pdf"}
            and not any(p.lower().split(".")[0] in {"settings", "credentials", "hooks"} for p in parts[2:]),
            "Only data and scripts in a numbered project archive can be read.")
    return target(root, raw, file=True, archive=True)


def _lines(text):
    require(not re.search(r"[\x00-\x08\x0b\x0c\x0e-\x1f]|\r(?!\n)|[\u0085\u2018-\u201f\u2028\u2029]", text),
            "Unsupported PowerShell control character or quotation mark.")
    require(not re.search(r"(?im)^\s*#\s*requires\b", text), "PowerShell directives require manual review.")
    return [line.strip() for line in text.replace("\r\n", "\n").split("\n") if line.strip()]


def _literal_path(value):
    require(re.fullmatch(r"(?:[a-zA-Z]:)?[\w .\\/#{}!-]+", value) and not value.startswith(("//", "\\\\")),
            "Only literal local paths may be used.")
    return value


def _script_text(path):
    require(path.stat().st_size <= _LIMIT, "Script exceeds the local review limit.")
    try:
        return path.read_bytes().decode("utf-8-sig")
    except UnicodeError as exc:
        raise PolicyError("Script must be UTF-8.") from exc


def _diagnostic(line, filename):
    """Allow data-only readback on the new file, never a second arbitrary statement."""
    if re.fullmatch(r"Write-Output '[^']*'", line, re.I):
        return True
    read = rf'\(Get-Content "\$sp[\\/]{re.escape(filename)}" -TotalCount \d+ \| Select-Object -Last 1\)'
    terms = (r"'[^']*'", r"\(\[regex\]::Matches\(\$d,\s*'[a-zA-Z0-9 _-]+'\)\.Count\)",
             r'\(\(\$d -split "(?:\x60r\??)?\x60n"\)\[\d+\]\.Trim\(\)\)', read)
    return all(any(re.fullmatch(pattern, term, re.I) for pattern in terms) for term in re.split(r"\s+\+\s+", line))


def _parse_clone(cmd):
    lines = _lines(cmd)
    require(3 <= len(lines) <= 24, "Expected a bounded PowerShell archive copy.")
    pad, load = _PAD.fullmatch(lines[0]), _LOAD.fullmatch(lines[1])
    require(pad and load, "Expected a scratchpad assignment and one literal archive read.")
    directory, source = _literal_path(pad[1]), _literal_path(load[2])
    variable = load[1].lower()
    edits = []
    for i, line in enumerate(lines[2:], 2):
        save = _SAVE.fullmatch(line)
        if save:
            require(variable == "d" and all(_diagnostic(item, save[1]) for item in lines[i + 1:]),
                    "Unsupported script verification or additional command.")
            return source, str(Path(directory) / save[1]), edits
        substitution = _REPLACE.fullmatch(line)
        match = substitution or _LITERAL.fullmatch(line)
        require(match and match[1].lower() == variable, "Only sequential literal text replacements are allowed.")
        edits.append(("replace" if substitution else "literal", match[2], match[3]))
        variable = "d"
    raise PolicyError("Expected a single scratchpad script write.")


def clone_effect(cmd):
    """Readback formatting does not make a refused write a different action."""
    if not _ARCHIVE.search(cmd) or "writealltext" not in cmd.lower():
        return None
    try:
        source, destination, edits = _parse_clone(cmd)
        return {"archive": source, "destination": destination, "edits": edits}
    except PolicyError:
        return None


def new_script(raw, source, check_path, external):
    path = external(raw, "new_script")
    require(re.fullmatch(_NAME, path.name, re.I), "Expected a literal script filename.")
    require(source.strip() and len(source.encode("utf-8")) <= _LIMIT, "Expected a bounded, nonempty script.")
    script_mutations(source)
    require(not re.search(r"(?i)\b(?:Invoke-Expression|iex|Invoke-WebRequest|Invoke-RestMethod|curl|"
                          r"Remove-Item|Start-BitsTransfer|EncodedCommand|Set-ExecutionPolicy)\b|"
                          r"(?:https?|ftp)://|\$\(\s*&", source), "Script requires manual inspection of side effects.")
    scope = {"operation": "create session script", "destination": path.name, "source": source,
             "execution": False}
    if "$suitesCmd" in source:
        from serve.api.review_attest import inspect
        plan = inspect(path, source, check_path, external)
        scope.update({k: v for k, v in plan.items() if k not in {"operation", "script", "source"}})
    elif re.search(r"(?i)\bStart-Process\b", source):
        scope["driver"] = _validate_driver(source, path, check_path, external)
    elif not all(line.startswith("#") or re.fullmatch(r"Write-Output '[^']*'", line, re.I)
                 for line in _lines(source)):
        from serve.api.review_reports import Report
        scope["report"] = Report(path, check_path, external, launch=False).analyze(source)
    return scope


def archive_command(cmd, check_path, external):
    if "Copy-Item" in cmd and "$dst" in cmd and ".claude" in cmd:
        from serve.api.review_archive import create_archive
        lines = _lines(cmd)
        require(len(lines) >= 3, "Incomplete project archive command.")
        return create_archive(lines, external)
    if not _ARCHIVE.search(cmd):
        return None
    read = _READ.fullmatch(cmd.strip())
    if read:
        require(len(_lines(cmd)) == 1 and (not read[3] or Path(read[3]).is_absolute()),
                "Expected one archive read. ReadAllText needs an absolute project path.")
        external(_literal_path(read[2] or read[3]), "archive")
        return {"operation": "read project archive"}
    source, destination, edits = _parse_clone(cmd)
    require(Path(source).is_absolute(), "ReadAllText needs an absolute project path.")
    path = external(source, "archive")
    require(path.suffix.lower() == ".ps1", "Expected an archived PowerShell script.")
    text = _script_text(path)
    for kind, old, new in edits:
        if kind == "replace":
            require(text.isascii(), "Use literal Replace for non-ASCII source.")
            count = len(re.findall(re.escape(old), text, re.I))
        else:
            count = text.count(old)
        require(len(text) + count * (len(new) - len(old)) <= _LIMIT, "Expanded script exceeds the review limit.")
        text = re.sub(re.escape(old), lambda _: new, text, flags=re.I) if kind == "replace" else text.replace(old, new)
    if re.search(r"(?i)\bGet-Content\b", cmd):
        external(destination, "readback")
    scope = new_script(destination, text, check_path, external)
    scope["archive"] = path.name
    return scope


def _installed_pwsh(modern, programs):
    if modern.name.lower() != "pwsh.exe" or not modern.is_file():
        return False
    alias = Path.home() / "AppData/Local/Microsoft/WindowsApps/pwsh.exe"
    if modern == alias:
        return getattr(modern.lstat(), "st_reparse_tag", None) == 0x8000001B  # App execution alias
    resolved = modern.resolve()
    if resolved.is_relative_to(programs / "PowerShell"):
        return resolved == modern
    apps = programs / "WindowsApps"
    if resolved != modern or not resolved.is_relative_to(apps):
        return False
    package = resolved.relative_to(apps).parts[0]
    return (package.lower().startswith("microsoft.powershell_") or
            resolved.parent.name.lower() == "powershell")


def _hosts(legacy):
    """Only the system Windows host and an installed PowerShell 7, never project binaries."""
    found = shutil.which("pwsh")
    require(os.name == "nt" and found and "SystemRoot" in os.environ and "ProgramFiles" in os.environ,
            "Need both local Windows PowerShell hosts.")
    expected = Path(os.environ["SystemRoot"]) / "System32/WindowsPowerShell/v1.0/powershell.exe"
    modern = Path(found)
    programs = Path(os.environ["ProgramFiles"])
    require(legacy == expected and expected.is_file() and expected.resolve() == expected
            and _installed_pwsh(modern, programs),
            "Unexpected PowerShell executable.")
    return [str(expected), str(modern)]


# A closed grammar for the two-host runner. Consume the entire function body,
# including redirection, and both call sites. Only the two output names vary.
_WALK = r"""function Walk($name, $exe, $extra) {
$p = Start-Process -FilePath $exe -ArgumentList (@('-NonInteractive', '-ExecutionPolicy', 'Bypass', '-NoProfile', '-File', $suite, '-OutDir', (Join-Path $sp $name)) + $extra) -NoNewWindow -PassThru -RedirectStandardOutput (Join-Path $sp ($name + '-out.txt')) -RedirectStandardError (Join-Path $sp ($name + '-err.txt'))
Write-Output ($name + '-PID ' + $p.Id)
$p.WaitForExit()
Write-Output ($name + '-EXIT ' + $p.ExitCode)
return $p.ExitCode
}"""
_SUMMARY = r"""$passed = 0; $failed = 0; $skipped = 0
$res = @(Get-ChildItem (Join-Path $sp 'OUTPUT') -Filter 'result-*.tsv' -ErrorAction SilentlyContinue)
foreach ($f in $res) {
foreach ($line in [IO.File]::ReadAllLines($f.FullName)) {
$p = $line -split "`t"
if ($p[0] -eq 'SUMMARY') { $passed += [int]$p[1]; $failed += [int]$p[2]; $skipped += [int]$p[3] }
}
}
Write-Output ('51-SUMS ' + $res.Count + ' results, passed ' + $passed + ' failed ' + $failed + ' skipped ' + $skipped)"""
_TIMING = r"Write-Output ('TIMINGS-PHASE ' + (Get-FileHash (Join-Path $repo 'tests\tools\suite-timings.tsv') -Algorithm SHA256).Hash.Substring(0,12))"


def _validate_driver(source, path, check_path, external):
    # Keep comments on separate physical lines. Only fold the known continuation.
    source = re.sub(r"-PassThru \x60\r?\n[ \t]+(?=-RedirectStandardOutput )", "-PassThru ", source)
    require(source.isascii(), "Driver must use unambiguous ASCII syntax.")
    lines = [s for s in _lines(source) if not s.startswith("#")]
    require(len(lines) >= 9 and lines[0] == "$ErrorActionPreference = 'Continue'",
            "Unsupported test driver preamble.")
    root = check_path(".")
    for line, key, expected in zip(lines[1:3], ("repo", "sp"), (root, path.parent)):
        match = re.fullmatch(rf"\${key} = '([^']+)'", line)
        require(match and not re.search(r"\s", match[1]) and Path(_literal_path(match[1])) == expected,
                "Driver must use this project and session with unambiguous child arguments.")
    legacy = re.fullmatch(r"\$ps51 = '([^']+)'", lines[3])
    require(legacy and lines[4] == "$pwsh = (Get-Command pwsh).Source"
            and lines[5] == r"$suite = Join-Path $repo 'scripts\Invoke-Suite.ps1'",
            "Unexpected test host or entry point.")
    hosts = _hosts(Path(_literal_path(legacy[1])))
    dirs = re.fullmatch(r"foreach \(\$d in @\('([A-Za-z0-9][\w-]*)', '([A-Za-z0-9][\w-]*)'\)\) "
                        r"\{ New-Item -ItemType Directory -Force \(Join-Path \$sp \$d\) \| Out-Null \}", lines[6])
    require(dirs and dirs[1].lower() != dirs[2].lower(), "Expected two distinct new output directories.")
    first, second = dirs.groups()
    body = "\n".join(lines[7:])
    walk = _WALK if "'-ExecutionPolicy'" in body else _WALK.replace("'-ExecutionPolicy', 'Bypass', ", "")
    expected = [walk]
    timings = _TIMING.replace("PHASE", "PRE") in lines
    if timings:
        expected.append(_TIMING.replace("PHASE", "PRE"))
    expected.append(f"$e1 = Walk '{first}' $ps51 @()")
    if "$passed = 0; $failed = 0; $skipped = 0" in lines:
        expected.append(_SUMMARY.replace("'OUTPUT'", f"'{first}'"))
    expected.append(f"$e3 = Walk '{second}' $pwsh @()")
    if timings:
        expected.append(_TIMING.replace("PHASE", "POST"))
    if re.fullmatch(r"Write-Output '[A-Za-z0-9 _-]+'", lines[-1]):
        expected.append(lines[-1])
    require(body == "\n".join(expected), "Unsupported test driver arguments, redirection or additional operations.")
    for name in (first, second):
        external(str(path.parent / name), "output_dir")
        for suffix in ("-out.txt", "-err.txt"):
            external(str(path.parent / (name + suffix)), "report")
    if timings:
        check_path("tests/tools/suite-timings.tsv", file=True)
    suite = check_path("scripts/Invoke-Suite.ps1", file=True)
    require(suite.stat().st_size <= 256 * 1024, "Project suite is too large to review.")
    content = suite.read_text(encoding="utf-8-sig")
    _committed(suite, root, content)
    return {"hosts": hosts, "suite": str(suite), "suite_sha256": hashlib.sha256(content.encode()).hexdigest(),
            "output_directories": [first, second], "log_suffixes": ["-out.txt", "-err.txt"]}


def launch_path(cmd):
    lines = _lines(cmd)
    if len(lines) not in (1, 2):
        return None
    launch = _LAUNCH.fullmatch(lines[-1])
    if not launch:
        return None
    raw = launch[1]
    if len(lines) == 2:
        pad = _PAD.fullmatch(lines[0])
        name = re.fullmatch(rf"\$sp[\\/]({_NAME})", raw, re.I)
        if not (pad and name):
            return None
        raw = str(Path(_literal_path(pad[1])) / name[1])
    if not re.search(r"(?i)[/\\]scratchpad[/\\]", raw):
        return None
    return _literal_path(raw)


def driver_command(cmd, check_path, external):
    raw = launch_path(cmd)
    if not raw:
        return None
    path = external(raw, "script")
    source = _script_text(path)
    if "git -C $repo reset" in source or "git -C $repo commit --amend" in source:
        return None  # Only the guarded Git parser may authorize these launches.
    script_mutations(source)
    if "$suitesCmd" in source:
        from serve.api.review_attest import inspect
        return inspect(path, source, check_path, external)
    if not re.search(r"(?i)\bStart-Process\b", source):
        from serve.api.review_reports import Report
        report = Report(path, check_path, external, launch=True).analyze(source)
        return {"operation": "run session report", "script": str(path), "source": source, "report": report}
    return {"operation": "run test driver", "source": source,
            "driver": _validate_driver(source, path, check_path, external)}
