"""Validate a literal Pester generator and its write/launch pairs without evaluating PowerShell."""
import hashlib
import re
import shutil
from pathlib import Path

from serve.api.review_commands import require
from serve.api.review_drivers import _hosts
from serve.api.review_powershell import _committed

_GENERATOR = r"""$suitesCmd = {
param($names)
$paths = ($names | ForEach-Object { (Join-Path $repo ('tests\' + $_ + '.Tests.ps1')) })
'Import-Module Pester -MinimumVersion 5.0 -Force; $c = New-PesterConfiguration; $c.Run.Path = @(' + (($paths | ForEach-Object { "'" + ($_ -replace "'", "''") + "'" }) -join ',') + '); $c.Run.PassThru = $true; $c.Output.Verbosity = ''None''; $r = Invoke-Pester -Configuration $c; Write-Output ("PESTER " + $r.PassedCount + " " + $r.FailedCount + " " + $r.SkippedCount)'
}"""
_CALL = r"& \$suitesCmd @\(('[A-Za-z0-9_-]+'(?:, *'[A-Za-z0-9_-]+'){0,15})\)"
_SAVE = re.compile(r'Set-Content -Path "\$sp[/\\]([\w.-]+\.ps1)" -Value (.+) -Encoding UTF8')
_LAUNCH = re.compile(r'\$([sf][57]line) = \[string\]\((pwsh -NoProfile -NonInteractive|'
                     r'powershell -NonInteractive -NoProfile -ExecutionPolicy Bypass)'
                     r' -File "\$sp[/\\]([\w.-]+\.ps1)" \| Select-String -Pattern \'PESTER\'\)')
_RESULT = re.compile(r'\[IO\.File\]::WriteAllText\("\$sp[/\\]([\w.-]+\.txt)", \$(\w+)\.Trim\(\) \+ "\x60n"\)')


def committed(path, root):
    require(path.stat().st_size <= 256 * 1024, "Project script exceeds the review limit.")
    data = path.read_bytes()
    _committed(path, root, data.decode("utf-8-sig").replace("\r\n", "\n"))
    return hashlib.sha256(data).hexdigest()


def pester(tree, root, check, output):
    """Only direct top-level calls to the immutable generator may produce test scripts."""
    hosts = _hosts(Path(shutil.which("powershell") or ""))
    generator = family = None
    runs, tests, covered = [], {}, set()
    top = tree["top"]
    for index, (line, end, text) in enumerate(top):
        if line in covered:
            continue
        if text.startswith("$suitesCmd ="):
            actual = "\n".join(part.strip() for part in text.splitlines())
            require(not generator and actual == _GENERATOR, f"Line {line}: unverified Pester generator.")
            generator = line
            covered.update(range(line, end + 1))
            continue
        if text.startswith("$fmCmd ="):
            match = re.fullmatch(r"\$fmCmd = " + _CALL, text)
            require(generator and not family and match, f"Line {line}: expected literal Pester family names.")
            family = match[1]
            covered.add(line)
            continue
        if not text.startswith("Set-Content"):
            continue
        save = _SAVE.fullmatch(text)
        require(generator and save and index + 2 < len(top) and len(runs) < 8,
                f"Line {line}: expected a bounded Pester write and launch.")
        call = re.fullmatch(r"\(" + _CALL + r"\)", save[2])
        names = family if save[2] == "$fmCmd" else call and call[1]
        require(names, f"Line {line}: expected a literal test list or validated family.")
        launch_line, _, invocation = top[index + 1]
        report_line, _, report = top[index + 2]
        launch, result = _LAUNCH.fullmatch(invocation), _RESULT.fullmatch(report)
        require(launch and launch[3] == save[1], f"Line {launch_line}: generated script and launch differ.")
        require(result and result[2] == launch[1], f"Line {report_line}: expected a new Pester result file.")
        paths = []
        for name in re.findall(r"'([^']+)'", names):
            path = check(f"tests/{name}.Tests.ps1", file=True, script=True)
            require(len(name) <= 96 and (name in tests or len(tests) < 32), f"Line {line}: too many or oversized test names.")
            if name not in tests:
                tests[name] = committed(path, root)
            paths.append(name + ".Tests.ps1")
        output(save[1], "new_script")
        output(result[1], "report")
        runs.append({"host": hosts[int(launch[2].startswith("pwsh"))], "tests": paths,
                     "script": save[1], "result": result[1]})
        covered.update((line, launch_line, report_line))
    require(runs, "No validated Pester launch found.")
    # Never skip an unrelated statement sharing a line with a validated block.
    for start, end, text in top:
        if start in covered:
            require(sum(a <= start <= b for a, b, _ in top) == 1,
                    f"Line {start}: extra statement on a Pester line.")
    return covered, runs, tests
