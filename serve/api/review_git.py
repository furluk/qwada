"""Read-only Git checks for index-only resets and guarded local commits."""
import hashlib
import os
import re
import shutil
import subprocess
from pathlib import Path

from serve.api.review_commands import PolicyError, require


def _state(root):
    """Inspect the whole worktree index, including intent-to-add and conflicts."""
    git = shutil.which("git")
    require(git and not Path(git).resolve().is_relative_to(root), "Need Git outside the project.")
    require(not any(os.getenv(k) for k in ("GIT_DIR", "GIT_WORK_TREE", "GIT_INDEX_FILE", "GIT_COMMON_DIR")),
            "Cannot verify a redirected Git index.")

    def read(*args):
        try:
            return subprocess.run([git, "--no-optional-locks", "--no-lazy-fetch", "--no-replace-objects",
                                   "-c", "core.fsmonitor=false", *args], cwd=root, timeout=2, check=True,
                                  stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                                  creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)).stdout.decode("utf-8")
        except (OSError, subprocess.SubprocessError, UnicodeError) as exc:
            raise PolicyError("Could not verify the local Git index.") from exc

    info = read("rev-parse", "--show-toplevel", "--absolute-git-dir", "--verify", "HEAD").splitlines()
    require(len(info) == 3 and Path(info[0]).resolve() == root, "Git review requires the worktree root.")
    git_dir = Path(info[1])
    require(not any((git_dir / marker).exists() for marker in (
        "index.lock", "MERGE_HEAD", "CHERRY_PICK_HEAD", "REVERT_HEAD", "REBASE_HEAD",
        "rebase-merge", "rebase-apply", "sequencer", "BISECT_START")), "Git operation or index lock in progress.")
    index = git_dir / "index"

    def snapshot():
        try:
            stat = index.stat()
        except OSError as exc:
            raise PolicyError("Cannot inspect Git index.") from exc
        return stat.st_ino, stat.st_size, stat.st_mtime_ns

    before = snapshot()
    entries = read("status", "--porcelain=v1", "-z", "--no-renames", "--untracked-files=no",
                   "--ignore-submodules=none").split("\0")
    status = {line[3:]: line[:2] for line in entries if line}
    require(not any("U" in xy or xy in ("AA", "DD", " A") for xy in status.values()),
            "Unmerged or intent-to-add entries require manual review.")
    staged = read("diff", "--cached", "--name-only", "-z", "--no-renames", "--no-ext-diff",
                  "--no-textconv", "--ita-visible-in-index", "--ignore-submodules=none", "HEAD", "--")
    require({p for p in staged.split("\0") if p} == {p for p, xy in status.items() if xy[0] != " "},
            "Inconsistent Git index during review.")
    require(before == snapshot(), "Git index changed while inspecting it.")
    return info[2], status, before


def _fingerprints(root, names):
    """Check for a change during inference without sending file contents to the reviewer."""
    result = {}
    for name in names:
        path = root / name
        require(path.stat().st_size <= 16 * 1024 * 1024, "Large files require manual review.")
        result[name] = hashlib.sha256(path.read_bytes()).hexdigest()
    return result


def _paths(names, check_path):
    require(0 < len(names) <= 32 and len(set(names)) == len(names), "Expected distinct individual Git paths.")
    for name in names:
        require(re.fullmatch(r"[\w][\w./ -]*", name) and all(part not in ("", ".", "..") for part in name.split("/")),
                "Use literal project-relative files without Git pathspec patterns.")
        check_path(name, file=True)
    return sorted(names)


def reset(words, task, check_path):
    paths = []
    if len(words) > 2:
        require(words[2] == "--", "Reset options and revision changes require manual approval.")
        paths = _paths(words[3:], check_path)
    head, status, index = _state(check_path("."))
    staged = {p for p, xy in status.items() if xy[0] != " "}
    if paths:
        require(set(paths) <= staged, "Scoped reset requires individual staged files.")
        require(re.search(r"(?i)\b(?:unstage|reset)\b", task) and
                not re.search(r"(?i)\b(?:not|never|don['’]t|without|avoid|explain|describe|why)\b", task),
                "Scoped unstaging needs an explicit user request.")
    else:
        require(not staged, "Plain git reset would unstage existing changes.")
    return {"operation": "index-only git reset", "head": head, "paths": paths, "_snapshot": index,
            "index_empty": not staged, "unstaged_by_reset": sorted(staged.intersection(paths))}


def _lines(source):
    require(source.isascii() and not re.search(r"[\x00-\x08\x0b-\x1f\x7f]", source),
            "Guard script requires plain text with unambiguous line endings.")
    require(not re.search(r"(?im)^\s*#\s*requires\b", source), "PowerShell module directives require manual review.")
    return [line.strip() for line in source.split("\n") if line.strip() and not line.strip().startswith("#")]


# Accept only data formatting, simple abort guards and the fixed Git sequence.
# No PowerShell evaluation or arbitrary statements are used to understand a script.
_FORMAT = {
    '$raw = $raw.Replace("\x60r\x60n", "\x60n").Replace("\x60n", "\x60r\x60n")',
    'if (-not $raw.EndsWith("\x60r\x60n")) { $raw += "\x60r\x60n" }',
    '$paras = ($raw -split "\x60r?\x60n\x60r?\x60n")',
    "if ($paras.Count -ne 2) { throw ('paras ' + $paras.Count) }",
    "$p0 = $paras[0]",
    "if (-not $raw.Contains(\"\x60r\x60n\x60r\x60nCo-Authored-By\")) { throw 'BLANK before trailer' }",
    "Write-Output ('HEAD-OK ' + $head)",
    "Write-Output ('STAGED-OK ' + ($staged -join ','))",
}
_GUARD = re.compile(r"""if \(\$(?:raw|paras\[1\]|p0|full|subj) -(?:match|notmatch|notlike) '[^']*'\) """
                    r"""\{ throw (?:'[^']*'|\('[^']*' \+ \$Matches\[0\]\)) \}""")
_READBACK = {
    "$newHead = (git -C $repo rev-parse --short HEAD).Trim()",
    "$subj = [string](git -C $repo log -1 --format=%s)",
    '$full = [string]::Join("\x60n", @(git -C $repo log -1 --format=%B))',
    "$status = @(git -C $repo status --porcelain)",
    "if ($bad.Count) { throw ('STATUS-DIRTY ' + ($bad -join ' | ')) }",
}


def _guard_plan(source, root, pad, check_path):
    lines = iter(_lines(source))

    def take(pattern):
        result = re.fullmatch(pattern, next(lines, ""))
        require(result, "Unrecognized guarded commit statement. Manual review required.")
        return result

    def exact(line):
        take(re.escape(line))

    def skip_checks():
        for line in lines:
            if line in _FORMAT or _GUARD.fullmatch(line) or re.fullmatch(r"Write-Output '[^']*'", line):
                continue
            return line

    exact("$ErrorActionPreference = 'Stop'")
    repo = take(r"\$repo = '([^']+)'")[1]
    scratch = take(r"\$sp = '([^']+)'")[1]
    require(Path(repo) == root and Path(scratch) == pad and not re.search(r"[*?\[\]]", repo + scratch),
            "Guarded commit workspace or scratchpad mismatch.")
    msg = take(r'\$msgSrc = "\$sp[/\\]([\w.-]+\.txt)"')[1]
    out = take(r'\$msg = "\$sp[/\\]([\w.-]+\.txt)"')[1]
    exact("$raw = [IO.File]::ReadAllText($msgSrc)")
    require(skip_checks() == "[IO.File]::WriteAllText($msg, $raw, (New-Object Text.UTF8Encoding($false)))",
            "Only the normalized commit message may be written.")
    require(skip_checks() == "$head = (git -C $repo rev-parse --short HEAD).Trim()", "Missing HEAD check.")
    expected = take(r"if \(-not \$head\.StartsWith\('([0-9a-f]{7,64})'\)\) \{ throw \('HEAD ' \+ \$head\) \}")[1]
    require(skip_checks() == "$null = git -C $repo reset", "Only a plain index reset is eligible.")
    files = _paths(take(r"\$null = git -C \$repo add -- ([\w./ -]+)")[1].split(), check_path)
    exact('$staged = @(git -C $repo diff --cached --name-only | ForEach-Object { ("$_").Trim() } | Where-Object { $_ })')
    want = take(r"\$want = @\(('[\w./-]+'(?:, '[\w./-]+')*)\)")[1]
    require(sorted(re.findall(r"'([^']+)'", want)) == files, "Stage guard and git add paths differ.")
    exact("if ($staged.Count -ne " + str(len(files)) + ") {")
    exact("$null = git -C $repo reset")
    exact("throw ('STAGED-COUNT ' + ($staged -join ','))")
    exact("}")
    exact("$diff = @(Compare-Object $staged $want)")
    exact("if ($diff.Count -gt 0) {")
    exact("$null = git -C $repo reset")
    exact("throw ('STAGED-DIFF ' + (($diff | ForEach-Object { $_.SideIndicator + ($_ | Out-String).Trim() }) -join ' '))")
    exact("}")
    require(skip_checks() == "$null = git -C $repo commit -F $msg", "Expected one guarded local commit.")
    exact("if ($LASTEXITCODE -ne 0) { throw 'COMMIT-FAILED' }")
    for line in lines:
        require(line in _READBACK or _GUARD.fullmatch(line) or
                re.fullmatch(r"\$bad = @\(\$status \| Where-Object \{ \$_ -notmatch '[^']*' \}\)", line) or
                re.fullmatch(r"Write-Output \('[^']*' \+ \$newHead \+ '[^']*' \+ \$subj\.Length\)", line),
                "Unsupported command following the guarded commit.")
    return expected, files, msg, out


def guarded(path, task, check_path, external):
    require(path.stat().st_size <= 16000, "Scratchpad script too large to review.")
    source = path.read_text(encoding="utf-8-sig")
    if not source.lstrip().startswith(("#", "$ErrorActionPreference")) or "git -C $repo reset" not in source:
        raise PolicyError("Scratchpad scripts require a guarded commit with a checked git reset.")
    require(re.search(r"(?i)(?:^|\b(?:please |retry (?:the )?|approve (?:the )?|after the next |and |then ))"
                      r"(?:guarded )?commit\b", task)
            and not re.search(r"(?i)\b(?:no|not|never|don['’]t|without|avoid|inspect|explain|show|describe|why|before)\b", task),
            "A guarded git reset and commit require explicit user authorization.")
    root = check_path(".")
    expected, files, msg, out = _guard_plan(source, root, path.parent, check_path)
    message = external(str(path.parent / msg), "message")
    external(str(path.parent / out), "report")
    require(message.stat().st_size <= 16000, "Commit message too large to review.")
    text = message.read_text(encoding="utf-8-sig")
    require(text.strip() and text.isascii() and "\0" not in text, "Expected a plain text commit message.")
    head, status, index = _state(root)
    require(head.startswith(expected), "Guarded commit HEAD no longer matches.")
    require(all(xy[0] == " " for xy in status.values()), "Guarded git reset would unstage existing changes.")
    require(all(status.get(p) == " M" for p in files), "Expected tracked, modified files matching the commit guard.")
    return {"operation": "guarded local commit", "head": head, "files": files, "index_empty": True,
            "script": source, "message": text, "_snapshot": (index, _fingerprints(root, files))}
