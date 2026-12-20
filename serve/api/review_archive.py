"""Validate one guarded, flat archive of local session artifacts. Never execute the copy."""
import hashlib
import re
import stat

from serve.api.review_commands import require


_COPY = """if (Test-Path $dst) { Write-Output 'ARCHIVE-DIR-EXISTS-ABORT'; exit 1 }
New-Item -ItemType Directory $dst | Out-Null
Get-ChildItem $sp -File -Filter 'PREFIX*' | Copy-Item -Destination $dst
foreach ($arm in @('PREFIX-pair51','PREFIX-pair7')) {
Get-ChildItem (Join-Path $sp $arm) -File | ForEach-Object { Copy-Item $_.FullName -Destination (Join-Path $dst ($arm + '_' + $_.Name)) }
}
$flat = @(Get-ChildItem $dst -File).Count
$dirs = @(Get-ChildItem $dst -Directory).Count
Write-Output ('ARCHIVE-FLAT files=' + $flat + ' dirs=' + $dirs)
$missing = @()
foreach ($must in @(REQUIRED)) { if (-not (Test-Path (Join-Path $dst $must))) { $missing += $must } }
Write-Output ('ARCHIVE-SPOT missing=' + ($missing -join ','))"""
_NAME = r"[a-zA-Z0-9][a-zA-Z0-9_-]*\.(?:txt|md|log|tsv|csv|json|pdf|ps1)"


def _local(path):
    info = path.lstat()
    require(not stat.S_ISLNK(info.st_mode) and not (
        getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT),
        "Linked archive path.")
    return info


def _directory(path):
    info = _local(path)
    require(stat.S_ISDIR(info.st_mode), "Expected an archive directory.")
    return info.st_dev, info.st_ino


def _manifest(pad, prefix, required, external):
    """Account for every file selected by the wildcard and both flattened directories."""
    files = {}
    directories = []
    total = 0
    for arm in ("", prefix + "-pair51", prefix + "-pair7"):
        folder = pad / arm
        directories.append(_directory(folder))
        for path in folder.iterdir():
            if not arm and not path.name.lower().startswith(prefix):
                continue
            info = _local(path)
            if stat.S_ISDIR(info.st_mode):
                continue
            require(stat.S_ISREG(info.st_mode) and not (
                getattr(info, "st_file_attributes", 0) & (stat.FILE_ATTRIBUTE_HIDDEN | stat.FILE_ATTRIBUTE_SYSTEM)),
                "Expected a visible regular archive file.")
            require(re.fullmatch(_NAME, path.name) and (arm or path.name.startswith(prefix + "-"))
                    and path.name.split(".")[0].lower() not in {"settings", "hooks", "credentials"}
                    and not re.search(r"(?i)api[_-]?key|access[_-]?token", path.name),
                    "Unexpected archive source filename or type.")
            external(str(path), "archive_input")
            name = arm + "_" + path.name if arm else path.name
            require(name.lower() not in files, "Flattened archive filenames collide.")
            total += info.st_size
            require(len(files) < 512 and total <= 64 * 1024 * 1024, "Archive too large for local review.")
            digest = hashlib.sha256()
            with path.open("rb") as stream:
                while chunk := stream.read(1024 * 1024):
                    digest.update(chunk)
                    require(stream.tell() <= info.st_size, "Archive input changed during review.")
                require(stream.tell() == info.st_size, "Archive input changed during review.")
            files[name.lower()] = (name, info.st_dev, info.st_ino, info.st_size, digest.digest())
    require(all(name.lower() in files for name in required), "Missing required archive artifact.")
    return files, directories, total


def create_archive(lines, external):
    """Accept the complete guarded sequence with a literal numbered destination."""
    pad = re.fullmatch(r"\$sp = '([^']+)'", lines[0])
    dest = re.fullmatch(r"\$dst = '([^']+[\\/]\.claude[\\/](cl[0-9]+))'", lines[1])
    require(pad and dest and not re.search(r"[*?\[\]\x60]", pad[1] + dest[1]),
            "Expected literal session and numbered archive paths.")
    prefix = dest[2]
    expected = _COPY.replace("PREFIX", prefix)
    before, after = expected.split("REQUIRED")
    body = "\n".join(lines[2:])
    require(body.startswith(before) and body.endswith(after), "Unrecognized archive copy or guard.")
    names = body[len(before):-len(after)]
    require(re.fullmatch(rf"'{prefix}-{_NAME}'(?:,'{prefix}-{_NAME}')*", names),
            "Expected literal archive verification names.")
    source = external(pad[1], "archive_pad")
    destination = external(dest[1], "archive_destination")
    parent = _directory(destination.parent)
    require(not any(p.name.lower() == prefix for p in destination.parent.iterdir()),
            "Refusing to overwrite an existing project archive.")
    files, directories, total = _manifest(source, prefix, names[1:-1].split("','"), external)
    return {"operation": "create project archive", "archive": prefix, "new_directory": str(destination),
            "files": len(files), "bytes": total, "source": "current session scratchpad",
            "flattened": [prefix + "-pair51", prefix + "-pair7"], "_snapshot": (parent, directories, files)}
