"""Windows: make room in the RAM for a large model with RAMMap, a Microsoft tool. It moves what other programs and the
system keep there to the page file. That needs administrator rights, so Windows asks the person at the PC."""
from __future__ import annotations

import io
import os
import shutil
import subprocess
import sys
import threading
import time
import urllib.request
import zipfile
from pathlib import Path

import psutil

from serve.engine.errors import ModelBusy

URL = "https://download.sysinternals.com/files/RAMMap.zip"
TOOL = "RAMMap64.exe"
# working sets, the system's working set, the modified pages (written to the page file), the standby list
STEPS = ("-Ew", "-Es", "-Em", "-Et")
DOWNLOAD_MAX = 32 << 20
WAIT_S = 180.0
WINDOWS = sys.platform == "win32"
GIB = 1 << 30
DECLINED = 1223                                         # ERROR_CANCELLED


def own_folder() -> Path:
    return Path.home() / ".cache" / "qwada" / "rammap"


def find() -> Path | None:
    """RAMMap on this PC: the one downloaded here, on the PATH, or where people unpack it."""
    env = os.environ.get
    places = [own_folder(), *(Path(p) for p in env("PATH", "").split(os.pathsep) if p and "WindowsApps" not in p)]
    system = Path(env("SystemDrive", "C:") + "\\")
    for base, pattern in ((system, "Sysinternals*"), (Path(env("ProgramFiles", system)), "*Sysinternals*"),
                          (Path(env("LOCALAPPDATA", system)) / "Microsoft/WinGet/Packages", "Microsoft.Sysinternals*"),
                          (Path.home() / "Downloads", "RAMMap*"), (Path.home() / "Downloads", "Sysinternals*")):
        try:
            places += [p for p in base.glob(pattern) if p.is_dir()]
        except OSError:
            pass
    return next((p / TOOL for p in places if (p / TOOL).is_file()), None)


def at_the_console() -> bool:
    """Whether this server runs for the person who sits at the PC, who then sees Windows' question."""
    if not WINDOWS:
        return False
    import ctypes
    from ctypes import wintypes
    k32, session = ctypes.WinDLL("kernel32"), wintypes.DWORD()
    k32.WTSGetActiveConsoleSessionId.restype = wintypes.DWORD
    return bool(k32.ProcessIdToSessionId(os.getpid(), ctypes.byref(session))) and session.value == k32.WTSGetActiveConsoleSessionId()


def signed_by_microsoft(file: Path) -> bool:
    shell = Path(os.environ.get("SystemRoot", r"C:\Windows")) / "System32/WindowsPowerShell/v1.0/powershell.exe"
    env = {k: v for k, v in os.environ.items() if k.upper() != "PSMODULEPATH"}   # another PowerShell's modules do not load here
    script = "$s = Get-AuthenticodeSignature -LiteralPath $env:QWADA_FILE; \"$($s.Status)|$($s.SignerCertificate.Subject)\""
    try:
        said = subprocess.run([str(shell), "-NoProfile", "-NonInteractive", "-Command", script], env={**env, "QWADA_FILE": str(file)},
                              capture_output=True, text=True, timeout=60, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return False
    status, _, subject = said.partition("|")
    return status == "Valid" and "O=Microsoft Corporation," in subject


def _elevated(exe: str, parameters: str, verb: str = "runas") -> int:
    """Runs a program as administrator, hidden, and waits for it: 0, or Windows' error."""
    import ctypes
    from ctypes import wintypes

    class Info(ctypes.Structure):                       # SHELLEXECUTEINFOW
        _fields_ = [("cbSize", wintypes.DWORD), ("fMask", wintypes.ULONG), ("hwnd", wintypes.HWND), ("lpVerb", wintypes.LPCWSTR),
                    ("lpFile", wintypes.LPCWSTR), ("lpParameters", wintypes.LPCWSTR), ("lpDirectory", wintypes.LPCWSTR),
                    ("nShow", ctypes.c_int), ("hInstApp", wintypes.HINSTANCE), ("lpIDList", ctypes.c_void_p),
                    ("lpClass", wintypes.LPCWSTR), ("hkeyClass", wintypes.HKEY), ("dwHotKey", wintypes.DWORD),
                    ("hIcon", wintypes.HANDLE), ("hProcess", wintypes.HANDLE)]
    shell, k32, user = ctypes.WinDLL("shell32", use_last_error=True), ctypes.WinDLL("kernel32"), ctypes.WinDLL("user32")
    user.GetForegroundWindow.restype = wintypes.HWND
    k32.WaitForSingleObject.argtypes = (wintypes.HANDLE, wintypes.DWORD)
    k32.CloseHandle.argtypes = (wintypes.HANDLE,)
    shell.ShellExecuteExW.argtypes = (ctypes.POINTER(Info),)
    # keep the process handle, finish before returning, no error window; the window in front brings the question there
    info = Info(ctypes.sizeof(Info), 0x40 | 0x100 | 0x400, user.GetForegroundWindow(), verb, exe, parameters, None, 0)
    if not shell.ShellExecuteExW(ctypes.byref(info)):
        return ctypes.get_last_error() or 1
    if info.hProcess:
        done = k32.WaitForSingleObject(info.hProcess, int(WAIT_S * 1000)) == 0
        k32.CloseHandle(info.hProcess)
        if not done:
            raise ValueError("RAMMap is still working; look at the free RAM in a moment")
    return 0


class FreeRam:
    """The page's button. `nearby`: the request comes from this PC."""

    def __init__(self, router):
        self.router, self.lock = router, threading.Lock()

    def view(self, nearby: bool) -> dict:
        """GET /v1/ram."""
        ram, pages = psutil.virtual_memory(), psutil.swap_memory()
        return {"offered": WINDOWS, "here": nearby and at_the_console(), "tool": WINDOWS and find() is not None, "busy": self.lock.locked(),
                "free": ram.available / GIB, "total": ram.total / GIB, "page_file": pages.total / GIB, "page_file_used": pages.used / GIB}

    def _allowed(self, nearby: bool) -> None:
        if not WINDOWS:
            raise ValueError("only for Windows")
        if not (nearby and at_the_console()):
            raise ValueError("only from the PC that the server runs on, because Windows asks for permission there")

    def download(self, nearby: bool) -> dict:
        """POST /v1/ram/download: RAMMap from Microsoft, checked before it is kept."""
        self._allowed(nearby)
        if not self.lock.acquire(blocking=False):
            raise ModelBusy("already under way")
        try:
            try:
                with urllib.request.urlopen(URL, timeout=30) as r:
                    data = r.read(DOWNLOAD_MAX + 1)
                if len(data) > DOWNLOAD_MAX:
                    raise ValueError("the download is larger than RAMMap")
                with zipfile.ZipFile(io.BytesIO(data)) as z:
                    parts = {n: z.read(n) for n in (TOOL, "Eula.txt") if z.getinfo(n).file_size <= DOWNLOAD_MAX}
            except (OSError, KeyError, zipfile.BadZipFile) as e:
                raise ValueError(f"RAMMap could not be downloaded: {e}") from None
            folder = own_folder()
            trial = folder.with_name("rammap.new")
            shutil.rmtree(trial, ignore_errors=True)
            trial.mkdir(parents=True)
            for name, content in parts.items():
                (trial / name).write_bytes(content)
            if TOOL not in parts or not signed_by_microsoft(trial / TOOL):
                shutil.rmtree(trial, ignore_errors=True)
                raise ValueError("the downloaded file does not have Microsoft's signature, so it was deleted")
            shutil.rmtree(folder, ignore_errors=True)
            trial.rename(folder)
        finally:
            self.lock.release()
        print(f"[server] RAMMap downloaded: {folder}", flush=True)
        return self.view(nearby)

    def free(self, nearby: bool) -> dict:
        """POST /v1/ram/free: moves other programs' memory to the page file, once the person at the PC allows it."""
        self._allowed(nearby)
        if not psutil.swap_memory().total:
            raise ValueError("Windows has no page file, so there is no place to move the memory to")
        tool = find()
        if tool is None:
            raise ValueError("RAMMap is not on this PC")
        if any(c in str(tool) for c in '"%^!&'):
            raise ValueError(f"{tool}: move RAMMap to a folder with a plain name")
        if self.router.running or any(svc.loading for svc in self.router.services):
            raise ModelBusy("a request is running or the model is loading; try again when that has ended")
        if not self.lock.acquire(blocking=False):
            raise ModelBusy("already under way")
        try:
            if not signed_by_microsoft(tool):
                raise ValueError(f"{tool} does not have Microsoft's signature")
            before = psutil.virtual_memory().available
            shell = str(Path(os.environ.get("SystemRoot", r"C:\Windows")) / "System32" / "cmd.exe")
            line = " & ".join(f'"{tool}" -accepteula {step}' for step in STEPS)     # one shell: Windows asks once
            error = _elevated(shell, f'/d /s /c "{line}"')
            if error == DECLINED:
                raise ValueError("the permission was not given, so nothing changed")
            if error:
                raise ValueError(f"Windows did not start RAMMap (error {error})")
            time.sleep(1)
            freed = (psutil.virtual_memory().available - before) / GIB
        finally:
            self.lock.release()
        print(f"[server] RAM freed: {freed:.1f} GiB", flush=True)
        return {**self.view(nearby), "freed": freed}
