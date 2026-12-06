"""
PID-file helpers for the simulation process (v1.18.0).

``src.main`` writes ``logs/sim.pid`` while it runs; the dashboard uses it to
detect / stop that specific process. Replaces the old ``wmic`` cleanup (``wmic``
is not available on current Windows). No process-list enumeration.
"""

from __future__ import annotations

import os
import signal
import subprocess
import sys
from typing import Optional

PID_FILE = os.path.join("logs", "sim.pid")


def write_pid(path: str = PID_FILE, pid: Optional[int] = None) -> None:
    parent = os.path.dirname(path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write(str(os.getpid() if pid is None else pid))


def clear_pid(path: str = PID_FILE, pid: Optional[int] = None) -> None:
    """Remove the PID file if it still belongs to ``pid`` (default: this process)."""
    owner = os.getpid() if pid is None else pid
    if read_pid(path) == owner:
        try:
            os.remove(path)
        except OSError:
            pass


def read_pid(path: str = PID_FILE) -> Optional[int]:
    try:
        with open(path, encoding="utf-8") as f:
            value = int(f.read().strip())
        return value if value > 0 else None
    except (OSError, ValueError):
        return None


def is_running(pid: Optional[int]) -> bool:
    if not pid or pid <= 0:
        return False
    if sys.platform == "win32":
        import ctypes

        PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
        STILL_ACTIVE = 259
        kernel32 = ctypes.windll.kernel32
        handle = kernel32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, False, int(pid))
        if not handle:
            return False
        try:
            code = ctypes.c_ulong()
            if not kernel32.GetExitCodeProcess(handle, ctypes.byref(code)):
                return False
            return code.value == STILL_ACTIVE
        finally:
            kernel32.CloseHandle(handle)
    try:
        os.kill(int(pid), 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def terminate(pid: Optional[int]) -> bool:
    """Stop exactly ``pid`` (and its children on Windows). Returns True if a stop was issued."""
    if not is_running(pid):
        return False
    try:
        if sys.platform == "win32":
            subprocess.run(
                ["taskkill", "/PID", str(int(pid)), "/T", "/F"],
                capture_output=True,
                check=False,
            )
        else:
            os.kill(int(pid), signal.SIGTERM)
        return True
    except Exception:
        return False
