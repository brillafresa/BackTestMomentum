"""
Streamlit-free run command builder for the dashboard (v1.18.0).
"""

from __future__ import annotations

from typing import List, Optional


def build_run_command(
    python_exe: str,
    mode: str,
    *,
    start_date: Optional[str] = None,
    days: Optional[int] = None,
    end_date: Optional[str] = None,
    no_fetch: bool = False,
) -> List[str]:
    """``random`` = previous dashboard behaviour (``--full``); ``fixed`` = one fixed-date run."""
    cmd = [python_exe, "-m", "src.main"]
    if mode == "random":
        return cmd + ["--full"]
    if mode != "fixed":
        raise ValueError(f"unknown run mode: {mode!r}")
    if not start_date:
        raise ValueError("fixed mode requires start_date")
    cmd += ["--start-date", str(start_date)]
    if end_date:
        cmd += ["--end-date", str(end_date)]
    else:
        cmd += ["--days", str(int(days))]
    if no_fetch:
        cmd.append("--no-fetch")
    return cmd
