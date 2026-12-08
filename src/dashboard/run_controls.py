"""
Dashboard sidebar run controls (v1.18.0): random vs fixed-date mode.

Fixed-date inputs are pre-validated with the same ``resolve_fixed_period`` the
CLI uses, so the preview here matches what ``src.main`` will run. The start
button is disabled while the input is invalid. Process control uses the PID
file written at launch (``logs/sim.pid``) instead of ``wmic``.
"""

from __future__ import annotations

import datetime as dt
import os
import subprocess
import sys
import time
from dataclasses import dataclass
from typing import Optional

import pandas as pd
import streamlit as st

from src.dashboard.run_config import build_run_command
from src.data.storage import StorageManager
from src.engine.run_process import is_running, read_pid, terminate, write_pid
from src.logic.run_period import (
    DEFAULT_FIXED_DAYS,
    DEFAULT_WARMUP_SESSIONS,
    DataBounds,
    RunPeriod,
    RunPeriodError,
    get_data_bounds,
    resolve_fixed_period,
)
from src.logic.sim_bounds import MIN_BACKTEST_START

MODE_RANDOM_LABEL = "랜덤 기간 (기존)"
MODE_FIXED_LABEL = "지정 날짜 실행"
END_BASIS_DAYS_LABEL = "기간 (영업일 수)"
END_BASIS_DATE_LABEL = "종료일"
DEFAULT_FIXED_START = dt.date(2021, 3, 4)

RUN_STARTED_AT_KEY = "run_started_at"


@dataclass(frozen=True)
class RunInputEvaluation:
    ok: bool
    period: Optional[RunPeriod] = None
    error_code: Optional[str] = None
    message: str = ""


def evaluate_run_inputs(
    mode: str,
    *,
    start=None,
    end_basis: str = "days",
    days: Optional[int] = None,
    end=None,
    bounds: Optional[DataBounds] = None,
) -> RunInputEvaluation:
    if mode == "random":
        return RunInputEvaluation(ok=True)
    try:
        period = resolve_fixed_period(
            start,
            end=end if end_basis == "end_date" else None,
            n_days=days if end_basis == "days" else None,
            bounds=bounds,
        )
    except RunPeriodError as e:
        return RunInputEvaluation(ok=False, error_code=e.code, message=e.message)
    return RunInputEvaluation(ok=True, period=period)


@st.cache_data(ttl=300, show_spinner=False)
def _load_bounds(data_dir: str) -> Optional[DataBounds]:
    return get_data_bounds(StorageManager(data_dir=data_dir))


def _clamp(value: dt.date, lo: dt.date, hi: dt.date) -> dt.date:
    return min(max(value, lo), hi)


def render_run_controls(
    *,
    root: str,
    data_dir: Optional[str] = None,
    pid_file: Optional[str] = None,
) -> None:
    data_dir = data_dir or os.path.join(root, "data")
    pid_file = pid_file or os.path.join(root, "logs", "sim.pid")

    mode_label = st.radio("실행 모드", [MODE_RANDOM_LABEL, MODE_FIXED_LABEL], key="run_mode")
    mode = "fixed" if mode_label == MODE_FIXED_LABEL else "random"

    st.caption(
        "프로덕션 기본(N2): ACCUM 90만/60만 · 슬롯 25 · 종가 −12%→익일 시가 하드스탑 · "
        "트레일 장중 ±7% (장중 −20% 가드 미적용)"
    )

    ev = RunInputEvaluation(ok=True)
    cmd_kwargs = {}
    if mode == "random":
        st.caption("기존과 동일: 랜덤 시작일 1000회 × 252일 (`--full`)")
    else:
        bounds = _load_bounds(data_dir)
        if bounds is None:
            ev = evaluate_run_inputs("fixed", start=DEFAULT_FIXED_START, days=DEFAULT_FIXED_DAYS, bounds=None)
        else:
            warmup_ready = pd.bdate_range(bounds.first, periods=DEFAULT_WARMUP_SESSIONS + 1)[-1]
            lo = max(MIN_BACKTEST_START, warmup_ready).date()
            # Widgets allow through today; incremental fetch fills cache beyond bounds.last.
            today = dt.date.today()
            hi = today
            cache_last = bounds.last.date()
            # Preview/validate as if data reaches today (main ensures refs before resolve).
            ui_bounds = DataBounds(
                first=bounds.first,
                last=max(bounds.last, pd.Timestamp(today)),
                tickers=bounds.tickers,
            )
            st.caption(
                f"선택 가능 범위: {lo} ~ {hi} "
                f"(캐시 기준일 {cache_last}, {', '.join(bounds.tickers)}; "
                f"부족한 구간은 실행 시 자동 증분)"
            )
            start = st.date_input(
                "시작일",
                value=_clamp(DEFAULT_FIXED_START, lo, hi),
                min_value=lo,
                max_value=hi,
                key="run_start_date",
            )
            basis_label = st.radio(
                "종료 기준",
                [END_BASIS_DAYS_LABEL, END_BASIS_DATE_LABEL],
                horizontal=True,
                key="run_end_basis",
            )
            st.caption(
                "로컬 data/ 캐시는 재사용하고, 종료일까지 비어 있는 구간만 자동 증분 다운로드합니다."
            )
            if basis_label == END_BASIS_DAYS_LABEL:
                days = int(
                    st.number_input(
                        "기간 (시작일 이후 영업일 수)",
                        min_value=1,
                        value=DEFAULT_FIXED_DAYS,
                        step=1,
                        key="run_days",
                    )
                )
                ev = evaluate_run_inputs(
                    "fixed", start=start, end_basis="days", days=days, bounds=ui_bounds
                )
                cmd_kwargs = {"days": days}
            else:
                # Default end: today (resolve snaps weekends back to prior Friday).
                end = st.date_input(
                    "종료일",
                    value=_clamp(today, lo, hi),
                    min_value=lo,
                    max_value=hi,
                    key="run_end_date",
                )
                ev = evaluate_run_inputs(
                    "fixed", start=start, end_basis="end_date", end=end, bounds=ui_bounds
                )
                cmd_kwargs = {"end_date": f"{end:%Y-%m-%d}"}
            # Dashboard always uses incremental fetch (never --no-fetch).
            cmd_kwargs.update(start_date=f"{start:%Y-%m-%d}")

        if ev.ok and ev.period is not None:
            st.success(ev.period.summary_ko())
        else:
            st.error(ev.message)

    pid = read_pid(pid_file)
    running = is_running(pid)
    replace = False
    if running:
        st.info(f"🟢 실행 중 (PID {pid})")
        replace = st.checkbox("기존 실행을 종료하고 새로 시작", value=False, key="run_replace")
        if st.button("⏹ 중지", key="run_stop"):
            terminate(pid)
            st.warning(f"중지됨 (PID {pid}).")
            running = False
    else:
        st.info("🔴 대기 중")
    st.caption("중지/재시작은 `logs/sim.pid`에 기록된 프로세스만 종료합니다.")

    disabled = (not ev.ok) or (running and not replace)
    if st.button("🚀 시작", key="run_start", disabled=disabled):
        if running:
            terminate(pid)
            time.sleep(1)
        cmd = build_run_command(sys.executable, mode, **cmd_kwargs)
        try:
            p = subprocess.Popen(cmd, cwd=root)
            write_pid(pid_file, p.pid)
            st.session_state[RUN_STARTED_AT_KEY] = time.time()
            st.success(f"시뮬레이션 시작: {' '.join(cmd[1:])}")
        except Exception as e:
            st.error(f"시뮬레이션 시작 실패: {e}")
