"""
Fixed-date run period resolution (v1.18.0).

Pure logic: no network, no Streamlit. Shared by the dashboard (pre-check preview)
and ``src.main`` (final check before any data collection).

Calendar is fixed to ``weekday``: only weekends snap (start -> next Monday,
end -> previous Friday). Weekday market holidays are not snapped; the
``Backtester`` already defers fills per ticker on those days.
Duration uses random-mode semantics: end = start + N business days.
"""

from __future__ import annotations

import datetime
from dataclasses import dataclass
from typing import Any, Dict, Optional, Sequence, Tuple, Union

import pandas as pd
from pandas.tseries.offsets import BDay

from src.logic.sim_bounds import MIN_BACKTEST_START

CALENDAR_WEEKDAY = "weekday"
RUN_MODE_FIXED = "fixed_date"
RUN_MODE_RANDOM = "random"
RUN_MODE_UNSPECIFIED = "unspecified"

DEFAULT_FIXED_DAYS = 252
MIN_DECISION_DAYS = 5
DEFAULT_WARMUP_SESSIONS = 200
REFERENCE_TICKERS: Tuple[str, ...] = ("VOO", "102110.KS")

_WEEKDAY_KO = ("월요일", "화요일", "수요일", "목요일", "금요일", "토요일", "일요일")

DateLike = Union[str, pd.Timestamp, datetime.date, None]


class RunPeriodError(ValueError):
    """Invalid fixed-date request. ``code`` is stable for tests / UI; message is Korean."""

    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code
        self.message = message


@dataclass(frozen=True)
class DataBounds:
    """Common data window of the reference tickers (conservative intersection)."""

    first: pd.Timestamp
    last: pd.Timestamp
    tickers: Tuple[str, ...]


@dataclass(frozen=True)
class RunPeriod:
    mode: str
    requested_start: pd.Timestamp
    requested_end: Optional[pd.Timestamp]
    requested_days: Optional[int]
    end_basis: str
    start: pd.Timestamp
    end: pd.Timestamp
    elapsed_days: int
    decision_days: int
    start_snapped: bool
    end_snapped: bool
    snap_reason: str
    calendar: str = CALENDAR_WEEKDAY

    def to_meta(self) -> Dict[str, Any]:
        def _d(ts: Optional[pd.Timestamp]) -> Optional[str]:
            return None if ts is None else ts.strftime("%Y-%m-%d")

        return {
            "run_mode": self.mode,
            "requested_start": _d(self.requested_start),
            "requested_end": _d(self.requested_end),
            "requested_days": self.requested_days,
            "end_basis": self.end_basis,
            "applied_start": _d(self.start),
            "applied_end": _d(self.end),
            "elapsed_days": self.elapsed_days,
            "decision_days": self.decision_days,
            "start_snapped": self.start_snapped,
            "end_snapped": self.end_snapped,
            "snap_reason": self.snap_reason,
            "calendar": self.calendar,
        }

    def summary_ko(self) -> str:
        text = (
            f"적용: {self.start:%Y-%m-%d} ~ {self.end:%Y-%m-%d} · "
            f"시작일 포함 총 {self.decision_days} 의사결정일 (경과 {self.elapsed_days} 영업일)"
        )
        if self.snap_reason:
            text += f" ({self.snap_reason})"
        return text


def _to_ts(value: DateLike) -> Optional[pd.Timestamp]:
    if value is None:
        return None
    return pd.Timestamp(value).normalize()


def snap_start_forward(value: DateLike) -> pd.Timestamp:
    """Weekend start -> next Monday. Weekdays (incl. holidays) unchanged."""
    ts = _to_ts(value)
    while ts.weekday() >= 5:
        ts += pd.Timedelta(days=1)
    return ts


def snap_end_backward(value: DateLike) -> pd.Timestamp:
    """Weekend end -> previous Friday. Weekdays (incl. holidays) unchanged."""
    ts = _to_ts(value)
    while ts.weekday() >= 5:
        ts -= pd.Timedelta(days=1)
    return ts


def get_data_bounds(storage, ref_tickers: Sequence[str] = REFERENCE_TICKERS) -> Optional[DataBounds]:
    """first = latest first date, last = earliest last date among available refs; None if none."""
    firsts, lasts, used = [], [], []
    for ticker in ref_tickers:
        try:
            df = storage.load_data(ticker) if storage is not None else None
        except Exception:
            df = None
        if df is None or df.empty:
            continue
        idx = pd.to_datetime(df.index)
        firsts.append(idx.min().normalize())
        lasts.append(idx.max().normalize())
        used.append(ticker)
    if not used:
        return None
    return DataBounds(first=max(firsts), last=min(lasts), tickers=tuple(used))


def resolve_fixed_period(
    start: DateLike,
    *,
    end: DateLike = None,
    n_days: Optional[int] = None,
    bounds: Optional[DataBounds],
    min_start: pd.Timestamp = MIN_BACKTEST_START,
    warmup_sessions: int = DEFAULT_WARMUP_SESSIONS,
) -> RunPeriod:
    """Validate a fixed-date request and return the applied period (raises ``RunPeriodError``)."""
    if start is None:
        raise RunPeriodError("missing_start", "시작일을 입력하세요.")
    if end is not None and n_days is not None:
        raise RunPeriodError("end_and_days", "종료일과 기간(거래일 수)은 함께 지정할 수 없습니다. 하나만 선택하세요.")
    if end is None and n_days is None:
        raise RunPeriodError("missing_end", "종료일 또는 기간(거래일 수)을 지정하세요.")
    if n_days is not None and int(n_days) <= 0:
        raise RunPeriodError("days_non_positive", f"기간은 1 이상이어야 합니다 (입력: {n_days}).")
    if bounds is None:
        raise RunPeriodError(
            "no_data",
            "기준 데이터(VOO, 102110.KS)가 로컬에 없습니다. 먼저 데이터를 준비하세요 (run_simulation.bat 또는 --no-fetch 없이 실행).",
        )

    requested_start = _to_ts(start)
    requested_end = _to_ts(end)
    applied_start = snap_start_forward(requested_start)
    start_snapped = applied_start != requested_start

    min_start = pd.Timestamp(min_start).normalize()
    if applied_start < min_start:
        raise RunPeriodError(
            "before_min_start",
            f"시작일 {applied_start:%Y-%m-%d}은 최소 시작일 {min_start:%Y-%m-%d}보다 이릅니다 "
            "(FX 이력 하한 + 유니버스 워밍업: FMS 63일, SMA200, 거래적합성 63일).",
        )
    warmup_ready = pd.bdate_range(bounds.first, periods=int(warmup_sessions) + 1)[-1]
    if applied_start < warmup_ready:
        raise RunPeriodError(
            "insufficient_warmup",
            f"데이터 시작 {bounds.first:%Y-%m-%d} 이후 워밍업 {warmup_sessions}영업일이 필요합니다. "
            f"시작일을 {warmup_ready:%Y-%m-%d} 이후로 지정하세요.",
        )
    if applied_start > bounds.last:
        raise RunPeriodError(
            "start_after_data",
            f"시작일 {applied_start:%Y-%m-%d}이 데이터 마지막 날짜 {bounds.last:%Y-%m-%d}보다 늦습니다.",
        )

    if n_days is not None:
        end_basis = "days"
        applied_end = applied_start + BDay(int(n_days))
        end_snapped = False
    else:
        end_basis = "end_date"
        applied_end = snap_end_backward(requested_end)
        end_snapped = applied_end != requested_end

    if applied_end < applied_start:
        raise RunPeriodError(
            "end_before_start",
            f"종료일 {applied_end:%Y-%m-%d}이 시작일 {applied_start:%Y-%m-%d}보다 이릅니다.",
        )
    if applied_end > bounds.last:
        raise RunPeriodError(
            "end_after_data",
            f"종료일 {applied_end:%Y-%m-%d}이 데이터 마지막 날짜 {bounds.last:%Y-%m-%d}를 넘습니다. "
            "기간을 줄이거나 데이터를 더 받으세요.",
        )

    decision_days = len(pd.bdate_range(applied_start, applied_end))
    if decision_days < MIN_DECISION_DAYS:
        raise RunPeriodError(
            "too_short",
            f"기간이 너무 짧습니다: 시작일 포함 {decision_days}일 (최소 {MIN_DECISION_DAYS}일).",
        )

    reasons = []
    if start_snapped:
        reasons.append(f"시작일 보정: {_WEEKDAY_KO[requested_start.weekday()]} -> 월요일")
    if end_snapped:
        reasons.append(f"종료일 보정: {_WEEKDAY_KO[requested_end.weekday()]} -> 금요일")

    return RunPeriod(
        mode=RUN_MODE_FIXED,
        requested_start=requested_start,
        requested_end=requested_end,
        requested_days=int(n_days) if n_days is not None else None,
        end_basis=end_basis,
        start=applied_start,
        end=pd.Timestamp(applied_end).normalize(),
        elapsed_days=decision_days - 1,
        decision_days=decision_days,
        start_snapped=start_snapped,
        end_snapped=end_snapped,
        snap_reason=", ".join(reasons),
    )
