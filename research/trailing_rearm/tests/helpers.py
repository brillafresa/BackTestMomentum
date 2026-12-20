"""Synthetic OHLC / position helpers for trailing-rearm tests."""

from __future__ import annotations

from typing import Iterable, List, Optional, Sequence, Tuple

import pandas as pd

from src.logic.strategy import BuyLot, Position, SignalType


def bdays(start: str, n: int) -> pd.DatetimeIndex:
    return pd.bdate_range(start, periods=n)


def ohlc_from_closes(
    dates: Sequence[pd.Timestamp],
    closes: Sequence[float],
    *,
    lows: Optional[Sequence[float]] = None,
    opens: Optional[Sequence[float]] = None,
) -> pd.DataFrame:
    rows = []
    for i, dt in enumerate(dates):
        c = float(closes[i])
        o = float(opens[i]) if opens is not None else c
        lo = float(lows[i]) if lows is not None else min(o, c)
        rows.append({"Open": o, "High": max(o, c, lo), "Low": lo, "Close": c})
    df = pd.DataFrame(rows, index=pd.DatetimeIndex(dates).normalize())
    return df


def make_pos(
    ticker: str,
    shares: int,
    avg: float,
    entry: pd.Timestamp,
    hwm: float,
) -> Position:
    p = Position(ticker)
    p.shares = int(shares)
    p.avg_price = float(avg)
    p.total_invested = float(avg) * int(shares)
    p.highest_3d_median = float(hwm)
    p.lots = [BuyLot(pd.Timestamp(entry), float(avg), int(shares))]
    p.enter_in()
    return p


def uni(ticker: str, fms: float = 8.0) -> pd.DataFrame:
    return pd.DataFrame({"FMS": [fms], "Tradeable": [True]}, index=[ticker])


def trail_orders(orders) -> List:
    return [
        o
        for o in orders
        if o.signal_type == SignalType.SELL and "TRAILING_STOP" in (o.reason or "")
    ]


def apply_partial_trail_fill(
    engine,
    pos: Position,
    order,
    fill_date: pd.Timestamp,
) -> None:
    """Mirror production fill + policy hook without a full Backtester loop."""
    qty = min(int(order.quantity), int(pos.shares))
    trigger_hwm = None
    life = getattr(engine, "_trail_life", {}).get(pos.ticker)
    if life is not None and life.pending_prev_hwm is not None:
        trigger_hwm = float(life.pending_prev_hwm)
    pos.shares -= qty
    fill_px = float(order.execution_price)
    if pos.shares > 0:
        # FIFO of a single lot: remaining avg unchanged.
        if pos.lots:
            pos.lots[0].shares = pos.shares
        pos.total_invested = pos.avg_price * pos.shares
        ref = getattr(order, "reference_3d_median", fill_px)
        if ref is None:
            ref = fill_px
        pos.highest_3d_median = float(ref)
    hook = getattr(engine, "on_trailing_fill", None)
    if callable(hook):
        hook(
            pos.ticker,
            fill_date,
            fill_px,
            int(pos.shares),
            trigger_hwm=trigger_hwm,
        )
        if (
            pos.shares > 0
            and getattr(getattr(engine, "policy", None), "trail_price_anchor", False)
        ):
            pos.highest_3d_median = fill_px
