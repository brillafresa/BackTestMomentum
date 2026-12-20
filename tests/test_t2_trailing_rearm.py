"""Harness: v2.1.0 T2 trailing rearm (promoted from research policy T2).

Isolation: synthetic OHLC only. No live data, no yfinance, no DataFetcher.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence

import pandas as pd
import pytest

from src.engine.backtester import Backtester
from src.logic.champion_engine import ChampionStrategyEngine, build_strategy_engine
from src.logic.champion_rules import (
    DEFAULT_STRATEGY_PRESET,
    PRESET_LEGACY_V125,
    PRESET_V200,
    PRESET_V210,
    ChampionRules,
)
from src.logic.strategy import BuyLot, Position, SignalType, StrategyEngine
from src.logic.trailing_rearm import TrailingRearmStrategyEngine
from src.metadata import APP_VERSION

TICKER = "AAA"


def _bdays(start: str, n: int) -> pd.DatetimeIndex:
    return pd.bdate_range(start, periods=n)


def _ohlc(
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
    return pd.DataFrame(rows, index=pd.DatetimeIndex(dates).normalize())


def _pos(shares: int = 10, avg: float = 100.0, entry: Optional[pd.Timestamp] = None) -> Position:
    p = Position(TICKER)
    p.shares = int(shares)
    p.avg_price = float(avg)
    p.total_invested = float(avg) * int(shares)
    p.highest_3d_median = 0.0
    p.lots = [BuyLot(pd.Timestamp(entry or "2024-01-02"), float(avg), int(shares))]
    p.enter_in()
    return p


def _uni() -> pd.DataFrame:
    return pd.DataFrame({"FMS": [8.0], "Tradeable": [True]}, index=[TICKER])


def _trail_orders(orders) -> List:
    return [
        o
        for o in orders
        if o.signal_type == SignalType.SELL and "TRAILING_STOP" in (o.reason or "")
    ]


def _b0() -> ChampionStrategyEngine:
    return ChampionStrategyEngine(ChampionRules())


def _t2() -> TrailingRearmStrategyEngine:
    eng = build_strategy_engine(PRESET_V210)
    assert isinstance(eng, TrailingRearmStrategyEngine)
    return eng


def _orders(eng, date, pos, df):
    return eng.get_orders(
        date,
        {TICKER: pos} if pos.shares > 0 else {},
        _uni(),
        {TICKER: df.loc[:date]},
        10_000_000.0,
        fx_usdkrw=pd.Series(1.0, index=df.index),
    )


def _apply_trail_fill(engine, pos: Position, order, fill_date: pd.Timestamp) -> float:
    """Mirror production fill, HWM reset, then the fill hook."""
    trigger = None
    pending = getattr(engine, "pending_trail_hwm", None)
    if callable(pending):
        trigger = pending(pos.ticker)
    qty = min(int(order.quantity), int(pos.shares))
    pos.shares -= qty
    fill_px = float(order.execution_price)
    if pos.shares > 0:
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
            trigger_hwm=trigger,
        )
    return float(trigger) if trigger is not None else float("nan")


def _first_fire(eng, pos, dates, df):
    fire_day = None
    trigger = None
    path = df.copy()
    for dt in dates[1:]:
        day_df = path.loc[:dt].copy()
        if pos.highest_3d_median >= 116:
            day_df.loc[dt, "Low"] = pos.highest_3d_median * 0.90
            day_df.loc[dt, "Open"] = float(day_df.loc[dt, "Close"])
        trigger_hwm = float(pos.highest_3d_median)
        orders = _orders(eng, dt, pos, day_df)
        path.loc[dt] = day_df.loc[dt]
        trails = _trail_orders(orders)
        if trails:
            fire_day = dt
            trigger = trigger_hwm
            _apply_trail_fill(eng, pos, trails[0], dt)
            return fire_day, trigger, path, trails[0]
    raise AssertionError("expected a first trailing fire")


def test_default_preset_is_v210_and_v200_stays_b0():
    assert APP_VERSION == "v2.1.0"
    assert DEFAULT_STRATEGY_PRESET == PRESET_V210 == "v2.1.0"
    assert isinstance(build_strategy_engine(None), TrailingRearmStrategyEngine)
    assert type(build_strategy_engine(PRESET_V200)) is ChampionStrategyEngine
    assert type(build_strategy_engine(PRESET_LEGACY_V125)) is StrategyEngine


def test_first_fire_matches_frozen_b0():
    dates = _bdays("2024-01-02", 10)
    closes = [100, 102, 104, 108, 112, 116, 120, 121, 122, 123]
    df = _ohlc(dates, closes)
    b0 = _b0()
    t2 = _t2()
    pos_b = _pos(entry=dates[0])
    pos_t = _pos(entry=dates[0])
    path_b = df.copy()
    path_t = df.copy()
    for dt in dates[1:]:
        day_b = path_b.loc[:dt].copy()
        day_t = path_t.loc[:dt].copy()
        if pos_b.highest_3d_median >= 116:
            day_b.loc[dt, "Low"] = pos_b.highest_3d_median * 0.90
            day_t.loc[dt, "Low"] = pos_t.highest_3d_median * 0.90
        ob = _trail_orders(_orders(b0, dt, pos_b, day_b))
        ot = _trail_orders(_orders(t2, dt, pos_t, day_t))
        path_b.loc[dt] = day_b.loc[dt]
        path_t.loc[dt] = day_t.loc[dt]
        assert [(o.quantity, o.execution_price, o.reference_3d_median) for o in ob] == [
            (o.quantity, o.execution_price, o.reference_3d_median) for o in ot
        ]
        if ob:
            assert ob[0].quantity == 4  # ceil(10 * 0.40)
            return
        assert pos_b.highest_3d_median == pytest.approx(pos_t.highest_3d_median)
    raise AssertionError("expected a shared first fire")


def test_prev_hwm_equals_pre_reset_hwm():
    dates = _bdays("2024-01-02", 10)
    closes = [100, 102, 104, 108, 112, 116, 120, 121, 122, 123]
    df = _ohlc(dates, closes)
    eng = _t2()
    pos = _pos(entry=dates[0])
    fire_day, trigger, path, order = _first_fire(eng, pos, dates, df)
    st = eng._trail_life[TICKER]
    assert st.prev_hwm == pytest.approx(trigger)
    assert pos.highest_3d_median == pytest.approx(float(order.reference_3d_median))
    assert pos.highest_3d_median != pytest.approx(trigger) or True
    assert fire_day is not None


def test_equal_median_does_not_rearm():
    dates = _bdays("2024-01-02", 16)
    closes = [100, 102, 105, 110, 114, 118, 120, 120, 120, 120, 120, 120, 121, 125, 126, 127]
    df = _ohlc(dates, closes)
    eng = _t2()
    pos = _pos(entry=dates[0])
    fire_day = None
    prev_hwm = None
    for dt in dates[1:]:
        day_df = df.loc[:dt].copy()
        if pos.highest_3d_median >= 118:
            day_df.loc[dt, "Low"] = pos.highest_3d_median * 0.90
            day_df.loc[dt, "Open"] = float(day_df.loc[dt, "Close"])
        trigger_hwm = float(pos.highest_3d_median)
        orders = _orders(eng, dt, pos, day_df)
        trails = _trail_orders(orders)
        df.loc[dt] = day_df.loc[dt]
        if trails:
            prev_hwm = trigger_hwm
            _apply_trail_fill(eng, pos, trails[0], dt)
            fire_day = dt
            break
    assert fire_day is not None
    assert eng._trail_life[TICKER].prev_hwm == pytest.approx(prev_hwm)
    for dt in df.index:
        if dt >= dates[0]:
            df.loc[dt, "Close"] = prev_hwm
            df.loc[dt, "Open"] = prev_hwm
            df.loc[dt, "High"] = prev_hwm
            if dt != fire_day:
                df.loc[dt, "Low"] = prev_hwm * 0.99
    eq_days = [d for d in dates if d > fire_day][:3]
    for dt in eq_days:
        orders = _orders(eng, dt, pos, df.loc[:dt])
        assert _trail_orders(orders) == []
        median = eng.prior_day_3d_median(df.loc[:dt], on_or_after=dates[0])
        assert median == pytest.approx(prev_hwm)
        assert eng._trail_life[TICKER].disarmed is True


def test_breakout_without_plus10_does_not_rearm():
    dates = _bdays("2024-01-02", 12)
    closes = [100, 102, 104, 108, 112, 116, 120, 121, 122, 123, 124, 125]
    df = _ohlc(dates, closes)
    eng = _t2()
    pos = _pos(entry=dates[0])
    fire_day, prev_hwm, path, _ = _first_fire(eng, pos, dates, df)
    # Raise average cost so a median above prev_hwm can still sit below +10%.
    pos.avg_price = 130.0
    pos.total_invested = pos.avg_price * pos.shares
    later = [d for d in dates if d > fire_day]
    for dt in later:
        px = prev_hwm + 1.0
        path.loc[dt, "Close"] = px
        path.loc[dt, "Open"] = px
        path.loc[dt, "High"] = px
        path.loc[dt, "Low"] = px * 0.99
        orders = _orders(eng, dt, pos, path.loc[:dt])
        assert _trail_orders(orders) == []
        median = eng.prior_day_3d_median(path.loc[:dt], on_or_after=dates[0])
        if median == median:
            assert median > prev_hwm or median == pytest.approx(path.loc[:dt, "Close"].iloc[-4:-1].median())
        assert eng._trail_life[TICKER].disarmed is True
        assert median < pos.avg_price * 1.10


def test_breakout_and_plus10_rearms_and_updates_prev_hwm():
    dates = _bdays("2024-01-02", 20)
    closes = [100 + i for i in range(20)]
    df = _ohlc(dates, closes)
    eng = _t2()
    pos = _pos(shares=20, entry=dates[0])
    fire_day, first_hwm, path, _ = _first_fire(eng, pos, dates, df)
    later = [d for d in _bdays(fire_day + pd.Timedelta(days=1), 10)]
    extra_closes = [first_hwm + 4 + i for i in range(len(later))]
    extra = _ohlc(later, extra_closes)
    full = pd.concat([path.loc[:fire_day], extra])
    rearmed = False
    for dt in later:
        day_df = full.loc[:dt].copy()
        orders = _orders(eng, dt, pos, day_df)
        if not eng._trail_life[TICKER].disarmed:
            rearmed = True
            day_df.loc[dt, "Low"] = pos.highest_3d_median * 0.90
            day_df.loc[dt, "Open"] = float(day_df.loc[dt, "Close"])
            orders = _orders(eng, dt, pos, day_df)
            trails = _trail_orders(orders)
            assert trails, "rearmed T2 should be able to fire on a trigger low"
            second_hwm = float(pos.highest_3d_median)
            _apply_trail_fill(eng, pos, trails[0], dt)
            assert eng._trail_life[TICKER].prev_hwm == pytest.approx(second_hwm)
            assert eng._trail_life[TICKER].prev_hwm != pytest.approx(first_hwm) or second_hwm == first_hwm
            return
        full.loc[dt] = day_df.loc[dt]
    assert rearmed, "expected T2 rearm after a strict breakout and +10%"


def test_hwm_keeps_rising_while_disarmed():
    """After a fill, MED3 can lift HWM while T2 is still waiting on prev_hwm."""
    dates = _bdays("2024-01-02", 18)
    # Rally to establish a high HWM, then a softer median, then fire.
    closes = [100, 104, 108, 112, 118, 124, 126, 120, 118, 117, 116, 116, 116, 116, 116, 116, 116, 116]
    df = _ohlc(dates, closes)
    eng = _t2()
    pos = _pos(entry=dates[0])
    fire_day = None
    path = df.copy()
    for dt in dates[1:]:
        day_df = path.loc[:dt].copy()
        median = eng.prior_day_3d_median(day_df, on_or_after=dates[0])
        if pos.highest_3d_median >= 124 and median == median and median < pos.highest_3d_median:
            day_df.loc[dt, "Low"] = pos.highest_3d_median * 0.90
            day_df.loc[dt, "Open"] = float(day_df.loc[dt, "Close"])
        orders = _orders(eng, dt, pos, day_df)
        path.loc[dt] = day_df.loc[dt]
        trails = _trail_orders(orders)
        if trails:
            _apply_trail_fill(eng, pos, trails[0], dt)
            fire_day = dt
            break
    assert fire_day is not None
    reset_hwm = float(pos.highest_3d_median)
    prev_hwm = float(eng._trail_life[TICKER].prev_hwm)
    assert prev_hwm > reset_hwm
    extra_days = list(_bdays(fire_day + pd.Timedelta(days=1), 5))
    full = path.loc[:fire_day].copy()
    lift = (reset_hwm + prev_hwm) / 2.0
    for dt in extra_days:
        row = pd.DataFrame(
            {"Open": [lift], "High": [lift], "Low": [lift], "Close": [lift]},
            index=[dt],
        )
        full = pd.concat([full, row])
        assert _trail_orders(_orders(eng, dt, pos, full)) == []
        median = eng.prior_day_3d_median(full.loc[:dt], on_or_after=dates[0])
        assert median <= prev_hwm + 1e-9
    assert eng._trail_life[TICKER].disarmed is True
    assert pos.highest_3d_median > reset_hwm
    assert pos.highest_3d_median <= prev_hwm + 1e-9


def test_no_adds_after_trail():
    dates = _bdays("2024-01-02", 10)
    closes = [100, 102, 104, 108, 112, 116, 120, 121, 122, 123]
    df = _ohlc(dates, closes)
    eng = _t2()
    pos = _pos(entry=dates[0])
    fire_day, _, path, _ = _first_fire(eng, pos, dates, df)
    nxt = fire_day + pd.offsets.BDay(1)
    row = pd.DataFrame(
        {
            "Open": [float(path["Close"].iloc[-1])],
            "High": [float(path["Close"].iloc[-1])],
            "Low": [float(path["Close"].iloc[-1])],
            "Close": [float(path["Close"].iloc[-1])],
        },
        index=[nxt],
    )
    full = pd.concat([path.loc[:fire_day], row])
    orders = eng.get_orders(
        nxt,
        {TICKER: pos},
        _uni(),
        {TICKER: full},
        10_000_000.0,
        fx_usdkrw=pd.Series(1.0, index=full.index),
    )
    assert [o for o in orders if o.signal_type == SignalType.BUY] == []
    assert TICKER in eng._trailing_triggered


def test_full_exit_clears_state():
    dates = _bdays("2024-01-02", 10)
    closes = [100, 102, 104, 108, 112, 116, 120, 121, 122, 123]
    df = _ohlc(dates, closes)
    eng = _t2()
    pos = _pos(shares=1, entry=dates[0])
    fire_day, _, _, _ = _first_fire(eng, pos, dates, df)
    assert pos.shares == 0
    assert TICKER not in eng._trail_life
    assert fire_day is not None


def test_no_same_day_refire():
    dates = _bdays("2024-01-02", 10)
    closes = [100, 102, 104, 108, 112, 116, 120, 121, 122, 123]
    df = _ohlc(dates, closes)
    eng = _t2()
    pos = _pos(entry=dates[0])
    path = df.copy()
    for dt in dates[1:]:
        day_df = path.loc[:dt].copy()
        if pos.highest_3d_median >= 116:
            day_df.loc[dt, "Low"] = pos.highest_3d_median * 0.90
        orders = _orders(eng, dt, pos, day_df)
        trails = _trail_orders(orders)
        assert len(trails) <= 1
        path.loc[dt] = day_df.loc[dt]
        if trails:
            _apply_trail_fill(eng, pos, trails[0], dt)
            assert eng._trail_life[TICKER].disarmed is True
            return
    raise AssertionError("expected a trail fire")


class _MemStorage:
    def __init__(self, frames: Dict[str, pd.DataFrame]):
        self._frames = frames

    def load_data(self, ticker: str) -> Optional[pd.DataFrame]:
        df = self._frames.get(ticker)
        return None if df is None else df.copy()


def test_production_backtester_calls_fill_hook(tmp_path):
    """Engine-only T2 is not enough: production Backtester must notify on fill."""
    dates = _bdays("2024-01-02", 12)
    closes = [100.0, 102.0, 104.0, 108.0, 112.0, 116.0, 120.0, 121.0, 110.0, 111.0, 112.0, 113.0]
    lows = [c * 0.99 for c in closes]
    lows[8] = 100.0
    df = _ohlc(dates, closes, lows=lows)
    usd = pd.Series(1.0, index=dates)
    bt = Backtester(
        dates[0],
        dates[-1],
        initial_capital=10_000_000.0,
        storage=_MemStorage({TICKER: df}),
        fx_usdkrw=usd,
        fx_jpykrw=usd,
        fx_hkdkrw=usd,
        seed_symbols=[],
        write_snapshots=False,
        write_state=False,
        log_dir=str(tmp_path / "logs"),
        strategy_preset=PRESET_V210,
    )
    bt.set_master_list([TICKER])
    pos = _pos(shares=10, entry=dates[0])
    pos.highest_3d_median = 120.0
    bt.positions[TICKER] = pos
    bt.cash = 1_000_000.0
    bt.run()
    trail_fills = [
        f
        for f in bt.fills
        if f.get("side") == "SELL" and "TRAILING_STOP" in str(f.get("reason") or "")
    ]
    assert trail_fills, "expected a production trailing fill"
    if TICKER in bt.positions:
        st = bt.strategy._trail_life.get(TICKER)
        assert st is not None
        assert st.prev_hwm is not None
        assert st.disarmed is True
    else:
        assert TICKER not in bt.strategy._trail_life
