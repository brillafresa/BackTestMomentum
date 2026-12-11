"""Isolated unit tests for Phase 2 Wave 4 orthogonal structural axes."""

from __future__ import annotations

import math

import pandas as pd

from research.phase2_tuning.strategy_tuning import TuningConfig, TuningStrategyEngine
from src.logic.strategy import BuyLot, Position, SignalType


def _make_ohlc(
    dates: pd.DatetimeIndex,
    closes: list[float],
    *,
    highs: list[float] | None = None,
    lows: list[float] | None = None,
    opens: list[float] | None = None,
) -> pd.DataFrame:
    c = [float(x) for x in closes]
    o = [float(x) for x in opens] if opens is not None else list(c)
    h = [float(x) for x in highs] if highs is not None else list(c)
    l = [float(x) for x in lows] if lows is not None else list(c)
    return pd.DataFrame(
        {"Open": o, "High": h, "Low": l, "Close": c, "Volume": [1_000_000.0] * len(c)},
        index=dates,
    )


def _fx_series(dates: pd.DatetimeIndex, rate: float = 1000.0) -> pd.Series:
    return pd.Series([rate] * len(dates), index=dates)


def test_trailing_geometry_10_8_35_ceil_sell() -> None:
    """Trail +10%/-8%/35%: +8% must NOT arm; +10% armed + -8% low breach sells ceil(shares*0.35)."""
    dates = pd.bdate_range("2026-01-05", periods=6)
    today = dates[-1]
    fx = _fx_series(dates, 1000.0)

    cfg = TuningConfig(
        trail_activation_pct=0.10,
        trail_drop_pct=0.08,
        trail_sell_fraction=0.35,
    )
    fms = pd.DataFrame(
        {"FMS": [6.0], "Tradeable": [True], "Filter_Status": ["정상"]},
        index=["AAPL"],
    )

    # Case A: prior-3d median = 108.0 (+8% vs avg 100.0) < +10% activation -> NOT armed
    df_not_armed = _make_ohlc(
        dates,
        closes=[100.0, 105.0, 108.0, 108.0, 108.0, 100.0],
        lows=[100.0, 105.0, 108.0, 108.0, 108.0, 98.0],
        opens=[100.0, 105.0, 108.0, 108.0, 108.0, 104.0],
    )
    pos_a = Position("AAPL", shares=10, avg_price=100.0)
    pos_a.lots = [BuyLot(date=dates[0], shares=10, price=100.0)]
    pos_a.highest_3d_median = 108.0

    eng_a = TuningStrategyEngine(tuning=cfg)
    orders_a = eng_a.get_orders(
        today, {"AAPL": pos_a}, fms, {"AAPL": df_not_armed}, 100_000_000.0, fx_usdkrw=fx
    )
    ts_orders_a = [
        o for o in orders_a if o.signal_type == SignalType.SELL and "TRAILING_STOP" in (o.reason or "")
    ]
    assert len(ts_orders_a) == 0

    # Case B: prior-3d median = 111.0 (+11% >= +10% activation), HWM = 111.0
    # Trigger price = 111.0 * 0.92 = 102.12; today Low = 102.0 <= 102.12 -> SELL ceil(shares * 0.35)
    df_armed = _make_ohlc(
        dates,
        closes=[100.0, 106.0, 111.0, 111.0, 111.0, 105.0],
        lows=[100.0, 106.0, 111.0, 111.0, 111.0, 102.0],
        opens=[100.0, 106.0, 111.0, 111.0, 111.0, 108.0],
    )
    for sh in (10, 11, 20):
        pos_b = Position("AAPL", shares=sh, avg_price=100.0)
        pos_b.lots = [BuyLot(date=dates[0], shares=sh, price=100.0)]
        pos_b.highest_3d_median = 111.0

        eng_b = TuningStrategyEngine(tuning=cfg)
        orders_b = eng_b.get_orders(
            today, {"AAPL": pos_b}, fms, {"AAPL": df_armed}, 100_000_000.0, fx_usdkrw=fx
        )
        ts_orders_b = [
            o
            for o in orders_b
            if o.signal_type == SignalType.SELL and "TRAILING_STOP" in (o.reason or "")
        ]
        assert len(ts_orders_b) == 1
        assert ts_orders_b[0].quantity == min(sh, max(1, int(math.ceil(sh * 0.35))))


def test_overheat_and_vol20_entry_guard_preserves_in_accumulation() -> None:
    """SMA20 > +15% or Vol20_Ann > 0.65 blocks NEW entries but preserves existing IN buys."""
    dates = pd.bdate_range("2026-01-05", periods=20)
    today = dates[-1]
    fx = _fx_series(dates, 1000.0)

    # +18.8% above SMA20 (19x 100.0 + 1x 120.0 -> SMA20 = 101.0)
    df_hot = _make_ohlc(dates, [100.0] * 19 + [120.0])
    # Flat (+0% extension)
    df_flat = _make_ohlc(dates, [100.0] * 20)
    # Mild (+4.7% extension)
    df_ok = _make_ohlc(dates, [100.0] * 19 + [105.0])

    data_map = {
        "EXT_NEW": df_hot,
        "VOL_NEW": df_flat,
        "OK_NEW": df_ok,
        "HELD_HOT": df_hot,
    }
    fms = pd.DataFrame(
        {
            "FMS": [9.2, 9.0, 8.8, 8.5],
            "Tradeable": [True, True, True, True],
            "Filter_Status": ["정상", "정상", "정상", "정상"],
            "Vol20_Ann": [0.72, 0.30, 0.72, 0.35],
        },
        index=["HELD_HOT", "EXT_NEW", "VOL_NEW", "OK_NEW"],
    )

    held = Position("HELD_HOT", shares=10, avg_price=100.0)
    held.lots = [BuyLot(date=dates[0], shares=10, price=100.0)]

    cfg = TuningConfig(max_entry_sma20_ext=0.15, max_entry_vol20_ann=0.65)
    eng = TuningStrategyEngine(tuning=cfg)
    orders = eng.get_orders(
        today, {"HELD_HOT": held}, fms, data_map, 100_000_000.0, fx_usdkrw=fx
    )
    buy_tickers = {o.ticker for o in orders if o.signal_type == SignalType.BUY}

    assert "EXT_NEW" not in buy_tickers
    assert "VOL_NEW" not in buy_tickers
    assert "OK_NEW" in buy_tickers
    assert "HELD_HOT" in buy_tickers


def test_atr_adaptive_hard_stop_low_high_and_fallback() -> None:
    """ATR20% hard stop clamps low-vol to -8%, high-vol to -14%, and falls back to -12% on <21 bars."""
    dates = pd.bdate_range("2026-01-05", periods=21)
    today = dates[-1]
    fx = _fx_series(dates, 1000.0)

    cfg = TuningConfig(atr_hard_stop_mult=2.5, atr_hard_stop_bounds=(0.08, 0.14))
    fms = pd.DataFrame(
        {"FMS": [6.0, 6.0, 6.0], "Tradeable": [True, True, True], "Filter_Status": ["정상"] * 3},
        index=["LOWV", "HIGHV", "SHORT"],
    )

    # Helper to check if HARD_STOP fired for a single ticker/df
    def _hs_fired(ticker: str, df: pd.DataFrame) -> bool:
        pos = Position(ticker, shares=10, avg_price=100.0)
        pos.lots = [BuyLot(date=df.index[0], shares=10, price=100.0)]
        eng = TuningStrategyEngine(tuning=cfg)
        orders = eng.get_orders(
            df.index[-1], {ticker: pos}, fms, {ticker: df}, 100_000_000.0, fx_usdkrw=fx
        )
        return any(
            o.ticker == ticker and o.signal_type == SignalType.SELL and "HARD_STOP" in (o.reason or "")
            for o in orders
        )

    # 1. Low-vol: daily H-L = 1.5 around 100 -> ATR20% ~ 1.6% -> 2.5*1.6% = 4% -> clamped to 8% (stop at 92.0)
    base_c = [100.0] * 20
    low_h = [100.75] * 20
    low_l = [99.25] * 20
    df_low_survive = _make_ohlc(
        dates,
        closes=base_c + [93.0],
        highs=low_h + [93.5],
        lows=low_l + [92.5],
    )
    df_low_stop = _make_ohlc(
        dates,
        closes=base_c + [91.5],
        highs=low_h + [92.0],
        lows=low_l + [91.0],
    )
    assert not _hs_fired("LOWV", df_low_survive)
    assert _hs_fired("LOWV", df_low_stop)

    # 2. High-vol: daily H-L = 10.0 around 100 -> ATR20% ~ 10% -> 2.5*10% = 25% -> clamped to 14% (stop at 86.0)
    high_h = [105.0] * 20
    high_l = [95.0] * 20
    df_high_survive_12 = _make_ohlc(
        dates,
        closes=base_c + [87.5],  # -12.5% would fail fixed -12%, survives -14%
        highs=high_h + [92.0],
        lows=high_l + [86.5],
    )
    df_high_stop_14 = _make_ohlc(
        dates,
        closes=base_c + [85.5],  # -14.5% <= 86.0 -> HARD_STOP
        highs=high_h + [90.0],
        lows=high_l + [85.0],
    )
    assert not _hs_fired("HIGHV", df_high_survive_12)
    assert _hs_fired("HIGHV", df_high_stop_14)

    # 3. Short history (<21 bars): fallback to fixed -12% (88.0)
    short_dates = dates[-10:]
    df_short_survive = _make_ohlc(short_dates, closes=[100.0] * 9 + [89.0])
    df_short_stop = _make_ohlc(short_dates, closes=[100.0] * 9 + [87.5])
    assert not _hs_fired("SHORT", df_short_survive)
    assert _hs_fired("SHORT", df_short_stop)
