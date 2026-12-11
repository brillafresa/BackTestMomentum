"""Isolated unit tests for Phase 2 Wave 5 Vol20_Ann smoothness & bi-daily cadence."""

from __future__ import annotations

import math

import pandas as pd

from research.phase2_tuning.strategy_tuning import TuningConfig, TuningStrategyEngine
from src.logic.strategy import BuyLot, Position, SignalType


def _make_ohlc(
    dates: pd.DatetimeIndex,
    closes: list[float],
    *,
    lows: list[float] | None = None,
    opens: list[float] | None = None,
) -> pd.DataFrame:
    c = [float(x) for x in closes]
    o = [float(x) for x in opens] if opens is not None else list(c)
    l = [float(x) for x in lows] if lows is not None else list(c)
    return pd.DataFrame(
        {"Open": o, "High": c, "Low": l, "Close": c, "Volume": [1_000_000.0] * len(c)},
        index=dates,
    )


def _fx_series(dates: pd.DatetimeIndex, rate: float = 1000.0) -> pd.Series:
    return pd.Series([rate] * len(dates), index=dates)


def test_fms_vol_rank_power_prioritizes_lower_vol_and_preserves_breadth() -> None:
    """With 1 open slot and equal FMS, lower-vol candidate wins while raw breadth is unchanged."""
    dates = pd.bdate_range("2026-01-05", periods=5)
    today = dates[-1]
    fx = _fx_series(dates, 1000.0)

    # 20 tickers total (15 pass raw FMS>=4.5 so breadth_count=15 >= min_breadth_count=15 -> NORMAL)
    tickers = [f"T{i:02d}" for i in range(18)] + ["HIGH_VOL", "LOW_VOL"]
    fms_vals = [5.0] * 13 + [2.0] * 5 + [10.0, 10.0]
    vol_vals = [0.50] * 18 + [1.20, 0.30]
    fms_df = pd.DataFrame(
        {
            "FMS": fms_vals,
            "Tradeable": [True] * 20,
            "Filter_Status": ["정상"] * 20,
            "Vol20_Ann": vol_vals,
        },
        index=tickers,
    )
    data_map = {t: _make_ohlc(dates, [100.0] * 5) for t in tickers}

    # max_positions=1 -> only 1 slot available; HIGH_VOL appears before LOW_VOL in index
    cfg = TuningConfig(
        regime_brake_mode="breadth_trend",
        min_breadth_ratio_floor=0.030,
        min_breadth_count=15,
        max_positions=1,
        fms_vol_rank_power=0.5,
    )
    eng = TuningStrategyEngine(tuning=cfg)
    orders = eng.get_orders(today, {}, fms_df, data_map, 100_000_000.0, fx_usdkrw=fx)
    buy_tickers = [o.ticker for o in orders if o.signal_type == SignalType.BUY]

    assert buy_tickers == ["LOW_VOL"]
    # Raw breadth ratio = 15 / 20 = 0.75 (unaffected by rank power)
    assert math.isclose(eng._breadth_history[-1], 15.0 / 20.0, rel_tol=1e-9)


def test_fms_vol_damp_scales_high_vol_only_and_keeps_raw_breadth() -> None:
    """Vol<=0.65 retains raw FMS; Vol=1.30 scales by sqrt(0.5); breadth uses raw FMS."""
    dates = pd.bdate_range("2026-01-05", periods=5)
    today = dates[-1]
    fx = _fx_series(dates, 1000.0)

    # 15 tickers all with raw FMS=5.0 and Vol20=1.30 -> damped FMS = 5.0 * sqrt(0.5) = 3.535 (< 4.5!)
    # Plus 1 calm ticker with raw FMS=8.0, Vol20=0.50 (undamped -> 8.0 >= 7.5 high tier)
    tickers = [f"HV{i:02d}" for i in range(15)] + ["CALM"]
    fms_vals = [5.0] * 15 + [8.0]
    vol_vals = [1.30] * 15 + [0.50]
    fms_df = pd.DataFrame(
        {
            "FMS": fms_vals,
            "Tradeable": [True] * 16,
            "Filter_Status": ["정상"] * 16,
            "Vol20_Ann": vol_vals,
        },
        index=tickers,
    )
    data_map = {t: _make_ohlc(dates, [100.0] * 5) for t in tickers}

    cfg = TuningConfig(
        regime_brake_mode="breadth_trend",
        min_breadth_ratio_floor=0.030,
        min_breadth_count=15,
        fms_vol_damp_ref=0.65,
        fms_vol_damp_power=0.5,
    )
    eng = TuningStrategyEngine(tuning=cfg)

    damped = eng._damp_universe_fms(fms_df)
    assert math.isclose(float(damped.loc["CALM", "FMS"]), 8.0, rel_tol=1e-9)
    assert math.isclose(float(damped.loc["HV00", "FMS"]), 5.0 * math.sqrt(0.5), rel_tol=1e-9)

    orders = eng.get_orders(today, {}, fms_df, data_map, 100_000_000.0, fx_usdkrw=fx)
    buy_tickers = {o.ticker for o in orders if o.signal_type == SignalType.BUY}

    # Raw breadth = 16/16 = 1.0 -> NORMAL (if breadth had used damped FMS, count=1 < 15 -> BRAKE would block CALM!)
    assert math.isclose(eng._breadth_history[-1], 1.0, rel_tol=1e-9)
    # CALM enters cleanly; HV tickers were damped below 4.5 so none enter
    assert buy_tickers == {"CALM"}


def test_bidaily_cadence_skips_buys_and_trend_exit_on_off_day_but_runs_stops_daily() -> None:
    """Day 0 (rebalance) buys at 1.8x budget; Day 1 (off-day) blocks buys/SELL_TREND but fires HS & TS."""
    dates = pd.bdate_range("2026-01-05", periods=7)
    day0 = dates[-2]
    day1 = dates[-1]
    fx = _fx_series(dates, 1000.0)

    cfg = TuningConfig(
        rebalance_interval_days=2,
        rebalance_budget_mult=1.8,
        trail_activation_pct=0.10,
        trail_drop_pct=0.07,
        trail_sell_fraction=0.40,
    )
    eng = TuningStrategyEngine(tuning=cfg)

    # Verify liquidation slice scaling for bi-daily cadence (20d -> 10 slices, 200k -> 400k)
    assert eng.LIQ_LARGE_SLICE_DAYS == 10
    assert math.isclose(eng.LIQ_SMALL_DAILY_KRW, 400_000.0, rel_tol=1e-9)

    # Day 0 (rebalance day): NEW_BUY enters with 1.8x high-FMS budget (900k * 1.8 = 1.62M)
    fms_d0 = pd.DataFrame(
        {"FMS": [9.0], "Tradeable": [True], "Filter_Status": ["정상"]},
        index=["NEW_BUY"],
    )
    dm_d0 = {"NEW_BUY": _make_ohlc(dates[:-1], [100.0] * 6)}
    orders_d0 = eng.get_orders(day0, {}, fms_d0, dm_d0, 100_000_000.0, fx_usdkrw=fx)
    buys_d0 = [o for o in orders_d0 if o.signal_type == SignalType.BUY]
    assert len(buys_d0) == 1
    assert math.isclose(float(buys_d0[0].target_value), 900_000.0 * 1.8, rel_tol=1e-9)

    # Day 1 (off-day):
    # - NEW_BUY (unheld, FMS=9.0): must NOT buy
    # - HELD_TREND (FMS=0.5 < 1.5): must NOT transition to OUT/SELL_TREND on off-day
    # - HELD_HS (Close=85 <= 88): MUST emit HARD_STOP_m
    # - HELD_TS (prior 3d med=112 >= 110, HWM=112, Low=103 <= 112*0.93=104.16): MUST emit TRAILING_STOP
    fms_d1 = pd.DataFrame(
        {
            "FMS": [9.0, 0.5, 6.0, 6.0],
            "Tradeable": [True, True, True, True],
            "Filter_Status": ["정상"] * 4,
        },
        index=["NEW_BUY", "HELD_TREND", "HELD_HS", "HELD_TS"],
    )
    dm_d1 = {
        "NEW_BUY": _make_ohlc(dates, [100.0] * 7),
        "HELD_TREND": _make_ohlc(dates, [100.0] * 7),
        "HELD_HS": _make_ohlc(dates, [100.0] * 6 + [85.0]),
        "HELD_TS": _make_ohlc(
            dates,
            closes=[100.0, 105.0, 112.0, 112.0, 112.0, 112.0, 106.0],
            lows=[100.0, 105.0, 112.0, 112.0, 112.0, 112.0, 103.0],
            opens=[100.0, 105.0, 112.0, 112.0, 112.0, 112.0, 109.0],
        ),
    }
    p_trend = Position("HELD_TREND", shares=10, avg_price=100.0)
    p_trend.lots = [BuyLot(date=dates[0], shares=10, price=100.0)]
    p_hs = Position("HELD_HS", shares=10, avg_price=100.0)
    p_hs.lots = [BuyLot(date=dates[0], shares=10, price=100.0)]
    p_ts = Position("HELD_TS", shares=10, avg_price=100.0)
    p_ts.lots = [BuyLot(date=dates[0], shares=10, price=100.0)]
    p_ts.highest_3d_median = 112.0

    positions = {"HELD_TREND": p_trend, "HELD_HS": p_hs, "HELD_TS": p_ts}
    orders_d1 = eng.get_orders(day1, positions, fms_d1, dm_d1, 100_000_000.0, fx_usdkrw=fx)

    assert not any(o.signal_type == SignalType.BUY for o in orders_d1)
    assert p_trend.is_in  # NOT transitioned to OUT/SELL_TREND on off-day
    hs_orders = [o for o in orders_d1 if o.ticker == "HELD_HS" and "HARD_STOP" in (o.reason or "")]
    ts_orders = [o for o in orders_d1 if o.ticker == "HELD_TS" and "TRAILING_STOP" in (o.reason or "")]
    assert len(hs_orders) == 1
    assert len(ts_orders) == 1
    assert ts_orders[0].quantity == 4  # ceil(10 * 0.40)
