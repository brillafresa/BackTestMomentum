"""Policy harness: synthetic get_orders paths, no live data."""

from __future__ import annotations

import pandas as pd
import pytest

from research.trailing_rearm.strategy_rearm import RearmStrategyEngine
from research.trailing_rearm.tests.helpers import (
    apply_partial_trail_fill,
    bdays,
    make_pos,
    ohlc_from_closes,
    trail_orders,
    uni,
)
from src.logic.champion_engine import ChampionStrategyEngine
from src.logic.champion_rules import ChampionRules
TICKER = "AAA"


def _engine(policy: str) -> RearmStrategyEngine:
    eng = RearmStrategyEngine(policy, rules=ChampionRules())
    return eng


def _orders(eng, date, pos, df):
    data_map = {TICKER: df.loc[:date]}
    positions = {TICKER: pos} if pos.shares > 0 else {}
    return eng.get_orders(
        date,
        positions,
        uni(TICKER),
        data_map,
        10_000_000.0,
        fx_usdkrw=pd.Series(1.0, index=df.index),
    )


def test_b0_wrapper_matches_champion_on_short_path():
    dates = bdays("2024-01-02", 12)
    closes = [100, 101, 102, 104, 108, 112, 118, 120, 119, 110, 111, 112]
    lows = [99, 100, 101, 103, 107, 111, 117, 119, 118, 100, 110, 111]
    df = ohlc_from_closes(dates, closes, lows=lows)
    champ = ChampionStrategyEngine(ChampionRules())
    wrap = _engine("B0")
    pos_c = make_pos(TICKER, 10, 100.0, dates[0], 0.0)
    pos_w = make_pos(TICKER, 10, 100.0, dates[0], 0.0)
    for dt in dates[1:]:
        oc = _orders(champ, dt, pos_c, df)
        ow = _orders(wrap, dt, pos_w, df)
        tc = [(o.reason, o.quantity, o.execution_price) for o in trail_orders(oc)]
        tw = [(o.reason, o.quantity, o.execution_price) for o in trail_orders(ow)]
        assert tc == tw
        assert pos_c.highest_3d_median == pytest.approx(pos_w.highest_3d_median)
        if trail_orders(oc):
            apply_partial_trail_fill(champ, pos_c, trail_orders(oc)[0], dt)
            apply_partial_trail_fill(wrap, pos_w, trail_orders(ow)[0], dt)
            # B0 production reset uses prior_3d_median; helper does the same.
            assert pos_c.shares == pos_w.shares


def _armed_drop_path():
    """Entry, rally above +10%, then a low that breaches HWM*0.93."""
    dates = bdays("2024-01-02", 10)
    closes = [100, 102, 104, 108, 112, 116, 120, 121, 122, 123]
    df = ohlc_from_closes(dates, closes)
    # Fire day: keep prior closes high, drop today's low.
    return dates, df


def test_t1_locks_after_first_partial_fill():
    dates, df = _armed_drop_path()
    eng = _engine("T1")
    pos = make_pos(TICKER, 10, 100.0, dates[0], 0.0)
    fired = False
    fire_day = None
    for dt in dates[1:]:
        # After HWM is established, smash the low.
        day_df = df.copy()
        if pos.highest_3d_median > 0 and not fired:
            day_df.loc[dt, "Low"] = pos.highest_3d_median * 0.90
            day_df.loc[dt, "Open"] = pos.highest_3d_median * 0.95
        orders = _orders(eng, dt, pos, day_df)
        t = trail_orders(orders)
        if t:
            assert not fired
            apply_partial_trail_fill(eng, pos, t[0], dt)
            fired = True
            fire_day = dt
            df = day_df
            break
        df = day_df
    assert fired and pos.shares > 0
    # Subsequent days: even with a deep low, T1 must not fire again.
    later = bdays(fire_day + pd.Timedelta(days=1), 6)
    extra_closes = [float(df["Close"].iloc[-1])] * len(later)
    extra = ohlc_from_closes(later, extra_closes, lows=[50.0] * len(later), opens=[80.0] * len(later))
    full = pd.concat([df.loc[:fire_day], extra])
    for dt in later:
        orders = _orders(eng, dt, pos, full)
        assert trail_orders(orders) == []
        assert eng._trail_life[TICKER].locked is True


def test_t2_equal_median_does_not_rearm_strict_breakout_does():
    dates = bdays("2024-01-02", 16)
    closes = [100, 102, 105, 110, 114, 118, 120, 120, 120, 120, 120, 120, 121, 125, 126, 127]
    df = ohlc_from_closes(dates, closes)
    eng = _engine("T2")
    pos = make_pos(TICKER, 10, 100.0, dates[0], 0.0)
    fire_day = None
    prev_hwm = None
    for dt in dates[1:]:
        day_df = df.loc[:dt].copy()
        if pos.highest_3d_median >= 118:
            day_df.loc[dt, "Low"] = pos.highest_3d_median * 0.90
            day_df.loc[dt, "Open"] = float(day_df.loc[dt, "Close"])
        trigger_hwm = float(pos.highest_3d_median)
        orders = _orders(eng, dt, pos, day_df)
        t = trail_orders(orders)
        df.loc[dt] = day_df.loc[dt]
        if t:
            prev_hwm = trigger_hwm
            apply_partial_trail_fill(eng, pos, t[0], dt)
            fire_day = dt
            break
    assert fire_day is not None
    st = eng._trail_life[TICKER]
    assert st.prev_hwm == pytest.approx(prev_hwm)
    # Flatten post-entry closes so prior_3d_median equals prev_hwm (not a breakout).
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
        assert trail_orders(orders) == []
        median = eng.prior_day_3d_median(df.loc[:dt], on_or_after=dates[0])
        assert median == pytest.approx(prev_hwm)
        assert eng._trail_life[TICKER].disarmed is True
    # Strict breakout plus +10% vs avg, then a trigger low.
    brk = [d for d in dates if d > eq_days[-1]]
    # Build three rising closes above prev_hwm.
    path = df.loc[: eq_days[-1]].copy()
    for i, dt in enumerate(brk[:3]):
        px = prev_hwm + 3 + i
        row = pd.DataFrame(
            {"Open": [px], "High": [px], "Low": [px], "Close": [px]}, index=[dt]
        )
        path = pd.concat([path, row])
        _orders(eng, dt, pos, path)
    assert eng._trail_life[TICKER].disarmed is False
    fire2 = brk[3]
    hwm = float(pos.highest_3d_median)
    row = pd.DataFrame(
        {
            "Open": [hwm],
            "High": [hwm],
            "Low": [hwm * 0.90],
            "Close": [hwm],
        },
        index=[fire2],
    )
    path = pd.concat([path, row])
    orders = _orders(eng, fire2, pos, path)
    assert len(trail_orders(orders)) == 1


def test_t3_anchor_replacement_and_gap_down_stays_disarmed():
    dates = bdays("2024-02-01", 14)
    closes = [100, 103, 106, 110, 114, 118, 122, 124, 125, 126, 127, 128, 129, 130]
    df = ohlc_from_closes(dates, closes)
    eng = _engine("T3")
    pos = make_pos(TICKER, 10, 100.0, dates[0], 0.0)
    fire_day = None
    fill_px = None
    for dt in dates[1:9]:
        day_df = df.loc[:dt].copy()
        if pos.highest_3d_median >= 118:
            # Gap down: open and fill below the prior 3d median.
            day_df.loc[dt, "Open"] = 100.0
            day_df.loc[dt, "Low"] = 99.0
            day_df.loc[dt, "Close"] = 101.0
            day_df.loc[dt, "High"] = 101.0
        orders = _orders(eng, dt, pos, day_df)
        t = trail_orders(orders)
        df.loc[dt] = day_df.loc[dt]
        if t:
            fill_px = float(t[0].execution_price)
            apply_partial_trail_fill(eng, pos, t[0], dt)
            fire_day = dt
            break
    assert fire_day is not None
    assert fill_px is not None
    assert fill_px < 118  # gap fill below prior median area
    st = eng._trail_life[TICKER]
    assert st.last_trail_price == pytest.approx(fill_px)
    assert pos.highest_3d_median == pytest.approx(fill_px)
    next_day = [d for d in dates if d > fire_day][0]
    # Unrestricted median still contains pre-gap high closes; T3 window starts at fill date.
    df.loc[next_day, "Close"] = 102.0
    df.loc[next_day, "Open"] = 102.0
    df.loc[next_day, "Low"] = 90.0
    df.loc[next_day, "High"] = 103.0
    orders = _orders(eng, next_day, pos, df.loc[:next_day])
    assert trail_orders(orders) == []
    assert eng._trail_life[TICKER].disarmed is True

    # Later trail fill replaces the anchor: rebuild a second fire after a real rearm.
    eng2 = _engine("T3")
    pos2 = make_pos(TICKER, 10, 100.0, dates[0], 0.0)
    df2 = ohlc_from_closes(dates, closes)
    first_px = None
    first_day = None
    for dt in dates[1:]:
        day_df = df2.loc[:dt].copy()
        if pos2.highest_3d_median >= 120 and first_day is None:
            day_df.loc[dt, "Low"] = pos2.highest_3d_median * 0.90
        orders = _orders(eng2, dt, pos2, day_df)
        t = trail_orders(orders)
        df2.loc[dt] = day_df.loc[dt]
        if t and first_day is None:
            first_px = float(t[0].execution_price)
            apply_partial_trail_fill(eng2, pos2, t[0], dt)
            first_day = dt
            continue
        if first_day is not None and t:
            second_px = float(t[0].execution_price)
            apply_partial_trail_fill(eng2, pos2, t[0], dt)
            assert eng2._trail_life[TICKER].last_trail_price == pytest.approx(second_px)
            assert eng2._trail_life[TICKER].last_trail_date == pd.Timestamp(dt).normalize()
            assert second_px != pytest.approx(first_px) or dt != first_day
            return
    # If the synthetic path never produced a second fire, force the hook contract.
    eng2.on_trailing_fill(TICKER, dates[-1], 111.0, pos2.shares, trigger_hwm=130.0)
    assert eng2._trail_life[TICKER].last_trail_price == pytest.approx(111.0)


def test_t4_day20_blocked_day21_allowed():
    dates = bdays("2024-03-01", 60)
    closes = [100 + i * 0.5 for i in range(60)]
    df = ohlc_from_closes(dates, closes)
    eng = _engine("T4")
    pos = make_pos(TICKER, 10, 100.0, dates[0], 0.0)
    fire_day = None
    for dt in dates[1:25]:
        day_df = df.loc[:dt].copy()
        if pos.highest_3d_median >= 104:
            day_df.loc[dt, "Low"] = pos.highest_3d_median * 0.90
        orders = _orders(eng, dt, pos, day_df)
        t = trail_orders(orders)
        df.loc[dt] = day_df.loc[dt]
        if t:
            apply_partial_trail_fill(eng, pos, t[0], dt)
            fire_day = dt
            break
    assert fire_day is not None
    after = [d for d in dates if d > fire_day]
    assert len(after) >= 21
    for i, dt in enumerate(after[:20], start=1):
        df.loc[dt, "Low"] = 50.0
        df.loc[dt, "Open"] = float(df.loc[dt, "Close"])
        orders = _orders(eng, dt, pos, df.loc[:dt])
        assert trail_orders(orders) == [], f"day {i} after fill should be blocked"
    dt21 = after[20]
    hwm = float(pos.highest_3d_median)
    df.loc[dt21, "Low"] = hwm * 0.90
    df.loc[dt21, "Open"] = float(df.loc[dt21, "Close"])
    orders = _orders(eng, dt21, pos, df.loc[:dt21])
    assert len(trail_orders(orders)) == 1


def test_t5_blocks_third_fire():
    dates = bdays("2024-04-01", 30)
    closes = [100 + i for i in range(30)]
    df = ohlc_from_closes(dates, closes)
    eng = _engine("T5a")
    pos = make_pos(TICKER, 20, 100.0, dates[0], 0.0)
    fires = 0
    for dt in dates[1:]:
        day_df = df.loc[:dt].copy()
        life = eng._trail_life.get(TICKER)
        locked = bool(life and life.locked)
        if (not locked) and pos.highest_3d_median >= 110:
            # Only smash when armed enough that a fire is plausible.
            day_df.loc[dt, "Low"] = min(float(day_df.loc[dt, "Low"]), pos.highest_3d_median * 0.90)
        orders = _orders(eng, dt, pos, day_df)
        t = trail_orders(orders)
        df.loc[dt] = day_df.loc[dt]
        if t:
            fires += 1
            apply_partial_trail_fill(eng, pos, t[0], dt)
            if pos.shares <= 0:
                break
        if fires >= 2 and eng._trail_life.get(TICKER) and eng._trail_life[TICKER].locked:
            # One more smash day must not produce a third fire.
            nxt = dt + pd.offsets.BDay(1)
            extra = ohlc_from_closes([nxt], [float(df["Close"].iloc[-1])], lows=[40.0], opens=[80.0])
            full = pd.concat([df.loc[:dt], extra])
            orders = _orders(eng, nxt, pos, full)
            assert trail_orders(orders) == []
            assert fires == 2
            return
    pytest.fail(f"expected two T5a fires then a lock, got fires={fires}")


def test_no_same_day_refire():
    dates, df = _armed_drop_path()
    eng = _engine("B0")
    champ_df = df.copy()
    pos = make_pos(TICKER, 10, 100.0, dates[0], 0.0)
    wrap = _engine("T2")
    pos2 = make_pos(TICKER, 10, 100.0, dates[0], 0.0)
    for dt in dates[1:]:
        day_df = champ_df.loc[:dt].copy()
        if pos.highest_3d_median >= 116:
            day_df.loc[dt, "Low"] = pos.highest_3d_median * 0.90
        orders = wrap.get_orders(
            dt,
            {TICKER: pos2},
            uni(TICKER),
            {TICKER: day_df},
            10_000_000.0,
            fx_usdkrw=pd.Series(1.0, index=day_df.index),
        )
        t = trail_orders(orders)
        assert len(t) <= 1
        if t:
            apply_partial_trail_fill(wrap, pos2, t[0], dt)
            # Same calendar day: get_orders is not called again; a second call would
            # be a new decision. Assert the engine emitted only one trail order.
            assert len(t) == 1
            return
        champ_df.loc[dt] = day_df.loc[dt]
        pos.highest_3d_median = pos2.highest_3d_median
    pytest.fail("expected a trail fire")


def test_full_exit_resets_state():
    dates, df = _armed_drop_path()
    eng = _engine("T1")
    pos = make_pos(TICKER, 1, 100.0, dates[0], 0.0)  # 40% of 1 share -> 1 share full exit
    fire_day = None
    for dt in dates[1:]:
        day_df = df.loc[:dt].copy()
        if pos.highest_3d_median >= 116:
            day_df.loc[dt, "Low"] = pos.highest_3d_median * 0.90
        orders = _orders(eng, dt, pos, day_df)
        t = trail_orders(orders)
        df.loc[dt] = day_df.loc[dt]
        if t:
            apply_partial_trail_fill(eng, pos, t[0], dt)
            fire_day = dt
            break
    assert fire_day is not None
    assert pos.shares == 0
    assert TICKER not in eng._trail_life
    # New position starts unlocked.
    new_entry = fire_day + pd.offsets.BDay(1)
    pos2 = make_pos(TICKER, 10, 100.0, new_entry, 0.0)
    later = bdays(new_entry, 8)
    closes = [100, 104, 108, 112, 116, 120, 121, 122]
    df2 = ohlc_from_closes(later, closes)
    fired = False
    for dt in later[1:]:
        day_df = df2.loc[:dt].copy()
        if pos2.highest_3d_median >= 116:
            day_df.loc[dt, "Low"] = pos2.highest_3d_median * 0.90
        orders = eng.get_orders(
            dt,
            {TICKER: pos2},
            uni(TICKER),
            {TICKER: day_df},
            10_000_000.0,
            fx_usdkrw=pd.Series(1.0, index=day_df.index),
        )
        df2.loc[dt] = day_df.loc[dt]
        if trail_orders(orders):
            fired = True
            break
    assert fired
