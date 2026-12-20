"""Harness: v2.0.0 champion rules (promoted from W45D_P4_TrailMid).

Isolation: synthetic in-memory frames only. No live data, no yfinance,
no ``src/data/fetcher.py``. One block per promoted rule:

(a) HK exclusion          (b) no rebuy after trailing
(c) trailing +10/-7/40    (d) breadth_trend brake
(e) market index gate     (f) dynamic budget (P4)
(g) per-position KRW cap  + preset / contract checks
"""

from __future__ import annotations

import pandas as pd
import pytest

from src.logic.champion_engine import (
    ChampionStrategyEngine,
    build_gate_index_series,
    build_strategy_engine,
)
from src.logic.champion_rules import (
    DEFAULT_STRATEGY_PRESET,
    PRESET_LEGACY_V125,
    PRESET_V200,
    PRESET_V210,
    ChampionRules,
    champion_rules_for,
)
from src.logic.trailing_rearm import TrailingRearmStrategyEngine
from src.logic.strategy import BuyLot, Position, SignalType, StrategyEngine

DATE = pd.Timestamp("2024-06-03")


def _uni(rows):
    """rows: [(ticker, fms, tradeable)] -> universe_fms frame indexed by ticker."""
    return pd.DataFrame(
        {"FMS": [r[1] for r in rows], "Tradeable": [r[2] for r in rows]},
        index=[r[0] for r in rows],
    )


def _engine(**overrides) -> ChampionStrategyEngine:
    eng = ChampionStrategyEngine(ChampionRules(**overrides))
    eng._ctx_current_equity = 300_000_000.0
    eng._ctx_effective_cap_krw = None
    eng._ctx_positions = {}
    eng._ctx_data_map = {}
    eng._ctx_date = None
    return eng


def _ohlc(price: float, date: pd.Timestamp = DATE) -> pd.DataFrame:
    return pd.DataFrame(
        {"Open": [price], "High": [price], "Low": [price], "Close": [price]},
        index=[date],
    )


# ---------------------------------------------------------------------------
# Preset / contract
# ---------------------------------------------------------------------------
def test_default_preset_is_v210_t2_and_v200_stays_b0():
    assert DEFAULT_STRATEGY_PRESET == PRESET_V210 == "v2.1.0"
    assert champion_rules_for(None) == ChampionRules()
    assert champion_rules_for(PRESET_V210) == ChampionRules()
    assert champion_rules_for(PRESET_V200) == ChampionRules()


def test_champion_rules_match_w45d_p4_trailmid():
    r = ChampionRules()
    assert r.exclude_markets == (".HK",)
    assert r.no_rebuy_after_trailing is True
    assert r.max_position_cost_krw == 9_000_000.0
    assert r.regime_brake_mode == "breadth_trend"
    assert (r.breadth_ma_short, r.breadth_ma_long) == (5, 60)
    assert r.min_breadth_ratio_floor == pytest.approx(0.030)
    assert r.min_breadth_count == 15
    assert r.market_index_gate is True
    assert r.index_gate_smas == (50, 100)
    assert r.dynamic_budget_equity_pct == (0.0040, 0.0027)
    assert r.dynamic_cap_equity_pct == pytest.approx(0.045)
    assert r.trail_activation_pct == pytest.approx(0.10)
    assert r.trail_drop_pct == pytest.approx(0.07)
    assert r.trail_sell_fraction == pytest.approx(0.40)


def test_legacy_preset_builds_plain_v125_engine():
    assert champion_rules_for(PRESET_LEGACY_V125) is None
    legacy = build_strategy_engine(PRESET_LEGACY_V125)
    assert type(legacy) is StrategyEngine
    assert type(build_strategy_engine(PRESET_V200)) is ChampionStrategyEngine
    assert isinstance(build_strategy_engine(PRESET_V210), TrailingRearmStrategyEngine)
    assert isinstance(build_strategy_engine(None), TrailingRearmStrategyEngine)


def test_unknown_preset_is_rejected():
    with pytest.raises(ValueError):
        champion_rules_for("v9.9.9")


def test_champion_rejects_knobs_outside_its_contract():
    with pytest.raises(ValueError):
        ChampionStrategyEngine(ChampionRules(), trailing_stop_mode="daily_close_next_open")
    with pytest.raises(ValueError):
        ChampionStrategyEngine(ChampionRules(), unify_out_no_rescue=False)
    with pytest.raises(ValueError):
        ChampionStrategyEngine(ChampionRules(), intraday_hard_stop_guard_pct=0.2)


def test_trail_geometry_wired_into_base_multipliers():
    eng = _engine()
    assert eng.TRAIL_ACTIVATION_MULT == pytest.approx(1.10)
    assert eng.TRAIL_TRIGGER_MULT == pytest.approx(0.93)


# ---------------------------------------------------------------------------
# (a) HK exclusion
# ---------------------------------------------------------------------------
def test_a_hk_excluded_from_buy_budget_but_us_and_kr_buy():
    eng = _engine()
    uni = _uni([("0700.HK", 9.0, True), ("VOO", 9.0, True), ("005930.KS", 5.0, True)])
    assert eng._is_excluded_market("0700.HK") is True
    assert eng._get_target_value("0700.HK", uni, set()) == 0.0
    # High tier: max(900k, 300M * 0.40%) = 1.2M
    assert eng._get_target_value("VOO", uni, set()) == pytest.approx(1_200_000.0)
    # Mid tier: max(600k, 300M * 0.27%) = 810k
    assert eng._get_target_value("005930.KS", uni, set()) == pytest.approx(810_000.0)


def test_a_hk_excluded_from_breadth_denominator():
    eng = _engine()
    uni = _uni([("VOO", 5.0, True), ("QQQ", 5.0, True), ("IAU", 5.0, True)]
               + [(f"{i:04d}.HK", 9.0, True) for i in range(10)])
    eng._compute_regime_state(DATE, uni)
    assert eng._breadth_history[-1] == pytest.approx(1.0)  # 3/3, HK ignored


# ---------------------------------------------------------------------------
# (b) No rebuy after trailing
# ---------------------------------------------------------------------------
def test_b_no_rebuy_after_trailing_blocks_budget():
    uni = _uni([("VOO", 9.0, True)])
    eng = _engine()
    eng._trailing_triggered.add("VOO")
    assert eng._get_target_value("VOO", uni, set()) == 0.0

    eng_allow = _engine(no_rebuy_after_trailing=False)
    eng_allow._trailing_triggered.add("VOO")
    assert eng_allow._get_target_value("VOO", uni, set()) == pytest.approx(1_200_000.0)


# ---------------------------------------------------------------------------
# (c) Trailing +10% / -7% / 40% sell fraction
# ---------------------------------------------------------------------------
def test_c_trailing_sell_quantity_uses_40pct_ceiling_with_min_one_share():
    eng = _engine()
    assert eng._trailing_sell_qty(10) == 4
    assert eng._trailing_sell_qty(7) == 3   # ceil(2.8)
    assert eng._trailing_sell_qty(2) == 1   # ceil(0.8)
    assert eng._trailing_sell_qty(1) == 1   # max(1, ceil(0.4))


def test_c_trailing_sell_quantity_never_exceeds_holding():
    eng = _engine(trail_sell_fraction=1.0)
    assert eng._trailing_sell_qty(5) == 5


# ---------------------------------------------------------------------------
# (d) Breadth trend brake
# ---------------------------------------------------------------------------
def _dates(n: int):
    return pd.bdate_range("2024-01-01", periods=n)


def test_d_breadth_trend_normal_when_breadth_stable():
    eng = _engine()
    up = _uni([(f"T{i:02d}", 5.0, True) for i in range(20)])
    states = [eng._compute_regime_state(d, up) for d in _dates(6)]
    assert states == ["NORMAL"] * 6


def test_d_breadth_trend_brake_zero_on_cooling_and_below_floor():
    eng = _engine()
    up = _uni([(f"T{i:02d}", 5.0, True) for i in range(20)])
    dn = _uni([(f"T{i:02d}", 0.0, True) for i in range(20)])
    days = _dates(7)
    for d in days[:6]:
        eng._compute_regime_state(d, up)
    assert eng._compute_regime_state(days[6], dn) == "BRAKE_ZERO"


def test_d_breadth_trend_brake_half_on_cooling_only():
    eng = _engine()
    up = _uni([(f"T{i:02d}", 5.0, True) for i in range(20)])
    mid = _uni([(f"T{i:02d}", 5.0 if i < 16 else 0.0, True) for i in range(20)])  # 16/20
    days = _dates(7)
    for d in days[:6]:
        eng._compute_regime_state(d, up)
    assert eng._compute_regime_state(days[6], mid) == "BRAKE_HALF"


def test_d_breadth_mode_none_disables_brake():
    eng = _engine(regime_brake_mode="none")
    dn = _uni([(f"T{i:02d}", 0.0, True) for i in range(20)])
    assert eng._compute_regime_state(DATE, dn) == "NORMAL"


# ---------------------------------------------------------------------------
# (e) Per-market index gate (SMA 50 / 100)
# ---------------------------------------------------------------------------
def _series(values):
    return pd.Series(values, index=pd.bdate_range("2019-01-01", periods=len(values)), dtype=float)


def test_e_index_gate_three_tier():
    normal = _series([90.0] * 50 + [100.0] * 49 + [101.0])
    half = _series([90.0] * 50 + [100.0] * 49 + [98.0])
    zero = _series([100.0] * 99 + [95.0])
    last = lambda s: s.index[-1]  # noqa: E731
    assert ChampionStrategyEngine._eval_index_gate(normal, last(normal), 50, 100) == "NORMAL"
    assert ChampionStrategyEngine._eval_index_gate(half, last(half), 50, 100) == "BRAKE_HALF"
    assert ChampionStrategyEngine._eval_index_gate(zero, last(zero), 50, 100) == "BRAKE_ZERO"


def test_e_index_gate_feeds_market_states_and_effective_gate():
    voo = _series([100.0] * 99 + [95.0])   # -> USA BRAKE_ZERO
    kr = _series([90.0] * 50 + [100.0] * 49 + [98.0])  # -> KOR BRAKE_HALF
    eng = _engine()
    eng._voo_krw = voo
    eng._kr_idx = kr
    states = eng._compute_market_states(voo.index[-1])
    assert states == {"USA": "BRAKE_ZERO", "KOR": "BRAKE_HALF"}
    eng._ctx_market_states = states
    eng._ctx_regime_state = "NORMAL"
    assert eng._effective_gate_state("VOO") == "BRAKE_ZERO"
    assert eng._effective_gate_state("005930.KS") == "BRAKE_HALF"
    assert eng._effective_gate_state("AAPL") == "BRAKE_ZERO"


def test_e_index_gate_disabled_returns_no_market_states():
    eng = _engine(market_index_gate=False)
    eng._voo_krw = _series([100.0] * 99 + [95.0])
    assert eng._compute_market_states(eng._voo_krw.index[-1]) == {}


# ---------------------------------------------------------------------------
# (f) Dynamic budget (P4 sizing)
# ---------------------------------------------------------------------------
def test_f_dynamic_budget_scales_with_equity_and_floors():
    uni = _uni([("VOO", 9.0, True)])
    eng = _engine()
    eng._ctx_current_equity = 500_000_000.0
    assert eng._get_target_value("VOO", uni, set()) == pytest.approx(2_000_000.0)
    eng._ctx_current_equity = 100_000_000.0
    assert eng._get_target_value("VOO", uni, set()) == pytest.approx(900_000.0)


def test_f_brake_half_halves_dynamic_budget():
    uni = _uni([("VOO", 9.0, True)])
    eng = _engine()
    eng._ctx_regime_state = "BRAKE_HALF"
    assert eng._get_target_value("VOO", uni, set()) == pytest.approx(600_000.0)
    eng._ctx_regime_state = "BRAKE_ZERO"
    assert eng._get_target_value("VOO", uni, set()) == 0.0


def test_f_below_exit_or_untradeable_gets_no_budget():
    eng = _engine()
    assert eng._get_target_value("VOO", _uni([("VOO", 1.0, True)]), set()) == 0.0
    assert eng._get_target_value("VOO", _uni([("VOO", 9.0, False)]), set()) == 0.0


# ---------------------------------------------------------------------------
# (g) Per-position KRW cap (max(9M, 4.5% equity))
# ---------------------------------------------------------------------------
def test_g_effective_cap_is_max_of_floor_and_equity_pct():
    eng = _engine()
    assert eng._compute_effective_cap_krw(300_000_000.0) == pytest.approx(13_500_000.0)
    assert eng._compute_effective_cap_krw(100_000_000.0) == pytest.approx(9_000_000.0)


def test_g_held_position_is_clamped_to_remaining_cap():
    uni = _uni([("005930.KS", 9.0, True)])
    eng = _engine()
    held = Position(
        ticker="005930.KS",
        shares=10,
        avg_price=50_000.0,
        lots=[BuyLot(pd.Timestamp("2024-05-01"), 50_000.0, 10)],
    )
    eng._ctx_positions = {"005930.KS": held}
    eng._ctx_date = DATE
    eng._ctx_data_map = {"005930.KS": _ohlc(50_000.0)}
    eng._ctx_effective_cap_krw = 1_000_000.0  # remaining = 1.0M - 0.5M cost = 0.5M
    assert eng._get_target_value("005930.KS", uni, set()) == pytest.approx(500_000.0)

    eng._ctx_effective_cap_krw = 500_000.0  # no room left
    assert eng._get_target_value("005930.KS", uni, set()) == 0.0


def test_g_held_position_blocked_when_one_share_exceeds_remaining():
    uni = _uni([("005930.KS", 9.0, True)])
    eng = _engine()
    held = Position(
        ticker="005930.KS",
        shares=10,
        avg_price=50_000.0,
        lots=[BuyLot(pd.Timestamp("2024-05-01"), 50_000.0, 10)],
    )
    eng._ctx_positions = {"005930.KS": held}
    eng._ctx_date = DATE
    eng._ctx_data_map = {"005930.KS": _ohlc(600_000.0)}  # one share > remaining
    eng._ctx_effective_cap_krw = 1_000_000.0
    assert eng._get_target_value("005930.KS", uni, set()) == 0.0


# ---------------------------------------------------------------------------
# Index series builder (injectable; no hidden fetch)
# ---------------------------------------------------------------------------
def test_build_gate_index_series_uses_adj_close_and_fx():
    idx = pd.bdate_range("2024-01-01", periods=5)
    voo = pd.DataFrame({"Close": [10.0] * 5, "Adj Close": [10.0, 11.0, 12.0, 13.0, 14.0]}, index=idx)
    kr = pd.DataFrame({"Close": [1.0] * 5, "Adj Close": [100.0, 101.0, 102.0, 103.0, 104.0]}, index=idx)
    fx = pd.Series(1300.0, index=idx)
    voo_krw, kr_idx = build_gate_index_series(voo, kr, fx)
    assert voo_krw.iloc[0] == pytest.approx(10.0 * 1300.0)
    assert kr_idx.iloc[-1] == pytest.approx(104.0)
    assert build_gate_index_series(None, kr, fx) == (None, None)
    assert build_gate_index_series(voo, kr, None) == (None, None)


# ---------------------------------------------------------------------------
# End-to-end smoke on a synthetic one-day universe
# ---------------------------------------------------------------------------
def test_get_orders_smoke_buys_kr_and_skips_hk():
    """20 KR names keep breadth above min_breadth_count (15); one HK name must never buy."""
    eng = _engine()
    kr = [(f"{i:06d}.KS", 9.0, True) for i in range(20)]
    uni = _uni(kr + [("0700.HK", 9.0, True)])
    data = {t: _ohlc(50_000.0) for t, _, _ in kr}
    data["0700.HK"] = _ohlc(400_000.0)
    orders = eng.get_orders(
        date=DATE,
        positions={},
        universe_fms=uni,
        data_map=data,
        cash_balance=300_000_000.0,
    )
    buys = [o for o in orders if o.signal_type == SignalType.BUY]
    assert {o.ticker for o in buys} == {t for t, _, _ in kr}
    assert all(o.target_value == pytest.approx(1_200_000.0) for o in buys)
    assert all(o.ticker != "0700.HK" for o in orders)


def test_breadth_brake_blocks_new_entries_on_thin_universe():
    """Only 1 eligible name (< min_breadth_count) -> BRAKE_HALF blocks new entries."""
    eng = _engine()
    uni = _uni([("005930.KS", 9.0, True)])
    orders = eng.get_orders(
        date=DATE,
        positions={},
        universe_fms=uni,
        data_map={"005930.KS": _ohlc(50_000.0)},
        cash_balance=300_000_000.0,
    )
    assert [o for o in orders if o.signal_type == SignalType.BUY] == []


# ---------------------------------------------------------------------------
# CLI wiring
# ---------------------------------------------------------------------------
def test_cli_defaults_to_champion_and_legacy_flag_pins_v125():
    from src.main import backtester_kwargs_for, parse_run_args

    default_args = parse_run_args(["--start-date", "2021-03-04", "--days", "252", "--no-fetch"])
    assert default_args.strategy_preset == "v2.1.0"
    default_kw = backtester_kwargs_for(default_args) or {}
    assert "strategy_preset" not in default_kw

    frozen_args = parse_run_args(
        ["--start-date", "2021-03-04", "--days", "252", "--no-fetch", "--strategy-preset", "v2.0.0"]
    )
    assert (backtester_kwargs_for(frozen_args) or {})["strategy_preset"] == "v2.0.0"

    legacy_args = parse_run_args(
        ["--start-date", "2021-03-04", "--days", "252", "--no-fetch", "--strategy-preset", "legacy_v125"]
    )
    assert (backtester_kwargs_for(legacy_args) or {})["strategy_preset"] == "legacy_v125"
