"""
Harness: v1.22.0 N2 production defaults (engine + dashboard launch path).

- Bare ``StrategyEngine`` / ``Backtester`` use 900k/600k, max_positions=25,
  ``daily_close_next_open``, trail ``intraday_low``, guard None, force_liq True.
- ``build_run_command`` never injects strategy overrides (dashboard inherits defaults).

    python -m pytest tests/test_n2_production_defaults.py -q
"""

from __future__ import annotations

import pytest

from src.dashboard.run_config import build_run_command
from src.engine.backtester import Backtester
from src.logic.strategy import StrategyEngine
from src.metadata import APP_VERSION


def test_strategy_engine_n2_defaults():
    eng = StrategyEngine()
    assert eng.ACCUM_BUDGET_HIGH_FMS_KRW == 900_000.0
    assert eng.ACCUM_BUDGET_MID_FMS_KRW == 600_000.0
    assert eng.max_positions == 25
    assert eng.hard_stop_mode == StrategyEngine.HARD_STOP_DAILY_CLOSE_NEXT_OPEN
    assert eng.force_liq_on_cap is True
    assert eng.intraday_hard_stop_guard_pct is None
    assert eng.trailing_stop_mode == StrategyEngine.TRAILING_STOP_INTRADAY_LOW
    assert eng.trailing_intraday_guard_pct is None
    assert eng.TRAIL_ACTIVATION_MULT == pytest.approx(1.07)
    assert eng.TRAIL_TRIGGER_MULT == pytest.approx(0.93)
    assert eng.unify_out_no_rescue is True
    assert not hasattr(eng, "replace_weakest_at_cap")


def test_backtester_fms_meta_mirrors_n2(tmp_path):
    bt = Backtester(
        "2024-11-01",
        "2024-11-05",
        seed_symbols=[],
        write_snapshots=False,
        write_state=False,
        log_dir=str(tmp_path / "logs"),
        strategy_preset="legacy_v125",
    )
    assert bt.strategy.max_positions == 25
    assert bt.strategy.hard_stop_mode == "daily_close_next_open"
    assert bt._fms_meta["accum_high_krw"] == 900_000.0
    assert bt._fms_meta["accum_mid_krw"] == 600_000.0
    assert bt._fms_meta["max_positions"] == 25
    assert bt._fms_meta["hard_stop_mode"] == "daily_close_next_open"
    assert bt._fms_meta["trailing_stop_mode"] == "intraday_low"
    assert bt._fms_meta["force_liq_on_cap"] is True
    assert bt._fms_meta["intraday_hard_stop_guard_pct"] is None
    assert bt._fms_meta["unify_out_no_rescue"] is True
    assert "replace_weakest_at_cap" not in bt._fms_meta
    assert APP_VERSION == "v2.0.0"


def test_dashboard_run_command_has_no_strategy_overrides():
    cmd = build_run_command("python", "random")
    assert cmd == ["python", "-m", "src.main", "--full"]
    fixed = build_run_command(
        "python", "fixed", start_date="2021-03-04", days=252, no_fetch=True
    )
    joined = " ".join(fixed)
    assert "accum" not in joined
    assert "hard_stop" not in joined
    assert "max_positions" not in joined
