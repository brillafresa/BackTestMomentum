"""
Harness: Backtester fill / status ledgers and ``write_state`` (v1.21.0) — no network.

- Explicit v1.20.0 kwargs reproduce the frozen v1.20.0 golden history exactly.
- ``write_state=False`` (skip the daily full-history JSON dump) never changes decisions;
  the state file is still written on the last day.
- ``fills`` / ``status_events`` capture hard stop, trailing stop, trend exit and seed reasons
  consistently with the daily events.

How to run
----------
From repo root::

    python -m pytest tests/test_backtester_ledger.py -q
"""

from __future__ import annotations

import json

import pandas as pd
import pytest

from src.data.storage import StorageManager
from src.engine.backtester import Backtester
from src.logic.fms_lab.formulas_step25 import STEP25_M4
from tests.harness import FIXTURES, mock_fx, mock_master_list, mock_storage
from tests.harness.legacy_v120 import LEGACY_V120_BACKTESTER_KWARGS
from tests.harness.step3b_world import BT_END, BT_START, build_trend_world

GOLDEN_START = pd.Timestamp("2024-11-01")
GOLDEN_END = pd.Timestamp("2024-12-31")


def _mock_run(tmp_path, write_state: bool) -> Backtester:
    usd, jpy, hkd = mock_fx()
    bt = Backtester(
        GOLDEN_START,
        GOLDEN_END,
        storage=mock_storage(),
        fx_usdkrw=usd,
        fx_jpykrw=jpy,
        fx_hkdkrw=hkd,
        write_snapshots=False,
        write_state=write_state,
        log_dir=str(tmp_path / f"logs_{write_state}"),
        **LEGACY_V120_BACKTESTER_KWARGS,
        strategy_preset="legacy_v125",
    )
    bt.set_master_list(mock_master_list())
    bt.run()
    return bt


def _golden_view(bt: Backtester) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "date": r["date"],
                "cash": r["cash"],
                "equity": r["equity"],
                "positions": r["positions"],
                "holdings": ";".join(
                    f"{x['ticker']}:{x['shares']}:{x['status']}" for x in r["holdings"]
                ),
            }
            for r in bt.history
        ]
    )


def test_default_run_matches_v120_golden_and_write_state_is_noop(tmp_path):
    golden = pd.read_parquet(FIXTURES / "golden" / "backtest_prod_v120_history.parquet")
    on = _mock_run(tmp_path, write_state=True)
    off = _mock_run(tmp_path, write_state=False)
    pd.testing.assert_frame_equal(_golden_view(on), golden, check_exact=True)
    pd.testing.assert_frame_equal(_golden_view(off), golden, check_exact=True)
    assert on.fills == off.fills
    state = json.loads((tmp_path / "logs_False" / "simulation_state.json").read_text(encoding="utf-8"))
    assert state["current_date"] == GOLDEN_END.strftime("%Y-%m-%d")
    assert len(state["history"]) == len(off.history)


def test_ledgers_capture_reasons_consistently(tmp_path):
    storage, syms, (usd, jpy, hkd) = build_trend_world(tmp_path / "world")
    bt = Backtester(
        BT_START,
        BT_END,
        storage=StorageManager(data_dir=str(tmp_path / "world")),
        fx_usdkrw=usd,
        fx_jpykrw=jpy,
        fx_hkdkrw=hkd,
        fms_formula_id=STEP25_M4,
        write_snapshots=False,
        write_state=False,
        log_dir=str(tmp_path / "logs"),
        strategy_preset="legacy_v125",
    )
    bt.set_master_list(syms)
    bt.run()

    fills = pd.DataFrame(bt.fills)
    assert set(fills["side"]) == {"BUY", "SELL"}
    required = {
        "date", "ticker", "side", "quantity", "price", "fx", "amount_krw",
        "reason", "liquidation_reason", "position_closed",
    }
    assert required <= set(fills.columns)
    assert (fills.loc[fills["reason"] == "INITIAL_SEED", "side"] == "BUY").sum() == 4

    n_new_buys = sum(len(r["events"]["new_buys"]) for r in bt.history)
    n_hard = sum(len(r["events"]["hard_stops"]) for r in bt.history)
    n_trail = sum(len(r["events"]["trailing_stops"]) for r in bt.history)
    assert (fills["side"] == "BUY").sum() == n_new_buys
    assert fills["reason"].str.contains("HARD_STOP").sum() == n_hard
    assert fills["reason"].str.contains("TRAILING_STOP").sum() == n_trail
    assert n_hard >= 1

    ev = pd.DataFrame(bt.status_events)
    assert {"date", "ticker", "event", "reason"} <= set(ev.columns)
    starts = ev.loc[ev["event"] == "liquidation_start"]
    assert (starts["reason"] == "trend_exit").any()
    liq_sells = fills.loc[(fills["side"] == "SELL") & fills["liquidation_reason"].notna()]
    assert set(liq_sells["liquidation_reason"]) <= {"trend_exit", "force_liquidity"}
    closed = fills.loc[fills["position_closed"]]
    assert (closed["side"] == "SELL").all()
