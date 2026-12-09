"""Explicit v1.20.0 portfolio kwargs for golden / regression harnesses.

After v1.22.0, production defaults are N2 (900k/600k, max_positions=25,
``daily_close_next_open``). Pass these into ``Backtester`` / ``StrategyEngine``
to reproduce the frozen ``backtest_prod_v120_history`` golden under
``tests/fixtures/golden/``.

How to run
----------
::

    python -m pytest tests/test_backtester_ledger.py tests/test_step4_engine_optins.py -q
"""

from __future__ import annotations

from typing import Dict

# StrategyEngine / Backtester keyword args (shared names where possible).
LEGACY_V120_STRATEGY_KWARGS: Dict = {
    "accum_high_krw": 300_000.0,
    "accum_mid_krw": 200_000.0,
    "max_positions": 100,
    "hard_stop_mode": "intraday_low",
    "unify_out_no_rescue": False,
}

LEGACY_V120_BACKTESTER_KWARGS: Dict = {
    "accum_high_krw": 300_000.0,
    "accum_mid_krw": 200_000.0,
    "max_positions": 100,
    "hard_stop_mode": "intraday_low",
    "unify_out_no_rescue": False,
}
