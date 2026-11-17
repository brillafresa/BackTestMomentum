"""Simulation calendar bounds tied to FX / multi-market data readiness."""

from __future__ import annotations

import pandas as pd

# Live ``load_fx_for_fms`` uses yfinance ``period=10y`` → USDKRW starts here
# (observed 2016-11-17). US/HK KRW scaling cannot exist before this floor.
FX_HISTORY_FLOOR = pd.Timestamp("2016-11-17")

# Universe screens need ~200 sessions (SMA200). First decision day at/after this.
MIN_BACKTEST_START = pd.bdate_range(FX_HISTORY_FLOOR, periods=201)[-1]
