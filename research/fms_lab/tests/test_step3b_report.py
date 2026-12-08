"""Step 3B report math: equity metrics, yearly returns, closed-position trips."""

from __future__ import annotations

import math

import pandas as pd
import pytest

from research.fms_lab.report_step3b import (
    build_trips,
    equity_metrics,
    trade_metrics,
    window_return,
    yearly_returns,
)


class _Storage:
    def __init__(self, frames):
        self.frames = frames

    def load_data(self, t):
        return self.frames.get(t)


def test_equity_metrics_and_yearly():
    idx = pd.DatetimeIndex(["2019-06-28", "2019-12-31", "2020-03-31", "2020-12-31"])
    eq = pd.Series([110.0, 120.0, 90.0, 144.0], index=idx)
    m = equity_metrics(eq, 100.0)
    assert m["total_return"] == pytest.approx(0.44)
    assert m["mdd"] == pytest.approx(90.0 / 120.0 - 1.0)
    years = (idx[-1] - idx[0]).days / 365.25
    assert m["cagr"] == pytest.approx(1.44 ** (1 / years) - 1)
    assert m["calmar"] == pytest.approx(m["cagr"] / 0.25)
    y = yearly_returns(eq, 100.0)
    assert y["y2019"] == pytest.approx(0.20)
    assert y["y2020"] == pytest.approx(0.20)
    assert math.isnan(y["y2018"])
    assert window_return(eq, "2019-12-31", "2020-03-31") == pytest.approx(-0.25)
    assert math.isnan(window_return(eq, "2018-01-01", "2019-12-31"))


def test_trips_and_trade_metrics():
    bars = pd.bdate_range("2024-01-01", "2024-02-29")
    storage = _Storage({t: pd.DataFrame({"Close": 1.0}, index=bars) for t in ("A", "B", "C")})
    fills = pd.DataFrame(
        [
            ("2024-01-02", "A", "BUY", 100.0, "INITIAL_SEED", None, False),
            ("2024-01-03", "B", "BUY", 100.0, "ACCUM", None, False),
            ("2024-01-04", "B", "BUY", 100.0, "ACCUM", None, False),
            ("2024-01-05", "A", "SELL", 80.0, "HARD_STOP_m", None, True),
            ("2024-01-10", "B", "SELL", 150.0, "TRAILING_STOP_HALF_m", None, False),
            ("2024-01-17", "B", "SELL", 150.0, "", "trend_exit", True),
            ("2024-01-18", "C", "BUY", 50.0, "ACCUM", None, False),
        ],
        columns=["date", "ticker", "side", "amount_krw", "reason", "liquidation_reason", "position_closed"],
    )
    fills["date"] = pd.to_datetime(fills["date"])
    trips = build_trips(fills, storage)
    assert list(trips["ticker"]) == ["A", "B"]
    assert list(trips["exit_kind"]) == ["hard_stop", "trend_exit"]
    assert list(trips["holding_bars"]) == [3, 10]
    assert list(trips["pnl_krw"]) == [-20.0, 100.0]
    events = pd.DataFrame(
        [("2024-01-16", "B", "liquidation_start", "trend_exit", 1)],
        columns=["date", "ticker", "event", "reason", "shares"],
    )
    m = trade_metrics(fills, events, trips)
    assert m["n_buy_fills"] == 4 and m["n_buy_fills_ex_seed"] == 3
    assert m["n_sell_fills"] == 3 and m["n_hard_stop_sells"] == 1
    assert m["hard_stop_share_of_sells"] == pytest.approx(1 / 3)
    assert m["n_trailing_sells"] == 1 and m["n_trailing_full_exits"] == 0
    assert m["n_trend_exit_starts"] == 1
    assert m["closed_by_hard_stop"] == 1 and m["closed_by_trend_exit"] == 1
    assert m["win_rate"] == pytest.approx(0.5)
    assert m["payoff_ratio"] == pytest.approx(0.5 / 0.2)
    assert m["traded_notional_krw"] == pytest.approx(730.0)

    marked = build_trips(fills, storage, final_values={"C": 80.0}, end_date=pd.Timestamp("2024-01-31"))
    assert list(marked["exit_kind"]) == ["hard_stop", "trend_exit", "open_at_end"]
    assert marked["pnl_krw"].iloc[-1] == pytest.approx(30.0)
    assert marked["holding_bars"].iloc[-1] == 9
    mm = trade_metrics(fills, events, marked)
    assert mm["n_closed_positions"] == 2 and mm["n_open_at_end"] == 1
    assert mm["win_rate"] == pytest.approx(0.5)
    assert mm["win_rate_incl_open"] == pytest.approx(2 / 3)
