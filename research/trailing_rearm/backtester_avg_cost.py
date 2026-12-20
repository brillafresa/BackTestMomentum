"""Research backtesters for trailing-rearm Stage 1.

``AvgCostBacktester`` subclasses ``Backtester`` and overrides ``execute_orders``
only. ``FifoRearmBacktester`` keeps production FIFO fills and notifies the
strategy after trailing fills so policy state updates after the decision.
"""

from __future__ import annotations

from typing import List, Optional

import numpy as np
import pandas as pd

from src.engine.backtester import Backtester
from src.logic.currency import fx_rate_to_krw, fx_series_ready_for_ticker, has_bar_on
from src.logic.strategy import BuyLot, Order, Position, SignalType, ActionStatus


def _notify_trailing_fills(bt: Backtester, fills_before: int, pending_hwm: dict) -> None:
    strategy = bt.strategy
    hook = getattr(strategy, "on_trailing_fill", None)
    if not callable(hook):
        return
    for fill in bt.fills[fills_before:]:
        reason = str(fill.get("reason") or "")
        if fill.get("side") != "SELL" or "TRAILING_STOP" not in reason:
            continue
        ticker = str(fill["ticker"])
        shares_left = 0
        if ticker in bt.positions:
            shares_left = int(bt.positions[ticker].shares)
        price = fill.get("price")
        hook(
            ticker,
            pd.Timestamp(fill["date"]),
            None if price is None else float(price),
            shares_left,
            trigger_hwm=pending_hwm.get(ticker),
        )
        if (
            shares_left > 0
            and ticker in bt.positions
            and getattr(getattr(strategy, "policy", None), "trail_price_anchor", False)
            and price is not None
            and float(price) > 0
        ):
            bt.positions[ticker].highest_3d_median = float(price)


def _pending_trigger_hwm(strategy) -> dict:
    out = {}
    life = getattr(strategy, "_trail_life", None) or {}
    for ticker, st in life.items():
        if getattr(st, "pending_prev_hwm", None) is not None:
            out[ticker] = float(st.pending_prev_hwm)
    return out


class FifoRearmBacktester(Backtester):
    """Production FIFO fills. ``Backtester.execute_orders`` already calls the fill hook.

    Kept as a named research alias so Stage-1 runners do not double-notify after
    the v2.1.0 production hook landed.
    """


class AvgCostBacktester(Backtester):
    """Average-cost lots: partial sells keep ``avg_price``; first entry date stays."""

    def execute_orders(self, orders: List[Order], execute_date: pd.Timestamp):
        pending = _pending_trigger_hwm(self.strategy)
        n0 = len(self.fills)
        sorted_orders = sorted(
            orders,
            key=lambda o: (
                0 if o.signal_type == SignalType.SELL else 1,
                -float(getattr(o, "priority", 0.0) or 0.0),
            ),
        )
        for order in sorted_orders:
            price = 0.0
            fx = fx_rate_to_krw(
                order.ticker,
                execute_date,
                self._fx_usdkrw,
                self._fx_jpykrw,
                self._fx_hkdkrw,
            )

            if order.execution_price is not None:
                price = order.execution_price
            else:
                df = self._ticker_frame(order.ticker)
                if df is None or not has_bar_on(df, execute_date):
                    continue
                idx = pd.DatetimeIndex(df.index).normalize()
                target = pd.Timestamp(execute_date).normalize()
                rows = df.loc[idx == target]
                price = float(rows.iloc[0]["Open"])

            if np.isnan(price) or price <= 0:
                continue
            if not fx_series_ready_for_ticker(
                order.ticker, self._fx_usdkrw, self._fx_jpykrw, self._fx_hkdkrw
            ):
                continue
            if np.isnan(fx) or fx <= 0:
                continue

            price_krw = price * fx

            if order.target_value is not None:
                if order.signal_type == SignalType.BUY and order.target_value <= 0:
                    continue
                qty = int(order.target_value / price_krw) if price_krw > 0 else 0
                if qty == 0 and order.signal_type == SignalType.BUY:
                    max_buy_price_krw = order.target_value + 90_000.0
                    qty = 1 if price_krw <= max_buy_price_krw else 0
                elif qty == 0 and order.signal_type == SignalType.SELL:
                    if order.ticker in self.positions and self.positions[order.ticker].shares > 0:
                        qty = 1
                    else:
                        continue
                order.quantity = qty

            if order.quantity == 0:
                continue

            cost_krw = order.quantity * price_krw

            if order.signal_type == SignalType.BUY:
                if self.cash >= cost_krw:
                    self.cash -= cost_krw
                    if order.ticker not in self.positions:
                        self.positions[order.ticker] = Position(
                            order.ticker, in_action=ActionStatus.BUY
                        )
                    p = self.positions[order.ticker]
                    p.lots.append(BuyLot(execute_date, price, order.quantity))
                    p.shares += order.quantity
                    p.total_invested += order.quantity * price
                    if p.shares > 0:
                        p.avg_price = p.total_invested / p.shares
                    self.daily_events["new_buys"].append(
                        {"ticker": order.ticker, "amount": cost_krw}
                    )
                    self.fills.append(
                        {
                            "date": execute_date,
                            "ticker": order.ticker,
                            "side": "BUY",
                            "quantity": int(order.quantity),
                            "price": float(price),
                            "fx": float(fx),
                            "amount_krw": float(cost_krw),
                            "reason": order.reason or "ACCUM",
                            "liquidation_reason": None,
                            "position_closed": False,
                        }
                    )
            elif order.signal_type == SignalType.SELL:
                if order.ticker not in self.positions:
                    continue
                p = self.positions[order.ticker]
                qty = min(order.quantity, p.shares)
                proceeds_krw = qty * price_krw
                first_entry = None
                if p.lots:
                    first_entry = min(pd.Timestamp(lot.date) for lot in p.lots)
                kept_avg = float(p.avg_price)
                self.fills.append(
                    {
                        "date": execute_date,
                        "ticker": order.ticker,
                        "side": "SELL",
                        "quantity": int(qty),
                        "price": float(price),
                        "fx": float(fx),
                        "amount_krw": float(proceeds_krw),
                        "reason": order.reason or "",
                        "liquidation_reason": p.liquidation_reason or None,
                        "position_closed": bool(qty >= p.shares),
                    }
                )
                self.cash += proceeds_krw
                p.shares -= qty

                if p.shares > 0:
                    p.avg_price = kept_avg
                    p.total_invested = kept_avg * p.shares
                    lot_date = first_entry if first_entry is not None else pd.Timestamp(execute_date)
                    p.lots = [BuyLot(lot_date, kept_avg, int(p.shares))]
                else:
                    p.total_invested = 0.0
                    p.avg_price = 0.0
                    p.lots = []

                if "HARD_STOP" in (order.reason or ""):
                    self.daily_events["hard_stops"].append(order.ticker)
                if "TRAILING_STOP" in (order.reason or ""):
                    self.daily_events["trailing_stops"].append(
                        {"ticker": order.ticker, "price": price}
                    )

                if p.shares == 0:
                    del self.positions[order.ticker]
                else:
                    if "TRAILING_STOP_HALF" in (order.reason or ""):
                        new_watermark = getattr(order, "reference_3d_median", price)
                        if new_watermark is None:
                            new_watermark = price
                        p.highest_3d_median = new_watermark

        _notify_trailing_fills(self, n0, pending)
