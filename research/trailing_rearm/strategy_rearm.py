"""Champion wrapper with Stage-1 trailing rearm policies.

``B0`` delegates order generation to ``ChampionStrategyEngine`` unchanged.
Other policies copy the champion daily pipeline and replace only the
trailing-stop block. Daily order stays: prior fills, get_orders trail
decision, immediate fill, HWM reset after the decision.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from research.trailing_rearm.policies import PolicySpec, resolve_policy
from src.logic.champion_engine import (
    ChampionStrategyEngine,
    _MAX_FORCE_LIQ_PER_DAY,
    _SMALL_LOT_START_KRW,
)
from src.logic.champion_rules import ChampionRules
from src.logic.currency import has_bar_on
from src.logic.strategy import (
    ActionStatus,
    LIQ_REASON_FORCE_LIQUIDITY,
    LIQ_REASON_TREND_EXIT,
    Order,
    Position,
    SignalType,
)
from src.logic.tradeable import is_tradeable_in_frame


@dataclass
class TrailLife:
    """Per open-position trailing lifecycle. Cleared on full exit."""

    fills: int = 0
    locked: bool = False
    disarmed: bool = False
    prev_hwm: Optional[float] = None
    last_trail_price: Optional[float] = None
    last_trail_date: Optional[pd.Timestamp] = None
    cooldown_left: int = 0
    pending_prev_hwm: Optional[float] = None
    entry_key: Optional[pd.Timestamp] = None
    fire_dates: List[pd.Timestamp] = field(default_factory=list)


class RearmStrategyEngine(ChampionStrategyEngine):
    """Frozen v2.0.0 B0 champion plus a research rearm policy.

    ``B0`` delegates to ``ChampionStrategyEngine``, which stays the frozen B0
    multi-fire engine after the production default moved to v2.1.0 T2.
    """

    def __init__(
        self,
        policy_id: str = "B0",
        rules: Optional[ChampionRules] = None,
        **kwargs,
    ) -> None:
        super().__init__(rules if rules is not None else ChampionRules(), **kwargs)
        self.policy: PolicySpec = resolve_policy(policy_id)
        self._trail_life: Dict[str, TrailLife] = {}
        self.trail_fill_log: List[Dict] = []

    def _life(self, ticker: str) -> TrailLife:
        st = self._trail_life.get(ticker)
        if st is None:
            st = TrailLife()
            self._trail_life[ticker] = st
        return st

    def _sync_life(self, positions: Dict[str, Position]) -> None:
        live = {t for t, p in positions.items() if p.shares > 0}
        for stale in list(self._trail_life):
            if stale not in live:
                self._trail_life.pop(stale, None)

    def on_trailing_fill(
        self,
        ticker: str,
        fill_date: pd.Timestamp,
        fill_price: Optional[float],
        shares_left: int,
        trigger_hwm: Optional[float] = None,
    ) -> None:
        """Apply post-fill policy state. Called after the fill, never during get_orders."""
        dt = pd.Timestamp(fill_date).normalize()
        st = self._life(ticker)
        st.fills += 1
        st.fire_dates.append(dt)
        self.trail_fill_log.append(
            {
                "date": dt,
                "ticker": ticker,
                "price": None if fill_price is None else float(fill_price),
                "shares_left": int(shares_left),
                "fill_index": int(st.fills),
            }
        )
        if shares_left <= 0:
            self._trail_life.pop(ticker, None)
            return

        if self.policy.lock_after_first_partial:
            st.locked = True
            st.disarmed = True
            return

        if self.policy.max_trail_fills and st.fills >= int(self.policy.max_trail_fills):
            st.locked = True
            st.disarmed = True
            return

        st.disarmed = True
        if self.policy.breakout_prev_hwm:
            hwm = trigger_hwm if trigger_hwm is not None else st.pending_prev_hwm
            st.prev_hwm = None if hwm is None else float(hwm)
            st.pending_prev_hwm = None
        if self.policy.trail_price_anchor:
            if fill_price is None or not np.isfinite(float(fill_price)) or float(fill_price) <= 0:
                st.last_trail_price = None
                st.last_trail_date = dt
            else:
                st.last_trail_price = float(fill_price)
                st.last_trail_date = dt
        if self.policy.cooldown_days:
            st.cooldown_left = int(self.policy.cooldown_days)

    def _window_start(self, p: Position, st: TrailLife) -> Optional[pd.Timestamp]:
        entry = self._first_entry_date(p)
        if self.policy.trail_price_anchor and st.last_trail_date is not None:
            trail_dt = pd.Timestamp(st.last_trail_date).normalize()
            if entry is None:
                return trail_dt
            return max(pd.Timestamp(entry).normalize(), trail_dt)
        return entry

    def _is_armed(
        self,
        st: TrailLife,
        prior_3d_median: float,
        avg_price: float,
    ) -> bool:
        if st.locked:
            return False
        if self.policy.cooldown_days and st.cooldown_left > 0:
            return False
        if self.policy.trail_price_anchor and st.last_trail_date is not None:
            if st.last_trail_price is None:
                return False
            return prior_3d_median >= float(st.last_trail_price) * self.TRAIL_ACTIVATION_MULT
        if self.policy.breakout_prev_hwm and st.disarmed:
            if st.prev_hwm is None:
                return False
            breakout = prior_3d_median > float(st.prev_hwm)
            plus10 = prior_3d_median >= float(avg_price) * self.TRAIL_ACTIVATION_MULT
            return bool(breakout and plus10)
        return prior_3d_median >= float(avg_price) * self.TRAIL_ACTIVATION_MULT

    def _get_orders_champion(
        self,
        date: pd.Timestamp,
        positions: Dict[str, Position],
        universe_fms: pd.DataFrame,
        data_map: Dict[str, pd.DataFrame],
        cash_balance: float,
        fx_usdkrw: Optional[pd.Series],
        fx_jpykrw: Optional[pd.Series],
        fx_hkdkrw: Optional[pd.Series],
    ) -> List[Order]:
        if self.policy.policy_id == "B0":
            return super()._get_orders_champion(
                date=date,
                positions=positions,
                universe_fms=universe_fms,
                data_map=data_map,
                cash_balance=cash_balance,
                fx_usdkrw=fx_usdkrw,
                fx_jpykrw=fx_jpykrw,
                fx_hkdkrw=fx_hkdkrw,
            )
        return self._get_orders_rearm(
            date=date,
            positions=positions,
            universe_fms=universe_fms,
            data_map=data_map,
            cash_balance=cash_balance,
            fx_usdkrw=fx_usdkrw,
            fx_jpykrw=fx_jpykrw,
            fx_hkdkrw=fx_hkdkrw,
        )

    def get_orders(
        self,
        date: pd.Timestamp,
        positions: Dict[str, Position],
        universe_fms: pd.DataFrame,
        data_map: Dict[str, pd.DataFrame],
        cash_balance: float,
        fx_usdkrw: Optional[pd.Series] = None,
        fx_jpykrw: Optional[pd.Series] = None,
        fx_hkdkrw: Optional[pd.Series] = None,
    ) -> List[Order]:
        self._sync_life(positions)
        return super().get_orders(
            date,
            positions,
            universe_fms,
            data_map,
            cash_balance,
            fx_usdkrw=fx_usdkrw,
            fx_jpykrw=fx_jpykrw,
            fx_hkdkrw=fx_hkdkrw,
        )

    def _get_orders_rearm(
        self,
        date: pd.Timestamp,
        positions: Dict[str, Position],
        universe_fms: pd.DataFrame,
        data_map: Dict[str, pd.DataFrame],
        cash_balance: float,
        fx_usdkrw: Optional[pd.Series],
        fx_jpykrw: Optional[pd.Series],
        fx_hkdkrw: Optional[pd.Series],
    ) -> List[Order]:
        """Champion pipeline with a policy-aware trailing block."""
        orders: List[Order] = []
        positions_to_close_intraday: List[str] = []
        blocked_from_buy: set = set()
        displaced_today: set = set()
        intraday_proceeds_krw = 0.0

        for p in list(positions.values()):
            p.transition_tag = ""
            if p.is_in:
                p.set_in_action(ActionStatus.HOLD)

        dt_norm = pd.Timestamp(date).normalize()
        for p in list(positions.values()):
            df = data_map.get(p.ticker)
            if df is None or df.empty or not has_bar_on(df, date):
                continue

            day_open = float(df["Open"].iloc[-1])
            day_low = float(df["Low"].iloc[-1])
            day_close = float(df["Close"].iloc[-1])

            hard_stop_price = p.avg_price * self.HARD_STOP_MULT
            triggered = False
            exec_price = None
            hs_reason = "HARD_STOP_m"
            if self.hard_stop_mode in (
                self.HARD_STOP_DAILY_CLOSE,
                self.HARD_STOP_DAILY_CLOSE_NEXT_OPEN,
            ):
                triggered = day_close <= hard_stop_price
                if triggered:
                    exec_price = (
                        None
                        if self.hard_stop_mode == self.HARD_STOP_DAILY_CLOSE_NEXT_OPEN
                        else day_close
                    )
            else:
                triggered = day_low <= hard_stop_price
                if triggered:
                    exec_price = day_open if day_open < hard_stop_price else hard_stop_price

            if triggered:
                orders.append(
                    Order(
                        p.ticker,
                        SignalType.SELL,
                        p.shares,
                        reason=hs_reason,
                        execution_price=exec_price,
                    )
                )
                positions_to_close_intraday.append(p.ticker)
                blocked_from_buy.add(p.ticker)
                if exec_price is not None:
                    intraday_proceeds_krw += self._krw_value(
                        p.ticker, p.shares, exec_price, date, fx_usdkrw, fx_jpykrw, fx_hkdkrw
                    )
                continue

            st = self._life(p.ticker)
            if st.entry_key is None:
                st.entry_key = self._first_entry_date(p)

            window_start = self._window_start(p, st)
            prior_3d_median = self.prior_day_3d_median(df, on_or_after=window_start)
            if not np.isnan(prior_3d_median):
                if st.disarmed and not st.locked:
                    if self._is_armed(st, prior_3d_median, p.avg_price):
                        st.disarmed = False
                is_active = (not st.locked) and (not st.disarmed) and self._is_armed(
                    st, prior_3d_median, p.avg_price
                )
                # T4: a blocked day is never active even if +10% holds.
                if self.policy.cooldown_days and st.cooldown_left > 0:
                    is_active = False

                trigger_hwm = float(p.highest_3d_median)
                if is_active and p.highest_3d_median > 0:
                    trail_stop_price = p.highest_3d_median * self.TRAIL_TRIGGER_MULT
                    if day_low <= trail_stop_price:
                        exec_price = (
                            day_open if day_open < trail_stop_price else trail_stop_price
                        )
                        qty_to_sell = self._trailing_sell_qty(p.shares)
                        if qty_to_sell > 0:
                            st.pending_prev_hwm = trigger_hwm
                            orders.append(
                                Order(
                                    p.ticker,
                                    SignalType.SELL,
                                    qty_to_sell,
                                    reason="TRAILING_STOP_HALF_m",
                                    execution_price=exec_price,
                                    reference_3d_median=prior_3d_median,
                                )
                            )
                            blocked_from_buy.add(p.ticker)
                            if qty_to_sell >= p.shares:
                                positions_to_close_intraday.append(p.ticker)
                            intraday_proceeds_krw += self._krw_value(
                                p.ticker,
                                qty_to_sell,
                                exec_price,
                                date,
                                fx_usdkrw,
                                fx_jpykrw,
                                fx_hkdkrw,
                            )
                if p.ticker not in positions_to_close_intraday:
                    if st.locked:
                        pass  # T1 / T5 lock: HWM frozen
                    elif prior_3d_median > p.highest_3d_median:
                        p.highest_3d_median = prior_3d_median

            if self.policy.cooldown_days and st.cooldown_left > 0:
                st.cooldown_left -= 1

        buy_capital_needed = 0.0
        potential_buys: List[str] = []
        for ticker, p in positions.items():
            if ticker in positions_to_close_intraday or ticker in blocked_from_buy:
                continue
            if p.is_in:
                df = data_map.get(ticker)
                if self.meets_trend_exit_gate(ticker, universe_fms):
                    current_close = (
                        float(df["Close"].iloc[-1])
                        if df is not None and not df.empty
                        else 0.0
                    )
                    p.enter_out(
                        reason=LIQ_REASON_TREND_EXIT,
                        start_total_val=self._krw_value(
                            ticker, p.shares, current_close, date, fx_usdkrw, fx_jpykrw, fx_hkdkrw
                        ),
                        start_shares=p.shares,
                    )

                if p.is_in:
                    accum_now = {t for t, pos in positions.items() if pos.is_in}
                    tv = self._get_target_value(ticker, universe_fms, accum_now)
                    if tv <= 0:
                        p.set_in_action(ActionStatus.HOLD)
                        continue
                    df_acc = data_map.get(ticker)
                    if df_acc is not None and self._within_buy_price_cap(
                        ticker, df_acc, tv, date, fx_usdkrw, fx_jpykrw, fx_hkdkrw
                    ):
                        p.set_in_action(ActionStatus.BUY)
                        buy_capital_needed += tv
                        potential_buys.append(ticker)
                    else:
                        p.set_in_action(ActionStatus.HOLD)

        new_buys: List[str] = []
        accumulating_count = self._accumulating_slot_count(
            positions, new_buys, positions_to_close_intraday
        )
        remaining_spots = self.max_positions - accumulating_count
        buy_capital_needed = self._append_new_entries(
            universe_fms,
            positions,
            new_buys,
            buy_capital_needed,
            remaining_spots,
            blocked_from_buy,
            positions_to_close_intraday,
            data_map,
            date,
            fx_usdkrw,
            fx_jpykrw,
            fx_hkdkrw,
            potential_buys=potential_buys,
            displaced_today=displaced_today,
        )
        accumulating_count = self._accumulating_slot_count(
            positions, new_buys, positions_to_close_intraday
        )

        current_projected_cash = cash_balance + intraday_proceeds_krw
        for ticker, p in positions.items():
            if ticker in positions_to_close_intraday:
                continue
            if p.is_selling:
                df = data_map.get(ticker)
                curr_price = float(df["Close"].iloc[-1]) if df is not None else 0.0
                curr_val = self._krw_value(
                    ticker, p.shares, curr_price, date, fx_usdkrw, fx_jpykrw, fx_hkdkrw
                )
                start_val = p.liquidation_start_total_val or curr_val
                start_shares = p.liquidation_start_shares or p.shares
                if start_val <= _SMALL_LOT_START_KRW:
                    small = self.LIQ_SMALL_DAILY_KRW
                    proceeds = curr_val if curr_val < small else small
                else:
                    daily_qty = max(
                        1, int(np.ceil(start_shares / float(self.LIQ_LARGE_SLICE_DAYS)))
                    )
                    proceeds = self._krw_value(
                        ticker, daily_qty, curr_price, date, fx_usdkrw, fx_jpykrw, fx_hkdkrw
                    )
                current_projected_cash += proceeds

        is_short_cash = current_projected_cash < buy_capital_needed
        is_full = accumulating_count >= self.max_positions
        need_cash_liq = is_short_cash
        need_cap_liq = is_full and self.force_liq_on_cap

        if need_cash_liq or need_cap_liq:
            cand_info = []
            for ticker, p in positions.items():
                if not p.is_in:
                    continue
                if ticker in positions_to_close_intraday or ticker in blocked_from_buy:
                    continue
                df = data_map.get(ticker)
                if df is None or len(df) == 0:
                    continue
                close = float(df["Close"].iloc[-1])
                ema50 = self.calculate_ema(df["Close"], 50)
                ema20 = self.calculate_ema(df["Close"], 20)
                r1m = (
                    (close / float(df["Close"].iloc[-21])) - 1.0
                    if len(df) >= 21
                    else (close / float(df["Close"].iloc[0])) - 1.0
                )
                got = self._finite_fms(ticker, universe_fms)
                fms_val = float("nan") if got is None else float(got)
                tradeable = is_tradeable_in_frame(universe_fms, ticker)
                cand_info.append(
                    {
                        "ticker": ticker,
                        "price": close,
                        "ema50": ema50,
                        "ema20": ema20,
                        "r1m": r1m,
                        "fms": fms_val,
                        "tradeable": tradeable,
                    }
                )

            liquidated_count = 0

            def _force_liquidate(c: dict) -> None:
                nonlocal liquidated_count, accumulating_count, buy_capital_needed, current_projected_cash
                tick = c["ticker"]
                p = positions[tick]
                if not p.is_in:
                    return
                p.enter_out(
                    reason=LIQ_REASON_FORCE_LIQUIDITY,
                    start_total_val=self._krw_value(
                        tick, p.shares, c["price"], date, fx_usdkrw, fx_jpykrw, fx_hkdkrw
                    ),
                    start_shares=p.shares,
                )
                displaced_today.add(tick)
                if tick in potential_buys:
                    potential_buys.remove(tick)
                    accum_now = {
                        t
                        for t, pos in positions.items()
                        if pos.is_in and t not in positions_to_close_intraday
                    } | set(new_buys)
                    buy_capital_needed -= self._get_target_value(
                        tick, universe_fms, accum_now | {tick}
                    )
                curr_val = self._krw_value(
                    tick, p.shares, c["price"], date, fx_usdkrw, fx_jpykrw, fx_hkdkrw
                )
                start_val = p.liquidation_start_total_val or curr_val
                start_shares = p.liquidation_start_shares or p.shares
                if start_val <= _SMALL_LOT_START_KRW:
                    small = self.LIQ_SMALL_DAILY_KRW
                    proceeds = curr_val if curr_val < small else small
                else:
                    daily_qty = max(
                        1, int(np.ceil(start_shares / float(self.LIQ_LARGE_SLICE_DAYS)))
                    )
                    proceeds = self._krw_value(
                        tick, daily_qty, c["price"], date, fx_usdkrw, fx_jpykrw, fx_hkdkrw
                    )
                current_projected_cash += proceeds
                liquidated_count += 1
                accumulating_count = self._accumulating_slot_count(
                    positions, new_buys, positions_to_close_intraday
                )

            group1_cands = []
            for c in cand_info:
                if np.isnan(c["ema50"]) or np.isnan(c["ema20"]):
                    continue
                midpoint = (c["ema50"] + c["ema20"]) / 2.0
                if (not c.get("tradeable", True)) and c["price"] > midpoint:
                    continue
                if c["price"] < midpoint:
                    group1_cands.append(c)
            group1_cands.sort(key=lambda x: x["r1m"])
            for c in group1_cands:
                is_short_cash = current_projected_cash < buy_capital_needed
                is_full = accumulating_count >= self.max_positions
                need_cash_now = is_short_cash
                need_cap_now = is_full and self.force_liq_on_cap
                if not need_cash_now and not need_cap_now:
                    break
                if liquidated_count >= _MAX_FORCE_LIQ_PER_DAY:
                    break
                _force_liquidate(c)

            is_short_cash = current_projected_cash < buy_capital_needed
            is_full = accumulating_count >= self.max_positions
            need_cash_now = is_short_cash
            need_cap_now = is_full and self.force_liq_on_cap
            if (need_cash_now or need_cap_now) and liquidated_count < _MAX_FORCE_LIQ_PER_DAY:
                accum_g2 = {
                    t
                    for t, pos in positions.items()
                    if pos.is_in and t not in positions_to_close_intraday
                }
                cohort_vals = [
                    float(v)
                    for t in accum_g2
                    if (v := self._finite_fms(t, universe_fms)) is not None
                ]
                cohort_median = (
                    float(np.median(cohort_vals)) if cohort_vals else float("-inf")
                )
                group2_cands = []
                for t in sorted(accum_g2):
                    if t in blocked_from_buy:
                        continue
                    df = data_map.get(t)
                    if df is None or len(df) == 0:
                        continue
                    got = self._finite_fms(t, universe_fms)
                    fms_val = float("nan") if got is None else float(got)
                    rank_val = fms_val if np.isfinite(fms_val) else float("nan")
                    if rank_val != rank_val or rank_val >= cohort_median:
                        continue
                    close = float(df["Close"].iloc[-1])
                    mark_krw = self._krw_value(
                        t, positions[t].shares, close, date, fx_usdkrw, fx_jpykrw, fx_hkdkrw
                    )
                    group2_cands.append(
                        {"ticker": t, "price": close, "mark_krw": mark_krw, "fms": fms_val}
                    )
                group2_cands.sort(key=lambda x: (x["mark_krw"], x["ticker"]))
                for c in group2_cands:
                    is_short_cash = current_projected_cash < buy_capital_needed
                    is_full = accumulating_count >= self.max_positions
                    need_cash_now = is_short_cash
                    need_cap_now = is_full and self.force_liq_on_cap
                    if not need_cash_now and not need_cap_now:
                        break
                    if liquidated_count >= _MAX_FORCE_LIQ_PER_DAY:
                        break
                    _force_liquidate(c)

            accumulating_count = self._accumulating_slot_count(
                positions, new_buys, positions_to_close_intraday
            )
            remaining_spots = self.max_positions - accumulating_count
            buy_capital_needed = self._append_new_entries(
                universe_fms,
                positions,
                new_buys,
                buy_capital_needed,
                remaining_spots,
                blocked_from_buy,
                positions_to_close_intraday,
                data_map,
                date,
                fx_usdkrw,
                fx_jpykrw,
                fx_hkdkrw,
                potential_buys=potential_buys,
                displaced_today=displaced_today,
            )

        for ticker, p in positions.items():
            if ticker in positions_to_close_intraday:
                continue
            if p.is_selling:
                df = data_map.get(ticker)
                if df is None or not has_bar_on(df, date):
                    continue
                curr_price = float(df["Close"].iloc[-1])
                curr_val = self._krw_value(
                    ticker, p.shares, curr_price, date, fx_usdkrw, fx_jpykrw, fx_hkdkrw
                )
                start_val = p.liquidation_start_total_val or curr_val
                qty_to_sell = 0
                scheduled = False
                if start_val <= _SMALL_LOT_START_KRW:
                    small = self.LIQ_SMALL_DAILY_KRW
                    if curr_val < small:
                        qty_to_sell = p.shares
                    else:
                        orders.append(Order(ticker, SignalType.SELL, 0, target_value=small))
                        scheduled = True
                else:
                    start_shares = p.liquidation_start_shares or p.shares
                    days = self.LIQ_LARGE_SLICE_DAYS
                    daily_qty = max(1, int(np.ceil(start_shares / float(days))))
                    qty_to_sell = min(daily_qty, p.shares)
                    if p.liquidation_days_passed + 1 >= days:
                        qty_to_sell = p.shares
                if qty_to_sell > 0:
                    orders.append(Order(ticker, SignalType.SELL, qty_to_sell))
                    scheduled = True
                if scheduled:
                    p.liquidation_days_passed += 1

        buy_orders_temp = []
        accum_for_budget = {
            t
            for t, pos in positions.items()
            if pos.is_in and t not in positions_to_close_intraday
        } | set(new_buys)
        seen_buy: set = set()
        for ticker in potential_buys + new_buys:
            if ticker in seen_buy:
                continue
            seen_buy.add(ticker)
            if ticker in blocked_from_buy or ticker in positions_to_close_intraday:
                continue
            if ticker in positions and positions[ticker].is_selling:
                continue
            tv = self._get_target_value(ticker, universe_fms, accum_for_budget)
            if tv <= 0:
                continue
            got = self._finite_fms(ticker, universe_fms)
            fms_val = float("-inf") if got is None else float(got)
            prio_val = fms_val if np.isfinite(fms_val) else float("-inf")
            buy_orders_temp.append(
                (
                    prio_val,
                    Order(ticker, SignalType.BUY, 0, target_value=tv, priority=float(prio_val)),
                )
            )
        buy_orders_temp.sort(key=lambda x: x[0], reverse=True)
        for _, order in buy_orders_temp:
            orders.append(order)
        return orders
