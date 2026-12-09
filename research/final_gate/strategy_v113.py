"""Isolated forward-patched v1.13.16 strategy and -999 FMS adapter for Final Gate.

Preserves verbatim ``5300870`` (v1.13.16) strategy rules (#11-#21):
  - #11: ``V113Minus999FmsProvider`` overwrites ``~Tradeable`` rows with ``FMS = -999.0``
    and re-sorts descending by ``FMS``.
  - #12: ``EntryGateConfig(GATE_VOL_CAP, {"max_vol20": 0.45})`` on new entries.
  - #13: Cohort Top-10 (300k) / >= cohort median (200k) / else 0 ACCUM budgets.
  - #14: Priority-2 trend exit ``Close < EMA20`` AND last 5 closes each ``< SMA20``.
  - #15: ``max_positions = 100`` (force-liq when cash-short or >= 100).
  - #16: Intraday-low ``-12%`` hard stop (``Low <= avg * 0.88`` immediate fill).
  - #17-#19: Top-50 ``Close >= EMA50`` rescue + Top-20 LIQ restart (incl. ``tv == 0``).

Forward-ported defect/infra fixes (#1-#10):
  - #2: Trailing-stop full exit (``qty_to_sell >= p.shares``) appends ticker to
    ``positions_to_close_intraday`` so the ACCUM slot frees on the same day.
  - #4: Duplicate-index safe ``_finite_fms`` scalar lookup.
  - #3, #6, #7: Inherited cleanly by running inside the unmodified v1.25.0
    ``Backtester`` while stamping ``p.liquidation_reason`` on Priority-2/3 transitions.
"""

from __future__ import annotations

from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from src.logic.currency import fx_rate_to_krw, has_bar_on, local_to_krw
from src.logic.entry_gate import (
    EntryGateConfig,
    GATE_NONE,
    GATE_VOL_CAP,
    passes_entry_gate,
)
from src.logic.strategy import (
    ActionStatus,
    LIQ_REASON_FORCE_LIQUIDITY,
    LIQ_REASON_TREND_EXIT,
    Order,
    Position,
    PositionStatus,
    SignalType,
)
from src.logic.tradeable import coerce_tradeable

V113_ENTRY_GATE = EntryGateConfig(
    gate_id=GATE_VOL_CAP,
    params={"max_vol20": 0.45},
)


def _finite_fms(universe_fms: pd.DataFrame, ticker: str) -> Optional[float]:
    """Return finite float FMS for ``ticker`` or None; safe on duplicate indices (#4)."""
    if (
        universe_fms is None
        or len(universe_fms) == 0
        or "FMS" not in universe_fms.columns
        or ticker not in universe_fms.index
    ):
        return None
    raw = universe_fms.loc[ticker, "FMS"]
    if isinstance(raw, pd.Series):
        raw = raw.iloc[-1]
    try:
        val = float(raw)
    except (TypeError, ValueError):
        return None
    if val != val or not np.isfinite(val):
        return None
    return val


def _row_dict(universe_fms: pd.DataFrame, ticker: str) -> dict:
    """Return single-row dict for ``ticker``; safe on duplicate indices (#4)."""
    if universe_fms is None or len(universe_fms) == 0 or ticker not in universe_fms.index:
        return {}
    raw = universe_fms.loc[ticker]
    if isinstance(raw, pd.DataFrame):
        raw = raw.iloc[-1]
    return raw.to_dict()


class V113Minus999FmsProvider:
    """FMS provider wrapper restoring v1.13.16 ``FMS = -999.0`` overwrite (#11).

    Delegates universe/cache lookup to ``base_provider`` (e.g. ``CachedFmsProvider``
    on ``cache_pure/universe_prod``) so #1, #5, #8, #9, #10 are shared cleanly with
    v1.25.0 while #11 restores v1.13.16 ranking & cohort-median behavior.
    """

    def __init__(self, base_provider) -> None:
        self._base = base_provider
        self.formula_id = getattr(base_provider, "formula_id", "alive_pullback_v5")

    @property
    def fallback_calls(self) -> int:
        return int(getattr(self._base, "fallback_calls", 0))

    def supports_entry_gate(self, gate_id: str) -> bool:
        checker = getattr(self._base, "supports_entry_gate", None)
        return bool(callable(checker) and checker(gate_id))

    def universe(self, date: pd.Timestamp) -> List[str]:
        return list(self._base.universe(date))

    def fms_frame(
        self,
        date: pd.Timestamp,
        data_map: Dict[str, pd.DataFrame],
        *,
        fx_usdkrw: Optional[pd.Series] = None,
        fx_jpykrw: Optional[pd.Series] = None,
        fx_hkdkrw: Optional[pd.Series] = None,
    ) -> pd.DataFrame:
        frame = self._base.fms_frame(
            date,
            data_map,
            fx_usdkrw=fx_usdkrw,
            fx_jpykrw=fx_jpykrw,
            fx_hkdkrw=fx_hkdkrw,
        )
        if frame is None or frame.empty:
            return frame
        out = frame.copy()
        if "Tradeable" in out.columns:
            tr_ok = out["Tradeable"].map(coerce_tradeable).astype(bool)
            out.loc[~tr_ok, "FMS"] = -999.0
        if "FMS" in out.columns:
            out = out.sort_values("FMS", ascending=False)
        return out


class StrategyEngineV113:
    """Verbatim v1.13.16 (``5300870``) strategy with forward-ported fixes #2 and #4."""

    NEW_ENTRY_RANK_LIMIT = 20
    HARD_STOP_MULT = 0.88  # -12% vs avg (intraday low)
    TRAIL_ACTIVATION_MULT = 1.07  # +7% vs avg
    TRAIL_TRIGGER_MULT = 0.93  # -7% vs trail HWM
    TRAIL_MEDIAN_WINDOW = 3

    def __init__(
        self,
        max_positions: int = 100,
        entry_gate: Optional[EntryGateConfig] = None,
    ) -> None:
        self.max_positions = int(max_positions)
        self.entry_gate = (
            entry_gate
            if entry_gate is not None
            else EntryGateConfig(
                gate_id=V113_ENTRY_GATE.gate_id,
                params=dict(V113_ENTRY_GATE.params),
            )
        )

    def calculate_ema(self, prices: pd.Series, span: int) -> float:
        if len(prices) < span:
            return np.nan
        return float(prices.ewm(span=span, adjust=False).mean().iloc[-1])

    def meets_trend_exit_gate(self, df: pd.DataFrame) -> bool:
        """Priority-2 trend exit (#14 original): Close < EMA20 and last 5 closes < SMA20."""
        if df is None or len(df) < 24:
            return False
        close = df["Close"].astype(float)
        ema20 = self.calculate_ema(close, 20)
        if np.isnan(ema20) or float(close.iloc[-1]) >= float(ema20):
            return False
        sma20 = close.rolling(window=20, min_periods=20).mean()
        tail_close = close.iloc[-5:]
        tail_sma = sma20.iloc[-5:]
        if tail_sma.isna().any():
            return False
        return bool((tail_close < tail_sma).all())

    def prior_day_3d_median(
        self,
        df: pd.DataFrame,
        on_or_after: Optional[pd.Timestamp] = None,
    ) -> float:
        """Prior-session 3-day Close median (excludes Day-T) for trailing HWM."""
        if df is None or len(df) < 2:
            return np.nan
        closes = df["Close"].astype(float)
        prior = closes.iloc[:-1]
        if on_or_after is not None:
            start = pd.Timestamp(on_or_after).normalize()
            idx = pd.DatetimeIndex(prior.index).normalize()
            prior = prior.loc[idx >= start]
        if len(prior) < 1:
            return np.nan
        w = self.TRAIL_MEDIAN_WINDOW
        window = prior.iloc[-w:] if len(prior) >= w else prior
        return float(window.median())

    @staticmethod
    def _first_entry_date(p: Position) -> Optional[pd.Timestamp]:
        if not p.lots:
            return None
        return min(pd.Timestamp(lot.date) for lot in p.lots)

    def _accumulating_slot_count(
        self,
        positions: Dict[str, Position],
        new_buys: Optional[List[str]] = None,
        positions_to_close_intraday: Optional[List[str]] = None,
    ) -> int:
        closed = set(positions_to_close_intraday or [])
        n = sum(
            1
            for t, p in positions.items()
            if p.status == PositionStatus.ACCUMULATING and t not in closed
        )
        for t in new_buys or []:
            if t not in positions:
                n += 1
        return n

    def _share_price_krw(
        self,
        ticker: str,
        local_price: float,
        date: pd.Timestamp,
        fx_usdkrw: Optional[pd.Series],
        fx_jpykrw: Optional[pd.Series],
        fx_hkdkrw: Optional[pd.Series],
    ) -> float:
        return local_to_krw(
            ticker, local_price, date, fx_usdkrw, fx_jpykrw, fx_hkdkrw
        )

    def _within_buy_price_cap(
        self,
        ticker: str,
        df: pd.DataFrame,
        target_value: float,
        date: pd.Timestamp,
        fx_usdkrw: Optional[pd.Series],
        fx_jpykrw: Optional[pd.Series],
        fx_hkdkrw: Optional[pd.Series],
    ) -> bool:
        """True if one share <= target_value + 90,000 KRW."""
        if df is None or df.empty:
            return False
        px = float(df["Close"].iloc[-1])
        px_krw = self._share_price_krw(
            ticker, px, date, fx_usdkrw, fx_jpykrw, fx_hkdkrw
        )
        return px_krw <= target_value + 90_000.0

    def _get_target_value(
        self,
        ticker: str,
        universe_fms: pd.DataFrame,
        accumulating_tickers: set,
    ) -> float:
        """v1.13.16 cohort-relative daily buy budget (#13 original):
        - Cohort top 10 by FMS (desc; ticker asc tie-break) -> 300,000
        - Else FMS >= cohort median -> 200,000
        - Else -> 0
        - FMS <= -999 / NaN -> 0 always
        """
        fms_opt = _finite_fms(universe_fms, ticker)
        if fms_opt is None or fms_opt <= -999.0:
            return 0.0
        fms_val = fms_opt

        cohort = set(accumulating_tickers) | {ticker}
        scores: Dict[str, float] = {}
        for t in cohort:
            v = _finite_fms(universe_fms, t)
            if v is not None:
                scores[t] = v
            elif t == ticker:
                scores[t] = fms_val
        if ticker not in scores:
            return 0.0

        ordered = sorted(scores.keys(), key=lambda t: (-scores[t], str(t)))
        top10 = set(ordered[:10])
        if ticker in top10:
            return 300_000.0

        median = float(np.median(list(scores.values())))
        if median != median:
            return 0.0
        if fms_val >= median:
            return 200_000.0
        return 0.0

    def _fx(
        self,
        ticker: str,
        date: pd.Timestamp,
        fx_usdkrw: Optional[pd.Series],
        fx_jpykrw: Optional[pd.Series],
        fx_hkdkrw: Optional[pd.Series],
    ) -> float:
        return fx_rate_to_krw(ticker, date, fx_usdkrw, fx_jpykrw, fx_hkdkrw)

    def _krw_value(
        self,
        ticker: str,
        shares: float,
        local_price: float,
        date: pd.Timestamp,
        fx_usdkrw: Optional[pd.Series],
        fx_jpykrw: Optional[pd.Series],
        fx_hkdkrw: Optional[pd.Series],
    ) -> float:
        return local_to_krw(
            ticker, shares * local_price, date, fx_usdkrw, fx_jpykrw, fx_hkdkrw
        )

    def _rescue_liquidating_in_top50(
        self,
        universe_fms: pd.DataFrame,
        positions: Dict[str, Position],
        potential_buys: List[str],
        buy_capital_needed: float,
        blocked_from_buy: set,
        positions_to_close_intraday: List[str],
        data_map: Dict[str, pd.DataFrame],
        date: pd.Timestamp,
        fx_usdkrw: Optional[pd.Series],
        fx_jpykrw: Optional[pd.Series],
        fx_hkdkrw: Optional[pd.Series],
    ) -> float:
        """v1.13.16 Rescue (#17 original): LIQUIDATING ∩ FMS top-50 ∩ close >= EMA50."""
        if universe_fms is None or len(universe_fms) == 0:
            return buy_capital_needed
        top_50 = set(universe_fms.head(50).index.tolist())
        for ticker, p in list(positions.items()):
            if p.status != PositionStatus.LIQUIDATING:
                continue
            if p.newly_liquidating:
                continue
            if ticker in positions_to_close_intraday or ticker in blocked_from_buy:
                continue
            if ticker not in top_50:
                continue
            df = data_map.get(ticker)
            if df is None or df.empty:
                continue
            curr_close = float(df["Close"].iloc[-1])
            ema50 = self.calculate_ema(df["Close"], 50)
            if np.isnan(ema50) or curr_close < float(ema50):
                continue
            p.status = PositionStatus.ACCUMULATING
            p.in_action = ActionStatus.HOLD
            p.liquidation_days_passed = 0
            p.newly_liquidating = False
            p.liquidation_start_shares = 0
            p.liquidation_start_total_val = 0.0
            p.liquidation_reason = ""
            p.transition_tag = ""
            if ticker not in potential_buys:
                accum_now = {
                    t
                    for t, pos in positions.items()
                    if pos.status == PositionStatus.ACCUMULATING
                }
                tv = self._get_target_value(ticker, universe_fms, accum_now)
                if self._within_buy_price_cap(
                    ticker, df, tv, date, fx_usdkrw, fx_jpykrw, fx_hkdkrw
                ):
                    potential_buys.append(ticker)
                    buy_capital_needed += tv
        return buy_capital_needed

    def _append_new_entries(
        self,
        universe_fms: pd.DataFrame,
        positions: Dict[str, Position],
        new_buys: List[str],
        potential_buys: List[str],
        buy_capital_needed: float,
        remaining_spots: int,
        blocked_from_buy: set,
        positions_to_close_intraday: List[str],
        data_map: Dict[str, pd.DataFrame],
        date: pd.Timestamp,
        fx_usdkrw: Optional[pd.Series],
        fx_jpykrw: Optional[pd.Series],
        fx_hkdkrw: Optional[pd.Series],
    ) -> float:
        """v1.13.16 combined-rank Top-20 admission (#12, #17-#19 original)."""
        if remaining_spots <= 0 or universe_fms is None or len(universe_fms) == 0:
            return buy_capital_needed
        if "FMS" not in universe_fms.columns:
            return buy_capital_needed

        closed = set(positions_to_close_intraday)
        accum_set = {
            t
            for t, p in positions.items()
            if p.status == PositionStatus.ACCUMULATING and t not in closed
        } | set(new_buys)

        ordered = universe_fms.sort_values("FMS", ascending=False)
        for cand in ordered.index.tolist():
            if remaining_spots <= 0:
                break
            if cand in blocked_from_buy or cand in positions_to_close_intraday:
                continue
            if cand in accum_set or cand in new_buys:
                continue

            p = positions.get(cand)
            if p is not None and p.status == PositionStatus.LIQUIDATING:
                if p.newly_liquidating:
                    continue
            elif p is not None:
                continue

            cand_fms = _finite_fms(universe_fms, cand)
            if cand_fms is None:
                continue

            combined_scores: List[float] = []
            for t in accum_set:
                v = _finite_fms(universe_fms, t)
                combined_scores.append(v if v is not None else float("-inf"))
            combined_scores.append(cand_fms)
            combined_scores.sort(reverse=True)
            rank = 1
            for s in combined_scores:
                if s > cand_fms:
                    rank += 1
                else:
                    break
            if rank > self.NEW_ENTRY_RANK_LIMIT:
                continue

            # Entry survival gate (#12: GATE_VOL_CAP max_vol20=0.45)
            if self.entry_gate.gate_id != GATE_NONE:
                row = _row_dict(universe_fms, cand)
                if not passes_entry_gate(
                    row, self.entry_gate.gate_id, self.entry_gate.params
                ):
                    continue

            tv = self._get_target_value(cand, universe_fms, accum_set)
            df = data_map.get(cand)
            if df is not None and not self._within_buy_price_cap(
                cand, df, tv, date, fx_usdkrw, fx_jpykrw, fx_hkdkrw
            ):
                continue

            if p is not None and p.status == PositionStatus.LIQUIDATING:
                # #19 original: Restart LIQ to ACCUM even when tv == 0
                p.status = PositionStatus.ACCUMULATING
                p.in_action = ActionStatus.BUY if tv > 0 else ActionStatus.HOLD
                p.liquidation_days_passed = 0
                p.newly_liquidating = False
                p.liquidation_start_shares = 0
                p.liquidation_start_total_val = 0.0
                p.liquidation_reason = ""
                p.transition_tag = ""
                if tv > 0 and cand not in potential_buys:
                    potential_buys.append(cand)
                    buy_capital_needed += tv
                accum_set.add(cand)
                remaining_spots -= 1
            else:
                if tv <= 0:
                    continue
                new_buys.append(cand)
                buy_capital_needed += tv
                accum_set.add(cand)
                remaining_spots -= 1
        return buy_capital_needed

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
        orders: List[Order] = []

        positions_to_close_intraday: List[str] = []
        blocked_from_buy: set = set()
        intraday_proceeds_krw = 0.0

        # Priority 1: Intraday Hard Stop (#16 original) & Trailing Stop (#2 patched)
        for p in list(positions.values()):
            df = data_map.get(p.ticker)
            if df is None or df.empty:
                continue

            session_open = has_bar_on(df, date)
            day_open = float(df["Open"].iloc[-1])
            day_low = float(df["Low"].iloc[-1])

            if session_open:
                hard_stop_price = p.avg_price * self.HARD_STOP_MULT
                if day_low <= hard_stop_price:
                    exec_price = (
                        day_open if day_open < hard_stop_price else hard_stop_price
                    )
                    orders.append(
                        Order(
                            p.ticker,
                            SignalType.SELL,
                            p.shares,
                            reason="HARD_STOP_m",
                            execution_price=exec_price,
                        )
                    )
                    positions_to_close_intraday.append(p.ticker)
                    blocked_from_buy.add(p.ticker)
                    intraday_proceeds_krw += self._krw_value(
                        p.ticker,
                        p.shares,
                        exec_price,
                        date,
                        fx_usdkrw,
                        fx_jpykrw,
                        fx_hkdkrw,
                    )
                    continue

                entry_dt = self._first_entry_date(p)
                prior_3d_median = self.prior_day_3d_median(df, on_or_after=entry_dt)
                if not np.isnan(prior_3d_median):
                    is_active = (
                        prior_3d_median >= p.avg_price * self.TRAIL_ACTIVATION_MULT
                    )

                    if is_active and p.highest_3d_median > 0:
                        trail_stop_price = (
                            p.highest_3d_median * self.TRAIL_TRIGGER_MULT
                        )
                        if day_low <= trail_stop_price:
                            exec_price = (
                                day_open
                                if day_open < trail_stop_price
                                else trail_stop_price
                            )
                            qty_to_sell = max(1, int(p.shares * 0.5))
                            qty_to_sell = min(qty_to_sell, p.shares)
                            if qty_to_sell > 0:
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
                                # Forward-ported #2 (v1.16.0): full trailing exit frees slot same day
                                if (
                                    qty_to_sell >= p.shares
                                    and p.ticker not in positions_to_close_intraday
                                ):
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
                        if prior_3d_median > p.highest_3d_median:
                            p.highest_3d_median = prior_3d_median

        # Priority 2: Trend Exit (#14 original) & existing ACCUM buy planning
        buy_capital_needed = 0.0
        potential_buys: List[str] = []

        for ticker, p in positions.items():
            if ticker in positions_to_close_intraday or ticker in blocked_from_buy:
                continue

            if p.status == PositionStatus.ACCUMULATING:
                df = data_map.get(ticker)
                if df is not None and self.meets_trend_exit_gate(df):
                    current_close = float(df["Close"].iloc[-1])
                    p.status = PositionStatus.LIQUIDATING
                    p.in_action = ActionStatus.HOLD
                    p.liquidation_reason = LIQ_REASON_TREND_EXIT
                    p.liquidation_start_total_val = self._krw_value(
                        ticker,
                        p.shares,
                        current_close,
                        date,
                        fx_usdkrw,
                        fx_jpykrw,
                        fx_hkdkrw,
                    )
                    p.liquidation_start_shares = p.shares
                    p.liquidation_days_passed = 0
                    p.newly_liquidating = True

                if p.status == PositionStatus.ACCUMULATING:
                    accum_now = {
                        t
                        for t, pos in positions.items()
                        if pos.status == PositionStatus.ACCUMULATING
                    }
                    tv = self._get_target_value(ticker, universe_fms, accum_now)
                    if tv <= 0:
                        continue
                    df_acc = data_map.get(ticker)
                    if df_acc is not None and self._within_buy_price_cap(
                        ticker, df_acc, tv, date, fx_usdkrw, fx_jpykrw, fx_hkdkrw
                    ):
                        buy_capital_needed += tv
                        potential_buys.append(ticker)

        # Rescue before new entries (#17 original)
        buy_capital_needed = self._rescue_liquidating_in_top50(
            universe_fms,
            positions,
            potential_buys,
            buy_capital_needed,
            blocked_from_buy,
            positions_to_close_intraday,
            data_map,
            date,
            fx_usdkrw,
            fx_jpykrw,
            fx_hkdkrw,
        )

        # Entry Signals (New Buys under max_positions=100 cap)
        new_buys: List[str] = []
        accumulating_count = self._accumulating_slot_count(
            positions, new_buys, positions_to_close_intraday
        )
        remaining_spots = self.max_positions - accumulating_count

        buy_capital_needed = self._append_new_entries(
            universe_fms,
            positions,
            new_buys,
            potential_buys,
            buy_capital_needed,
            remaining_spots,
            blocked_from_buy,
            positions_to_close_intraday,
            data_map,
            date,
            fx_usdkrw,
            fx_jpykrw,
            fx_hkdkrw,
        )
        accumulating_count = self._accumulating_slot_count(
            positions, new_buys, positions_to_close_intraday
        )

        # Priority 3: Liquidity / cap check (midpoint Group 1, then FMS bottom-half Group 2)
        current_projected_cash = cash_balance + intraday_proceeds_krw

        for ticker, p in positions.items():
            if ticker in positions_to_close_intraday:
                continue
            if p.status == PositionStatus.LIQUIDATING:
                df = data_map.get(ticker)
                curr_price = float(df["Close"].iloc[-1]) if df is not None else 0.0
                curr_val = self._krw_value(
                    ticker, p.shares, curr_price, date, fx_usdkrw, fx_jpykrw, fx_hkdkrw
                )
                start_val = p.liquidation_start_total_val or curr_val
                start_shares = p.liquidation_start_shares or p.shares

                if start_val <= 1_000_000:
                    proceeds = curr_val if curr_val < 200_000 else 200_000.0
                else:
                    daily_qty = max(1, int(np.ceil(start_shares / 20.0)))
                    proceeds = self._krw_value(
                        ticker,
                        daily_qty,
                        curr_price,
                        date,
                        fx_usdkrw,
                        fx_jpykrw,
                        fx_hkdkrw,
                    )
                current_projected_cash += proceeds

        is_short_cash = current_projected_cash < buy_capital_needed
        is_full = accumulating_count >= self.max_positions

        if is_short_cash or is_full:
            cand_info = []
            for ticker, p in positions.items():
                if p.status != PositionStatus.ACCUMULATING:
                    continue
                if ticker in positions_to_close_intraday or ticker in blocked_from_buy:
                    continue
                df = data_map.get(ticker)
                if df is None or len(df) == 0:
                    continue
                close = float(df["Close"].iloc[-1])
                ema50 = self.calculate_ema(df["Close"], 50)
                ema20 = self.calculate_ema(df["Close"], 20)

                if len(df) >= 21:
                    r1m = (close / float(df["Close"].iloc[-21])) - 1.0
                else:
                    r1m = (close / float(df["Close"].iloc[0])) - 1.0

                fms_opt = _finite_fms(universe_fms, ticker)
                fms_val = fms_opt if fms_opt is not None else -999.0

                cand_info.append(
                    {
                        "ticker": ticker,
                        "price": close,
                        "ema50": ema50,
                        "ema20": ema20,
                        "r1m": r1m,
                        "fms": fms_val,
                    }
                )

            liquidated_count = 0

            def _force_liquidate(c: dict) -> None:
                nonlocal liquidated_count, accumulating_count, buy_capital_needed, current_projected_cash
                tick = c["ticker"]
                p = positions[tick]
                if p.status != PositionStatus.ACCUMULATING:
                    return
                p.status = PositionStatus.LIQUIDATING
                p.in_action = ActionStatus.HOLD
                p.liquidation_reason = LIQ_REASON_FORCE_LIQUIDITY
                p.newly_liquidating = True
                p.liquidation_start_total_val = self._krw_value(
                    tick, p.shares, c["price"], date, fx_usdkrw, fx_jpykrw, fx_hkdkrw
                )
                p.liquidation_start_shares = p.shares
                p.liquidation_days_passed = 0

                if tick in potential_buys:
                    potential_buys.remove(tick)
                    accum_now = {
                        t
                        for t, pos in positions.items()
                        if pos.status == PositionStatus.ACCUMULATING
                        and t not in positions_to_close_intraday
                    } | set(new_buys)
                    buy_capital_needed -= self._get_target_value(
                        tick, universe_fms, accum_now | {tick}
                    )

                curr_val = self._krw_value(
                    tick, p.shares, c["price"], date, fx_usdkrw, fx_jpykrw, fx_hkdkrw
                )
                start_val = p.liquidation_start_total_val or curr_val
                start_shares = p.liquidation_start_shares or p.shares
                if start_val <= 1_000_000:
                    proceeds = curr_val if curr_val < 200_000 else 200_000.0
                else:
                    daily_qty = max(1, int(np.ceil(start_shares / 20.0)))
                    proceeds = self._krw_value(
                        tick,
                        daily_qty,
                        c["price"],
                        date,
                        fx_usdkrw,
                        fx_jpykrw,
                        fx_hkdkrw,
                    )
                current_projected_cash += proceeds
                liquidated_count += 1
                accumulating_count = self._accumulating_slot_count(
                    positions, new_buys, positions_to_close_intraday
                )

            # Group 1: Midpoint Breach
            group1_cands = []
            for c in cand_info:
                if np.isnan(c["ema50"]) or np.isnan(c["ema20"]):
                    continue
                midpoint = (c["ema50"] + c["ema20"]) / 2.0
                if c["fms"] <= -999.0 and c["price"] > midpoint:
                    continue
                if c["price"] < midpoint:
                    group1_cands.append(c)

            group1_cands.sort(key=lambda x: x["r1m"])

            for c in group1_cands:
                is_short_cash = current_projected_cash < buy_capital_needed
                is_full = accumulating_count >= self.max_positions
                if not is_short_cash and not is_full:
                    break
                if liquidated_count >= 10:
                    break
                _force_liquidate(c)

            # Group 2: FMS bottom-half ACCUM by Day-T mark KRW ascending
            is_short_cash = current_projected_cash < buy_capital_needed
            is_full = accumulating_count >= self.max_positions
            if (is_short_cash or is_full) and liquidated_count < 10:
                accum_g2 = {
                    t
                    for t, pos in positions.items()
                    if pos.status == PositionStatus.ACCUMULATING
                    and t not in positions_to_close_intraday
                }
                cohort_vals: List[float] = []
                for t in accum_g2:
                    v = _finite_fms(universe_fms, t)
                    if v is not None:
                        cohort_vals.append(v)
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
                    v = _finite_fms(universe_fms, t)
                    fms_val = v if v is not None else -999.0
                    if fms_val >= cohort_median:
                        continue
                    close = float(df["Close"].iloc[-1])
                    mark_krw = self._krw_value(
                        t,
                        positions[t].shares,
                        close,
                        date,
                        fx_usdkrw,
                        fx_jpykrw,
                        fx_hkdkrw,
                    )
                    group2_cands.append(
                        {"ticker": t, "price": close, "mark_krw": mark_krw}
                    )
                group2_cands.sort(key=lambda x: (x["mark_krw"], x["ticker"]))
                for c in group2_cands:
                    is_short_cash = current_projected_cash < buy_capital_needed
                    is_full = accumulating_count >= self.max_positions
                    if not is_short_cash and not is_full:
                        break
                    if liquidated_count >= 10:
                        break
                    _force_liquidate(c)

            # Same-day slot replace
            accumulating_count = self._accumulating_slot_count(
                positions, new_buys, positions_to_close_intraday
            )
            remaining_spots = self.max_positions - accumulating_count
            buy_capital_needed = self._append_new_entries(
                universe_fms,
                positions,
                new_buys,
                potential_buys,
                buy_capital_needed,
                remaining_spots,
                blocked_from_buy,
                positions_to_close_intraday,
                data_map,
                date,
                fx_usdkrw,
                fx_jpykrw,
                fx_hkdkrw,
            )

        # Generate SELL Orders (LIQUIDATING installment schedule)
        for ticker, p in positions.items():
            if ticker in positions_to_close_intraday:
                continue

            if p.status == PositionStatus.LIQUIDATING:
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

                if start_val <= 1_000_000:
                    if curr_val < 200_000:
                        qty_to_sell = p.shares
                    else:
                        orders.append(
                            Order(ticker, SignalType.SELL, 0, target_value=200_000.0)
                        )
                        scheduled = True
                else:
                    start_shares = p.liquidation_start_shares or p.shares
                    daily_qty = max(1, int(np.ceil(start_shares / 20.0)))
                    qty_to_sell = min(daily_qty, p.shares)
                    if p.liquidation_days_passed + 1 >= 20:
                        qty_to_sell = p.shares

                if qty_to_sell > 0:
                    orders.append(Order(ticker, SignalType.SELL, qty_to_sell))
                    scheduled = True

                if scheduled:
                    p.liquidation_days_passed += 1

        # Generate BUY Orders SECOND
        buy_orders_temp = []
        accum_for_budget = {
            t
            for t, pos in positions.items()
            if pos.status == PositionStatus.ACCUMULATING
            and t not in positions_to_close_intraday
        } | set(new_buys)
        seen_buy: set = set()
        for ticker in potential_buys + new_buys:
            if ticker in seen_buy:
                continue
            seen_buy.add(ticker)
            if ticker in blocked_from_buy or ticker in positions_to_close_intraday:
                continue
            if (
                ticker in positions
                and positions[ticker].status == PositionStatus.LIQUIDATING
            ):
                continue

            tv = self._get_target_value(ticker, universe_fms, accum_for_budget)
            if tv <= 0:
                continue
            fms_opt = _finite_fms(universe_fms, ticker)
            fms_val = fms_opt if fms_opt is not None else -999.0

            if ticker in positions:
                positions[ticker].in_action = ActionStatus.BUY

            buy_orders_temp.append(
                (
                    fms_val,
                    Order(
                        ticker,
                        SignalType.BUY,
                        0,
                        target_value=tv,
                        priority=float(fms_val),
                    ),
                )
            )

        # Mark remaining IN positions with no BUY order as HOLD for clean ledger parity
        buy_tickers = {o.ticker for _, o in buy_orders_temp}
        for ticker, p in positions.items():
            if p.status == PositionStatus.ACCUMULATING and ticker not in buy_tickers:
                p.in_action = ActionStatus.HOLD

        buy_orders_temp.sort(key=lambda x: x[0], reverse=True)
        for _, order in buy_orders_temp:
            orders.append(order)

        return orders
