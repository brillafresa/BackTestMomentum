"""Frozen v2.0.0 B0 champion strategy engine (W45D_P4_TrailMid).

``ChampionStrategyEngine`` subclasses the v1.25.0 ``StrategyEngine`` without
modifying it. The base class therefore remains the bit-exact ``legacy_v125``
engine. The seven champion rules are documented in ``champion_rules``.
v2.1.0 T2 rearm lives in ``src.logic.trailing_rearm.TrailingRearmStrategyEngine``.

Port notes (research -> production):

- The research ``TuningStrategyEngine._get_orders_custom`` is reproduced
  line-for-line for the champion configuration. Only branches that the champion
  configuration actually reaches are kept. Branches for knobs that are off in
  W45D_P4_TrailMid (front-load, KRW stops, FX US cap, confirm-days hysteresis,
  replace-FMS buffer, min-hold, ATR stop, FMS vol rank/damp, bi-daily cadence,
  overheat/vol entry guards) are intentionally absent.
- Rules that are off in W45D (front-load, vol rank) must not be reintroduced here.
- Unsupported production contracts (``trailing_stop_mode`` other than intraday,
  ``unify_out_no_rescue=False``, an intraday hard-stop guard) raise on construction
  rather than being silently ignored.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Set, Tuple

import numpy as np
import pandas as pd

from src.logic.champion_rules import ChampionRules, champion_rules_for
from src.logic.currency import fx_rate_to_krw, has_bar_on, local_to_krw, symbol_region
from src.logic.strategy import (
    ActionStatus,
    LIQ_REASON_FORCE_LIQUIDITY,
    LIQ_REASON_TREND_EXIT,
    Order,
    Position,
    SignalType,
    StrategyEngine,
)
from src.logic.tradeable import coerce_tradeable, is_tradeable_in_frame

_GATE_RANK: Dict[str, int] = {"NORMAL": 0, "BRAKE_HALF": 1, "BRAKE_ZERO": 2}
_GATE_NAME: Dict[int, str] = {0: "NORMAL", 1: "BRAKE_HALF", 2: "BRAKE_ZERO"}

# Forced-liquidation cap per day (unchanged from research W45D).
_MAX_FORCE_LIQ_PER_DAY = 10
# Small-lot threshold for liquidation pacing (KRW start value).
_SMALL_LOT_START_KRW = 1_000_000


def build_gate_index_series(
    voo_df: Optional[pd.DataFrame],
    kr_df: Optional[pd.DataFrame],
    fx_usdkrw: Optional[pd.Series],
) -> Tuple[Optional[pd.Series], Optional[pd.Series]]:
    """Build (VOO in KRW, KOSPI proxy 102110.KS) series for the index gate.

    Pure function. Callers pass frames read through the storage layer. Missing
    inputs return ``(None, None)``, which keeps the index gate in NORMAL.
    """
    if voo_df is None or kr_df is None or fx_usdkrw is None:
        return None, None
    voo = voo_df.copy()
    voo.index = pd.to_datetime(voo.index).normalize()
    col_v = "Adj Close" if "Adj Close" in voo.columns else "Close"
    voo_s = voo[col_v].astype(float).sort_index()
    voo_krw = (voo_s * fx_usdkrw.reindex(voo_s.index, method="ffill")).dropna()

    kr = kr_df.copy()
    kr.index = pd.to_datetime(kr.index).normalize()
    col_k = "Adj Close" if "Adj Close" in kr.columns else "Close"
    kr_idx = kr[col_k].astype(float).sort_index().dropna()
    return voo_krw, kr_idx


class ChampionStrategyEngine(StrategyEngine):
    """Frozen v2.0.0 B0 champion engine. Construct via ``build_strategy_engine``."""

    def __init__(
        self,
        rules: ChampionRules,
        *,
        voo_krw: Optional[pd.Series] = None,
        kr_idx: Optional[pd.Series] = None,
        **strategy_kwargs,
    ) -> None:
        if str(strategy_kwargs.get("trailing_stop_mode") or "intraday_low") != "intraday_low":
            raise ValueError("ChampionStrategyEngine requires trailing_stop_mode='intraday_low'")
        if strategy_kwargs.get("intraday_hard_stop_guard_pct") is not None:
            raise ValueError("ChampionStrategyEngine does not support intraday_hard_stop_guard_pct")
        if not bool(strategy_kwargs.get("unify_out_no_rescue", True)):
            raise ValueError("ChampionStrategyEngine requires unify_out_no_rescue=True")
        for key, value in (
            ("trail_activation_pct", rules.trail_activation_pct),
            ("trail_drop_pct", rules.trail_drop_pct),
        ):
            given = strategy_kwargs.get(key)
            if given is not None and abs(float(given) - float(value)) > 1e-12:
                raise ValueError(f"{key}={given} conflicts with champion rules ({value})")
            strategy_kwargs[key] = float(value)
        super().__init__(**strategy_kwargs)

        self.rules: ChampionRules = rules
        self._voo_krw: Optional[pd.Series] = voo_krw
        self._kr_idx: Optional[pd.Series] = kr_idx

        # Lifecycle state
        self._trailing_triggered: Set[str] = set()
        # Causal daily breadth history (one entry per trading day)
        self._breadth_history: List[float] = []
        self._last_breadth_date: Optional[pd.Timestamp] = None

        # Per-day transient context (populated in get_orders)
        self._ctx_date: Optional[pd.Timestamp] = None
        self._ctx_positions: Dict[str, Position] = {}
        self._ctx_data_map: Dict[str, pd.DataFrame] = {}
        self._ctx_fx_usdkrw: Optional[pd.Series] = None
        self._ctx_fx_jpykrw: Optional[pd.Series] = None
        self._ctx_fx_hkdkrw: Optional[pd.Series] = None
        self._ctx_unclamped_tv: Dict[str, float] = {}
        self._ctx_regime_state: str = "NORMAL"
        self._ctx_market_states: Dict[str, str] = {}
        self._ctx_current_equity: float = 0.0
        self._ctx_effective_cap_krw: Optional[float] = None

    def set_gate_index_series(
        self,
        voo_krw: Optional[pd.Series],
        kr_idx: Optional[pd.Series],
    ) -> None:
        """Attach the per-market index series used by the (e) index gate."""
        self._voo_krw = voo_krw
        self._kr_idx = kr_idx

    # ------------------------------------------------------------------
    # (a) HK exclusion, lifecycle sync
    # ------------------------------------------------------------------
    def _is_excluded_market(self, ticker: str) -> bool:
        if not self.rules.exclude_markets:
            return False
        t_upper = str(ticker).upper()
        return any(t_upper.endswith(sfx.upper()) for sfx in self.rules.exclude_markets)

    def _sync_trailing_state(self, positions: Dict[str, Position]) -> None:
        """Forget post-trailing flags for tickers no longer held (no_rebuy scope)."""
        live = {t for t, p in positions.items() if p.shares > 0}
        for stale in list(self._trailing_triggered - live):
            self._trailing_triggered.discard(stale)
        self._sync_rearm_state(positions)

    def _sync_rearm_state(self, positions: Dict[str, Position]) -> None:
        """B0 has no extra rearm lifecycle. v2.1.0 T2 overrides this."""
        return

    def _trailing_is_active(self, p: Position, prior_3d_median: float) -> bool:
        """B0 arm: prior-day 3d median at least +10% vs average cost."""
        return prior_3d_median >= p.avg_price * self.TRAIL_ACTIVATION_MULT

    def _capture_trail_trigger_hwm(self, ticker: str, hwm: float) -> None:
        """B0 does not keep a trigger HWM. T2 stores it until the fill hook."""
        return

    def pending_trail_hwm(self, ticker: str) -> Optional[float]:
        """HWM captured when a trailing order was emitted. B0 returns None."""
        return None

    def on_trailing_fill(
        self,
        ticker: str,
        fill_date: pd.Timestamp,
        fill_price: Optional[float],
        shares_left: int,
        trigger_hwm: Optional[float] = None,
    ) -> None:
        """Post-fill hook. B0 is a no-op so calling it cannot change W45D fills."""
        return

    # ------------------------------------------------------------------
    # (d) breadth_trend brake
    # ------------------------------------------------------------------
    def _compute_regime_state(self, date: pd.Timestamp, universe_fms: pd.DataFrame) -> str:
        if self.rules.regime_brake_mode != "breadth_trend":
            return "NORMAL"
        if universe_fms is None or universe_fms.empty or "FMS" not in universe_fms.columns:
            return "BRAKE_ZERO"

        eligible_count = 0
        breadth_count = 0
        has_tr = "Tradeable" in universe_fms.columns
        for ticker, row in universe_fms.iterrows():
            if self._is_excluded_market(str(ticker)):
                continue
            try:
                fms_val = float(row["FMS"])
            except (TypeError, ValueError):
                continue
            if not np.isfinite(fms_val):
                continue
            eligible_count += 1
            tr = coerce_tradeable(row["Tradeable"]) if has_tr else True
            if fms_val >= self.FMS_CUT_ACCUM_MID and tr:
                breadth_count += 1
        breadth_ratio = (breadth_count / eligible_count) if eligible_count > 0 else 0.0

        ma_long_n = max(1, int(self.rules.breadth_ma_long))
        dt_norm = pd.Timestamp(date).normalize()
        if self._last_breadth_date != dt_norm:
            self._breadth_history.append(breadth_ratio)
            if len(self._breadth_history) > ma_long_n:
                self._breadth_history = self._breadth_history[-ma_long_n:]
            self._last_breadth_date = dt_norm
        elif self._breadth_history:
            self._breadth_history[-1] = breadth_ratio

        ma_short_n = max(1, int(self.rules.breadth_ma_short))
        ma_short = float(np.mean(self._breadth_history[-ma_short_n:]))
        ma_long = float(np.mean(self._breadth_history[-ma_long_n:]))
        cooling = (len(self._breadth_history) >= ma_short_n) and (ma_short < ma_long)
        below_floor = (breadth_ratio < float(self.rules.min_breadth_ratio_floor)) or (
            breadth_count < int(self.rules.min_breadth_count)
        )
        if cooling and below_floor:
            return "BRAKE_ZERO"
        if cooling or below_floor:
            return "BRAKE_HALF"
        return "NORMAL"

    # ------------------------------------------------------------------
    # (e) per-market index gate
    # ------------------------------------------------------------------
    @staticmethod
    def _eval_index_gate(
        series: Optional[pd.Series],
        date: pd.Timestamp,
        short_w: int = 50,
        long_w: int = 100,
    ) -> str:
        """Three-tier SMA(short_w, long_w) gate on a price series as-of ``date``."""
        if series is None or series.empty:
            return "NORMAL"
        hist = series.loc[: pd.Timestamp(date)].dropna()
        if len(hist) < short_w:
            return "NORMAL"
        px = float(hist.iloc[-1])
        sma_s = float(hist.tail(short_w).mean())
        if px >= sma_s:
            return "NORMAL"
        if len(hist) >= long_w:
            sma_l = float(hist.tail(long_w).mean())
            if px < sma_l:
                return "BRAKE_ZERO"
        return "BRAKE_HALF"

    def _compute_market_states(self, date: pd.Timestamp) -> Dict[str, str]:
        if not self.rules.market_index_gate:
            return {}
        short_w, long_w = self.rules.index_gate_smas
        return {
            "USA": self._eval_index_gate(self._voo_krw, date, int(short_w), int(long_w)),
            "KOR": self._eval_index_gate(self._kr_idx, date, int(short_w), int(long_w)),
        }

    def _effective_gate_state(self, ticker: str) -> str:
        """Stricter of the breadth state and the ticker's market index state."""
        s_breadth = self._ctx_regime_state
        s_mkt = self._ctx_market_states.get(symbol_region(ticker), "NORMAL")
        rank = max(_GATE_RANK.get(s_breadth, 0), _GATE_RANK.get(s_mkt, 0))
        return _GATE_NAME[rank]

    # ------------------------------------------------------------------
    # (f) dynamic budget and (g) per-position cap
    # ------------------------------------------------------------------
    def _compute_current_equity(
        self,
        date: pd.Timestamp,
        positions: Dict[str, Position],
        data_map: Dict[str, pd.DataFrame],
        cash_balance: float,
        fx_usdkrw: Optional[pd.Series],
        fx_jpykrw: Optional[pd.Series],
        fx_hkdkrw: Optional[pd.Series],
    ) -> float:
        invested = 0.0
        for t, p in positions.items():
            if p.shares <= 0:
                continue
            df = data_map.get(t)
            if df is None or df.empty:
                continue
            close_px = float(df["Close"].iloc[-1])
            invested += self._krw_value(t, p.shares, close_px, date, fx_usdkrw, fx_jpykrw, fx_hkdkrw)
        return float(cash_balance) + invested

    def _compute_effective_cap_krw(self, current_equity: float) -> Optional[float]:
        base_cap = self.rules.max_position_cost_krw
        pct = self.rules.dynamic_cap_equity_pct
        if pct is None:
            return base_cap
        floor_cap = float(base_cap) if base_cap is not None else 9_000_000.0
        return max(floor_cap, current_equity * float(pct))

    def _position_cost_krw(
        self,
        pos: Position,
        date: Optional[pd.Timestamp],
        fx_usdkrw: Optional[pd.Series],
        fx_jpykrw: Optional[pd.Series],
        fx_hkdkrw: Optional[pd.Series],
    ) -> float:
        """Cumulative cost basis in KRW (lot prices, as-of today's FX)."""
        if pos.lots:
            local_cost = sum(float(lot.shares) * float(lot.price) for lot in pos.lots)
        else:
            local_cost = float(pos.shares) * float(pos.avg_price)
        if date is None:
            return local_cost
        fx = fx_rate_to_krw(pos.ticker, date, fx_usdkrw, fx_jpykrw, fx_hkdkrw)
        return local_cost * fx

    def _base_tier_budget(
        self,
        ticker: str,
        universe_fms: pd.DataFrame,
        accumulating_tickers: set,
    ) -> float:
        """Daily ACCUM budget (KRW) under dynamic equity sizing and regime gates."""
        if self.rules.dynamic_budget_equity_pct is None:
            base = super()._get_target_value(ticker, universe_fms, accumulating_tickers)
        else:
            got = self._finite_fms(ticker, universe_fms)
            if got is None:
                return 0.0
            fms_val = float(got)
            if fms_val < self.FMS_CUT_EXIT:
                return 0.0
            if not is_tradeable_in_frame(universe_fms, ticker):
                return 0.0
            high_pct, mid_pct = self.rules.dynamic_budget_equity_pct
            if fms_val >= self.FMS_CUT_ACCUM_HIGH:
                base = max(
                    float(self.ACCUM_BUDGET_HIGH_FMS_KRW),
                    self._ctx_current_equity * float(high_pct),
                )
            elif fms_val >= self.FMS_CUT_ACCUM_MID:
                base = max(
                    float(self.ACCUM_BUDGET_MID_FMS_KRW),
                    self._ctx_current_equity * float(mid_pct),
                )
            else:
                base = 0.0

        if base <= 0.0:
            return 0.0
        gate = self._effective_gate_state(ticker)
        if gate == "BRAKE_ZERO":
            return 0.0
        if gate == "BRAKE_HALF":
            base = base * 0.5
        return base

    def _get_target_value(
        self,
        ticker: str,
        universe_fms: pd.DataFrame,
        accumulating_tickers: set,
    ) -> float:
        if self._is_excluded_market(ticker):
            return 0.0
        if self.rules.no_rebuy_after_trailing and ticker in self._trailing_triggered:
            return 0.0

        raw_tv = self._base_tier_budget(ticker, universe_fms, accumulating_tickers)
        if raw_tv <= 0.0:
            return 0.0
        self._ctx_unclamped_tv[ticker] = raw_tv

        cap = self._ctx_effective_cap_krw
        if cap is not None and ticker in self._ctx_positions:
            pos = self._ctx_positions[ticker]
            cost_krw = self._position_cost_krw(
                pos,
                self._ctx_date,
                self._ctx_fx_usdkrw,
                self._ctx_fx_jpykrw,
                self._ctx_fx_hkdkrw,
            )
            remaining = float(cap) - cost_krw
            if remaining <= 0.0:
                return 0.0
            if remaining < raw_tv:
                df = self._ctx_data_map.get(ticker)
                if df is not None and not df.empty and self._ctx_date is not None:
                    px_local = float(df["Close"].iloc[-1])
                    px_krw = local_to_krw(
                        ticker,
                        px_local,
                        self._ctx_date,
                        self._ctx_fx_usdkrw,
                        self._ctx_fx_jpykrw,
                        self._ctx_fx_hkdkrw,
                    )
                    if px_krw > remaining:
                        return 0.0
                return remaining

        return raw_tv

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
        """One-share exception is judged against the unclamped tier budget."""
        orig_tv = self._ctx_unclamped_tv.get(ticker, target_value)
        return super()._within_buy_price_cap(
            ticker, df, orig_tv, date, fx_usdkrw, fx_jpykrw, fx_hkdkrw
        )

    def _passes_new_entry_gates(
        self,
        cand: str,
        cand_fms: float,
        universe_fms: pd.DataFrame,
        accum_set: set,
        fms_col: pd.Series,
        data_map: Dict[str, pd.DataFrame],
        date: pd.Timestamp,
        fx_usdkrw: Optional[pd.Series],
        fx_jpykrw: Optional[pd.Series],
        fx_hkdkrw: Optional[pd.Series],
    ) -> Optional[float]:
        if self._is_excluded_market(cand):
            return None
        if self._effective_gate_state(cand) != "NORMAL":
            return None
        return super()._passes_new_entry_gates(
            cand,
            cand_fms,
            universe_fms,
            accum_set,
            fms_col,
            data_map,
            date,
            fx_usdkrw,
            fx_jpykrw,
            fx_hkdkrw,
        )

    # ------------------------------------------------------------------
    # (c) trailing sell fraction
    # ------------------------------------------------------------------
    def _trailing_sell_qty(self, shares: int) -> int:
        """Trailing sell quantity. 0.50 keeps v1.25 int() truncation for audit reuse."""
        frac = float(self.rules.trail_sell_fraction)
        if abs(frac - 0.50) < 1e-12:
            qty = max(1, int(shares * 0.5))
        else:
            qty = max(1, int(np.ceil(shares * frac)))
        return min(int(shares), qty)

    # ------------------------------------------------------------------
    # Order pipeline
    # ------------------------------------------------------------------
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
        """Five-step daily pipeline (stops, trend exit + sizing, entry, force circulation, emit)."""
        orders: List[Order] = []
        positions_to_close_intraday: List[str] = []
        blocked_from_buy: set = set()
        displaced_today: set = set()
        intraday_proceeds_krw = 0.0

        for p in list(positions.values()):
            p.transition_tag = ""
            if p.is_in:
                p.set_in_action(ActionStatus.HOLD)

        # Step 1: hard stop (daily close, next-open fill) and trailing stop (intraday low)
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

            entry_dt = self._first_entry_date(p)
            prior_3d_median = self.prior_day_3d_median(df, on_or_after=entry_dt)
            if not np.isnan(prior_3d_median):
                is_active = self._trailing_is_active(p, prior_3d_median)
                if is_active and p.highest_3d_median > 0:
                    trail_stop_price = p.highest_3d_median * self.TRAIL_TRIGGER_MULT
                    if day_low <= trail_stop_price:
                        exec_price = (
                            day_open if day_open < trail_stop_price else trail_stop_price
                        )
                        qty_to_sell = self._trailing_sell_qty(p.shares)
                        if qty_to_sell > 0:
                            self._capture_trail_trigger_hwm(
                                p.ticker, float(p.highest_3d_median)
                            )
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
                    if prior_3d_median > p.highest_3d_median:
                        p.highest_3d_median = prior_3d_median

        # Step 2: trend exit (FMS < 1.5) and IN-slot sizing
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

        # Step 3: admit unheld names and LIQUIDATING readmits (Top-20 + FMS >= 4.5 + Tradeable)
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

        # Step 4: force circulation (cash shortage or slot cap) and re-entry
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

            # Group 1: below-midpoint names, weakest 1M momentum first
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

            # Group 2: below-cohort-median FMS, smallest mark-to-market first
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

        # Step 5: emit liquidation SELLs, then BUYs ranked by FMS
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
        self._sync_trailing_state(positions)

        self._ctx_date = date
        self._ctx_positions = positions
        self._ctx_data_map = data_map
        self._ctx_fx_usdkrw = fx_usdkrw
        self._ctx_fx_jpykrw = fx_jpykrw
        self._ctx_fx_hkdkrw = fx_hkdkrw
        self._ctx_unclamped_tv = {}
        # Regime and index gates read the raw (not damped) universe.
        self._ctx_regime_state = self._compute_regime_state(date, universe_fms)
        self._ctx_market_states = self._compute_market_states(date)
        if (
            self.rules.dynamic_budget_equity_pct is not None
            or self.rules.dynamic_cap_equity_pct is not None
        ):
            self._ctx_current_equity = self._compute_current_equity(
                date, positions, data_map, cash_balance, fx_usdkrw, fx_jpykrw, fx_hkdkrw
            )
        else:
            self._ctx_current_equity = float(cash_balance)
        self._ctx_effective_cap_krw = self._compute_effective_cap_krw(self._ctx_current_equity)

        try:
            orders = self._get_orders_champion(
                date=date,
                positions=positions,
                universe_fms=universe_fms,
                data_map=data_map,
                cash_balance=cash_balance,
                fx_usdkrw=fx_usdkrw,
                fx_jpykrw=fx_jpykrw,
                fx_hkdkrw=fx_hkdkrw,
            )
            for o in orders:
                if o.signal_type == SignalType.SELL and "TRAILING_STOP" in (o.reason or ""):
                    self._trailing_triggered.add(o.ticker)
            return orders
        finally:
            self._ctx_date = None
            self._ctx_positions = {}
            self._ctx_data_map = {}
            self._ctx_fx_usdkrw = None
            self._ctx_fx_jpykrw = None
            self._ctx_fx_hkdkrw = None
            self._ctx_unclamped_tv = {}
            self._ctx_regime_state = "NORMAL"
            self._ctx_market_states = {}
            self._ctx_current_equity = 0.0
            self._ctx_effective_cap_krw = None


def build_strategy_engine(
    preset: Optional[str] = None,
    *,
    voo_krw: Optional[pd.Series] = None,
    kr_idx: Optional[pd.Series] = None,
    **strategy_kwargs,
) -> StrategyEngine:
    """Construct the engine for a preset. ``legacy_v125`` returns the plain base engine."""
    from src.logic.champion_rules import PRESET_V210, resolve_strategy_preset
    from src.logic.trailing_rearm import TrailingRearmStrategyEngine

    name = resolve_strategy_preset(preset)
    rules = champion_rules_for(name)
    if rules is None:
        return StrategyEngine(**strategy_kwargs)
    if name == PRESET_V210:
        return TrailingRearmStrategyEngine(
            rules, voo_krw=voo_krw, kr_idx=kr_idx, **strategy_kwargs
        )
    return ChampionStrategyEngine(rules, voo_krw=voo_krw, kr_idx=kr_idx, **strategy_kwargs)
