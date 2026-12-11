"""Extensible Phase 2 tuning strategy engine (isolated from production src/).

Subclasses ``src.logic.strategy.StrategyEngine`` with a frozen ``TuningConfig``
dataclass so Waves 1-5 can toggle hypotheses cleanly without modifying ``src/``.
Default ``TuningConfig()`` guarantees zero-regression parity with v1.25.0.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Dict, Iterable, List, Optional, Set, Tuple

import numpy as np
import pandas as pd

from src.logic.currency import fx_rate_to_krw, has_bar_on, local_to_krw, symbol_region
from src.logic.strategy import (
    ActionStatus,
    LIQ_REASON_FORCE_LIQUIDITY,
    LIQ_REASON_TREND_EXIT,
    Order,
    Position,
    SignalType,
    StrategyEngine,
    TRANSITION_READMIT,
)
from src.logic.tradeable import coerce_tradeable, is_tradeable_in_frame


@dataclass(frozen=True)
class TuningConfig:
    """Composable tuning knobs for Phase 2 experiments (Wave 1 & Wave 2+)."""

    # Wave 1: Market filter, post-trailing rebuy block, cost cap, front-loading
    exclude_markets: Tuple[str, ...] = ()
    no_rebuy_after_trailing: bool = False
    max_position_cost_krw: Optional[float] = None
    front_load_buy_count: int = 0
    front_load_high_krw: float = StrategyEngine.ACCUM_BUDGET_HIGH_FMS_KRW
    front_load_mid_krw: float = StrategyEngine.ACCUM_BUDGET_MID_FMS_KRW

    # Wave 2: KRW stops, breadth regime brake, FX-linked US slot cap, dynamic cap
    krw_denominated_stops: bool = False
    regime_brake_mode: str = "none"  # "none" | "breadth_sma" | "breadth_trend" | "breadth_floor"
    fx_us_slot_cap: Optional[int] = None
    dynamic_cap_equity_pct: Optional[float] = None
    max_positions: int = 25

    # Wave 2.5: calibrated breadth trend, per-market KRW index gate, dynamic budget
    min_breadth_ratio_floor: float = 0.030
    min_breadth_count: int = 15
    market_index_gate: bool = False
    dynamic_budget_equity_pct: Optional[Tuple[float, float]] = None

    # Wave 3: regime smoothing/hysteresis, churn suppression, fast liquidation
    breadth_ma_short: int = 5
    breadth_ma_long: int = 60
    index_gate_smas: Tuple[int, int] = (50, 100)
    regime_confirm_days: int = 1
    force_liq_on_cash_shortage: bool = True
    replace_fms_buffer: float = 0.0
    min_holding_days_for_force_liq: int = 0
    liquidation_days: int = 20
    liquidation_small_daily_krw: float = StrategyEngine.LIQ_SMALL_DAILY_KRW

    # Wave 4: trailing geometry, overheat/vol entry guard, ATR-adaptive hard stop
    trail_activation_pct: float = 0.07
    trail_drop_pct: float = 0.07
    trail_sell_fraction: float = 0.50
    max_entry_sma20_ext: Optional[float] = None
    max_entry_vol20_ann: Optional[float] = None
    atr_hard_stop_mult: Optional[float] = None
    atr_hard_stop_bounds: Tuple[float, float] = (0.08, 0.14)

    # Wave 5: Vol20_Ann smoothness ranking/damping & rebalance cadence
    fms_vol_rank_power: float = 0.0
    fms_vol_damp_ref: Optional[float] = None
    fms_vol_damp_power: float = 0.5
    rebalance_interval_days: int = 1
    rebalance_budget_mult: float = 1.0


class TuningStrategyEngine(StrategyEngine):
    """StrategyEngine subclass applying ``TuningConfig`` rules cleanly."""

    def __init__(
        self,
        tuning: Optional[TuningConfig] = None,
        *,
        initial_snapshot_tickers: Optional[Iterable[str]] = None,
        voo_krw: Optional[pd.Series] = None,
        kr_idx: Optional[pd.Series] = None,
        **strategy_kwargs,
    ) -> None:
        cfg = tuning if tuning is not None else TuningConfig()
        if "max_positions" not in strategy_kwargs:
            strategy_kwargs["max_positions"] = int(cfg.max_positions)
        if "trail_activation_pct" not in strategy_kwargs:
            strategy_kwargs["trail_activation_pct"] = float(cfg.trail_activation_pct)
        if "trail_drop_pct" not in strategy_kwargs:
            strategy_kwargs["trail_drop_pct"] = float(cfg.trail_drop_pct)
        super().__init__(**strategy_kwargs)
        self.tuning: TuningConfig = cfg
        interval = max(1, int(cfg.rebalance_interval_days))
        self.LIQ_LARGE_SLICE_DAYS = max(1, int(cfg.liquidation_days) // interval)
        self.LIQ_SMALL_DAILY_KRW = float(cfg.liquidation_small_daily_krw) * float(interval)
        self._voo_krw: Optional[pd.Series] = voo_krw
        self._kr_idx: Optional[pd.Series] = kr_idx

        # Per-position lifecycle state (reset when ticker exits positions / WATCH)
        self._trailing_triggered: Set[str] = set()
        self._buy_count: Dict[str, int] = {}
        self._seen_lot_dates: Dict[str, Set[pd.Timestamp]] = {}
        self._highest_3d_median_krw: Dict[str, float] = {}
        self._initialized_positions: bool = False

        # Causal daily breadth ratio history for breadth_trend (no lookahead)
        self._breadth_history: List[float] = []
        self._last_breadth_date: Optional[pd.Timestamp] = None

        # Per-channel hysteresis state for regime_confirm_days > 1
        self._confirm_active: Dict[str, str] = {}
        self._confirm_streak: Dict[str, int] = {}
        self._confirm_last_date: Dict[str, pd.Timestamp] = {}

        # Causal trading-day counter for rebalance_interval_days > 1
        self._rebal_day_idx: int = -1
        self._last_rebal_date: Optional[pd.Timestamp] = None
        self._ctx_is_rebal_day: bool = True

        if initial_snapshot_tickers:
            init_count = max(int(self.tuning.front_load_buy_count), 1)
            for t in initial_snapshot_tickers:
                self._buy_count[str(t)] = init_count
            self._initialized_positions = True

        # Per-day transient context (populated during get_orders)
        self._ctx_date: Optional[pd.Timestamp] = None
        self._ctx_positions: Dict[str, Position] = {}
        self._ctx_data_map: Dict[str, pd.DataFrame] = {}
        self._ctx_fx_usdkrw: Optional[pd.Series] = None
        self._ctx_fx_jpykrw: Optional[pd.Series] = None
        self._ctx_fx_hkdkrw: Optional[pd.Series] = None
        self._ctx_unclamped_tv: Dict[str, float] = {}
        self._ctx_regime_state: str = "NORMAL"  # "NORMAL" | "BRAKE_HALF" | "BRAKE_ZERO"
        self._ctx_market_states: Dict[str, str] = {}
        self._ctx_us_cap_active: bool = False
        self._ctx_current_equity: float = 0.0
        self._ctx_effective_cap_krw: Optional[float] = None

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------
    def _is_excluded_market(self, ticker: str) -> bool:
        if not self.tuning.exclude_markets:
            return False
        t_upper = str(ticker).upper()
        return any(t_upper.endswith(sfx.upper()) for sfx in self.tuning.exclude_markets)

    def _sync_position_state(self, positions: Dict[str, Position]) -> None:
        """Reset exited tickers and update executed BUY counts from Position.lots."""
        live = {t for t, p in positions.items() if p.shares > 0}

        for stale in list(self._trailing_triggered - live):
            self._trailing_triggered.discard(stale)
        for stale in list(set(self._buy_count.keys()) - live):
            self._buy_count.pop(stale, None)
        for stale in list(set(self._seen_lot_dates.keys()) - live):
            self._seen_lot_dates.pop(stale, None)
        for stale in list(set(self._highest_3d_median_krw.keys()) - live):
            self._highest_3d_median_krw.pop(stale, None)

        if not self._initialized_positions:
            init_count = max(int(self.tuning.front_load_buy_count), 1)
            for t in live:
                p = positions[t]
                self._buy_count[t] = max(self._buy_count.get(t, 0), init_count)
                self._seen_lot_dates[t] = {
                    pd.Timestamp(lot.date) for lot in (p.lots or [])
                }
            self._initialized_positions = True
            return

        for t in live:
            p = positions[t]
            seen = self._seen_lot_dates.setdefault(t, set())
            new_fills = 0
            for lot in (p.lots or []):
                dt = pd.Timestamp(lot.date)
                if dt not in seen:
                    seen.add(dt)
                    new_fills += 1
            if new_fills > 0:
                self._buy_count[t] = self._buy_count.get(t, 0) + new_fills

    def _apply_confirm_hysteresis(
        self, channel: str, raw_state: str, date: pd.Timestamp
    ) -> str:
        """Immediate downturn (NORMAL->BRAKE), delayed recovery (N consecutive NORMAL)."""
        confirm_days = max(1, int(self.tuning.regime_confirm_days))
        if confirm_days <= 1:
            self._confirm_active[channel] = raw_state
            self._confirm_streak[channel] = 0
            return raw_state

        dt_norm = pd.Timestamp(date).normalize()
        prev_active = self._confirm_active.get(channel, "NORMAL")
        if self._confirm_last_date.get(channel) == dt_norm:
            return prev_active
        self._confirm_last_date[channel] = dt_norm

        if raw_state != "NORMAL":
            # Immediate downturn with zero lag
            self._confirm_active[channel] = raw_state
            self._confirm_streak[channel] = 0
            return raw_state

        # raw_state == "NORMAL"
        if prev_active == "NORMAL":
            self._confirm_streak[channel] = 0
            return "NORMAL"

        streak = self._confirm_streak.get(channel, 0) + 1
        self._confirm_streak[channel] = streak
        if streak >= confirm_days:
            self._confirm_active[channel] = "NORMAL"
            self._confirm_streak[channel] = 0
            return "NORMAL"
        # Still waiting for confirmation: keep entries blocked via BRAKE_HALF
        self._confirm_active[channel] = "BRAKE_HALF"
        return "BRAKE_HALF"

    def _compute_regime_state(
        self, date: pd.Timestamp, universe_fms: pd.DataFrame
    ) -> str:
        """Evaluate market breadth regime brake state."""
        mode = self.tuning.regime_brake_mode
        if mode not in ("breadth_sma", "breadth_trend", "breadth_floor"):
            return "NORMAL"
        if universe_fms is None or universe_fms.empty or "FMS" not in universe_fms.columns:
            return self._apply_confirm_hysteresis("BREADTH", "BRAKE_ZERO", date)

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

        if mode == "breadth_sma":
            if breadth_count < 8:
                raw = "BRAKE_ZERO"
            elif breadth_ratio < 0.15 or breadth_count < 15:
                raw = "BRAKE_HALF"
            else:
                raw = "NORMAL"
            return self._apply_confirm_hysteresis("BREADTH", raw, date)

        if mode == "breadth_floor":
            if breadth_count < 8:
                raw = "BRAKE_ZERO"
            elif (breadth_ratio < float(self.tuning.min_breadth_ratio_floor)) or (
                breadth_count < int(self.tuning.min_breadth_count)
            ):
                raw = "BRAKE_HALF"
            else:
                raw = "NORMAL"
            return self._apply_confirm_hysteresis("BREADTH", raw, date)

        # mode == "breadth_trend": causal MA_short vs MA_long + calibrated floor
        ma_long_n = max(1, int(self.tuning.breadth_ma_long))
        dt_norm = pd.Timestamp(date).normalize()
        if self._last_breadth_date != dt_norm:
            self._breadth_history.append(breadth_ratio)
            if len(self._breadth_history) > ma_long_n:
                self._breadth_history = self._breadth_history[-ma_long_n:]
            self._last_breadth_date = dt_norm
        elif self._breadth_history:
            self._breadth_history[-1] = breadth_ratio

        ma_short_n = max(1, int(self.tuning.breadth_ma_short))
        ma_short = float(np.mean(self._breadth_history[-ma_short_n:]))
        ma_long = float(np.mean(self._breadth_history[-ma_long_n:]))
        cooling = (len(self._breadth_history) >= ma_short_n) and (ma_short < ma_long)
        below_floor = (breadth_ratio < float(self.tuning.min_breadth_ratio_floor)) or (
            breadth_count < int(self.tuning.min_breadth_count)
        )

        if cooling and below_floor:
            raw = "BRAKE_ZERO"
        elif cooling or below_floor:
            raw = "BRAKE_HALF"
        else:
            raw = "NORMAL"
        return self._apply_confirm_hysteresis("BREADTH", raw, date)

    @staticmethod
    def _eval_index_gate(
        series: Optional[pd.Series],
        date: pd.Timestamp,
        short_w: int = 50,
        long_w: int = 100,
    ) -> str:
        """3-tier SMA(short_w, long_w) gate on a price series as-of date."""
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
        if not self.tuning.market_index_gate:
            return {}
        short_w, long_w = self.tuning.index_gate_smas
        raw_usa = self._eval_index_gate(self._voo_krw, date, int(short_w), int(long_w))
        raw_kor = self._eval_index_gate(self._kr_idx, date, int(short_w), int(long_w))
        return {
            "USA": self._apply_confirm_hysteresis("USA", raw_usa, date),
            "KOR": self._apply_confirm_hysteresis("KOR", raw_kor, date),
        }

    def _effective_gate_state(self, ticker: str) -> str:
        """Return stricter gate between breadth state and per-market index gate."""
        rank = {"NORMAL": 0, "BRAKE_HALF": 1, "BRAKE_ZERO": 2}
        inv = {0: "NORMAL", 1: "BRAKE_HALF", 2: "BRAKE_ZERO"}
        s_breadth = self._ctx_regime_state
        s_mkt = self._ctx_market_states.get(symbol_region(ticker), "NORMAL")
        return inv[max(rank.get(s_breadth, 0), rank.get(s_mkt, 0))]

    def _compute_us_cap_active(
        self, date: pd.Timestamp, fx_usdkrw: Optional[pd.Series]
    ) -> bool:
        """True if fx_us_slot_cap is set and USD/KRW < 50-day SMA."""
        if self.tuning.fx_us_slot_cap is None:
            return False
        if fx_usdkrw is None or fx_usdkrw.empty:
            return False
        hist = fx_usdkrw.loc[: pd.Timestamp(date)].dropna()
        if len(hist) < 50:
            return False
        fx_today = float(hist.iloc[-1])
        fx_sma50 = float(hist.tail(50).mean())
        return fx_today < fx_sma50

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
            invested += self._krw_value(
                t, p.shares, close_px, date, fx_usdkrw, fx_jpykrw, fx_hkdkrw
            )
        return float(cash_balance) + invested

    def _compute_effective_cap_krw(self, current_equity: float) -> Optional[float]:
        """Compute fixed or dynamic equity-proportional position cost cap (KRW)."""
        base_cap = self.tuning.max_position_cost_krw
        pct = self.tuning.dynamic_cap_equity_pct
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
        """Cumulative position cost basis in KRW."""
        if pos.lots:
            local_cost = sum(float(lot.shares) * float(lot.price) for lot in pos.lots)
        else:
            local_cost = float(pos.shares) * float(pos.avg_price)
        if date is None:
            return local_cost
        fx = fx_rate_to_krw(pos.ticker, date, fx_usdkrw, fx_jpykrw, fx_hkdkrw)
        return local_cost * fx

    def _avg_cost_krw(
        self,
        pos: Position,
        date: pd.Timestamp,
        fx_usdkrw: Optional[pd.Series],
        fx_jpykrw: Optional[pd.Series],
        fx_hkdkrw: Optional[pd.Series],
    ) -> float:
        """KRW-denominated average unit cost using each lot's execution-date FX."""
        if pos.lots:
            total_sh = 0.0
            total_krw = 0.0
            for lot in pos.lots:
                sh = float(lot.shares)
                if sh <= 0:
                    continue
                fx_lot = fx_rate_to_krw(
                    pos.ticker, pd.Timestamp(lot.date), fx_usdkrw, fx_jpykrw, fx_hkdkrw
                )
                total_krw += sh * float(lot.price) * fx_lot
                total_sh += sh
            if total_sh > 0:
                return total_krw / total_sh
        fx_today = fx_rate_to_krw(pos.ticker, date, fx_usdkrw, fx_jpykrw, fx_hkdkrw)
        return float(pos.avg_price) * fx_today

    def _prior_day_3d_median_krw(
        self,
        ticker: str,
        df: pd.DataFrame,
        on_or_after: Optional[pd.Timestamp],
        fx_usdkrw: Optional[pd.Series],
        fx_jpykrw: Optional[pd.Series],
        fx_hkdkrw: Optional[pd.Series],
    ) -> float:
        """Prior-day 3-bar Close median in KRW (strictly post-entry, no lookahead)."""
        if df is None or len(df) < 4:
            return float("nan")
        prior = df.iloc[:-1]
        if on_or_after is not None:
            prior = prior.loc[prior.index >= pd.Timestamp(on_or_after)]
        if len(prior) < 3:
            return float("nan")
        last3 = prior["Close"].tail(3)
        vals = [
            float(px) * fx_rate_to_krw(ticker, pd.Timestamp(dt), fx_usdkrw, fx_jpykrw, fx_hkdkrw)
            for dt, px in last3.items()
        ]
        return float(np.median(vals))

    def _base_tier_budget(
        self,
        ticker: str,
        universe_fms: pd.DataFrame,
        accumulating_tickers: set,
    ) -> float:
        """Daily tier budget (KRW) with optional front-loading, equity scaling, and regime gates."""
        if (
            self.tuning.front_load_buy_count > 0
            and self._buy_count.get(ticker, 0) < self.tuning.front_load_buy_count
        ):
            got = self._finite_fms(ticker, universe_fms)
            if got is None or got != got:
                return 0.0
            fms_val = float(got)
            if fms_val < self.FMS_CUT_EXIT:
                return 0.0
            if not is_tradeable_in_frame(universe_fms, ticker):
                return 0.0
            if fms_val >= self.FMS_CUT_ACCUM_HIGH:
                base = float(self.tuning.front_load_high_krw)
            elif fms_val >= self.FMS_CUT_ACCUM_MID:
                base = float(self.tuning.front_load_mid_krw)
            else:
                base = 0.0
        elif self.tuning.dynamic_budget_equity_pct is not None:
            got = self._finite_fms(ticker, universe_fms)
            if got is None or got != got:
                return 0.0
            fms_val = float(got)
            if fms_val < self.FMS_CUT_EXIT:
                return 0.0
            if not is_tradeable_in_frame(universe_fms, ticker):
                return 0.0
            high_pct, mid_pct = self.tuning.dynamic_budget_equity_pct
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
        else:
            base = super()._get_target_value(ticker, universe_fms, accumulating_tickers)

        if base <= 0.0:
            return 0.0

        gate = self._effective_gate_state(ticker)
        if gate == "BRAKE_ZERO":
            return 0.0
        if gate == "BRAKE_HALF":
            base = base * 0.5
        if float(self.tuning.rebalance_budget_mult) != 1.0:
            base = base * float(self.tuning.rebalance_budget_mult)
        return base

    @staticmethod
    def _extract_vol20_ann(ticker: str, universe_fms: pd.DataFrame) -> Optional[float]:
        if (
            universe_fms is None
            or universe_fms.empty
            or "Vol20_Ann" not in universe_fms.columns
            or ticker not in universe_fms.index
        ):
            return None
        raw = universe_fms.loc[ticker, "Vol20_Ann"]
        if isinstance(raw, pd.Series):
            for v in raw.tolist():
                try:
                    fv = float(v)
                except (TypeError, ValueError):
                    continue
                if np.isfinite(fv):
                    return fv
            return None
        try:
            fv = float(raw)
        except (TypeError, ValueError):
            return None
        return fv if np.isfinite(fv) else None

    def _vol_rank_score(
        self, ticker: str, fms_val: float, universe_fms: pd.DataFrame
    ) -> float:
        p = float(self.tuning.fms_vol_rank_power)
        if p <= 0.0 or not np.isfinite(fms_val):
            return float(fms_val)
        vol = self._extract_vol20_ann(ticker, universe_fms)
        if vol is None or vol <= 0.0:
            vol = 0.50
        return float(fms_val) / (max(float(vol), 0.25) ** p)

    def _vol_rank_series(self, universe_fms: pd.DataFrame) -> pd.Series:
        fms_s = universe_fms["FMS"].astype(float)
        p = float(self.tuning.fms_vol_rank_power)
        if p <= 0.0:
            return fms_s
        if "Vol20_Ann" in universe_fms.columns:
            vol_s = pd.to_numeric(universe_fms["Vol20_Ann"], errors="coerce")
            vol_s = vol_s.where(np.isfinite(vol_s) & (vol_s > 0.0), 0.50)
        else:
            vol_s = pd.Series(0.50, index=universe_fms.index, dtype=float)
        denom = np.maximum(vol_s.to_numpy(dtype=float), 0.25) ** p
        return pd.Series(fms_s.to_numpy(dtype=float) / denom, index=universe_fms.index)

    def _damp_universe_fms(self, universe_fms: pd.DataFrame) -> pd.DataFrame:
        ref = self.tuning.fms_vol_damp_ref
        if (
            ref is None
            or universe_fms is None
            or universe_fms.empty
            or "FMS" not in universe_fms.columns
            or "Vol20_Ann" not in universe_fms.columns
        ):
            return universe_fms
        ref_f = float(ref)
        power = float(self.tuning.fms_vol_damp_power)
        out = universe_fms.copy()
        fms_vals = pd.to_numeric(out["FMS"], errors="coerce").to_numpy(dtype=float)
        vol_vals = pd.to_numeric(out["Vol20_Ann"], errors="coerce").to_numpy(dtype=float)
        mask = np.isfinite(fms_vals) & (fms_vals > 0.0) & np.isfinite(vol_vals) & (vol_vals > ref_f)
        if np.any(mask):
            fms_vals = fms_vals.copy()
            fms_vals[mask] = fms_vals[mask] * ((ref_f / vol_vals[mask]) ** power)
            out["FMS"] = fms_vals
        return out

    # ------------------------------------------------------------------
    # Overridden StrategyEngine hooks
    # ------------------------------------------------------------------
    def _get_target_value(
        self,
        ticker: str,
        universe_fms: pd.DataFrame,
        accumulating_tickers: set,
    ) -> float:
        if self._is_excluded_market(ticker):
            return 0.0
        if self.tuning.no_rebuy_after_trailing and ticker in self._trailing_triggered:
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
        """Preserve +90k 1-share exception against original unclamped tier budget."""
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
        # Breadth / per-market index gate blocks new entries and readmits
        if self._effective_gate_state(cand) != "NORMAL":
            return None
        # FX-linked US slot cap during KRW strength (USD/KRW < SMA50)
        if (
            self._ctx_us_cap_active
            and self.tuning.fx_us_slot_cap is not None
            and symbol_region(cand) == "USA"
        ):
            us_count = sum(1 for t in accum_set if symbol_region(t) == "USA")
            if us_count >= int(self.tuning.fx_us_slot_cap):
                return None
        # Wave 4: short-term overheat guard (close / SMA20 - 1 > max_entry_sma20_ext)
        if self.tuning.max_entry_sma20_ext is not None:
            df_c = data_map.get(cand)
            if df_c is not None and not df_c.empty and "Close" in df_c.columns:
                closes = df_c["Close"].dropna()
                if len(closes) >= 20:
                    close_t = float(closes.iloc[-1])
                    sma20 = float(closes.tail(20).mean())
                    if sma20 > 0.0 and ((close_t / sma20) - 1.0) > float(
                        self.tuning.max_entry_sma20_ext
                    ):
                        return None
        # Wave 4: annualized 20d volatility guard (Vol20_Ann > max_entry_vol20_ann)
        if (
            self.tuning.max_entry_vol20_ann is not None
            and universe_fms is not None
            and "Vol20_Ann" in universe_fms.columns
            and cand in universe_fms.index
        ):
            vol_raw = universe_fms.loc[cand, "Vol20_Ann"]
            if isinstance(vol_raw, pd.Series):
                vol_val = float("nan")
                for v in vol_raw.tolist():
                    try:
                        fv = float(v)
                    except (TypeError, ValueError):
                        continue
                    if np.isfinite(fv):
                        vol_val = fv
                        break
            else:
                try:
                    vol_val = float(vol_raw)
                except (TypeError, ValueError):
                    vol_val = float("nan")
            if np.isfinite(vol_val) and vol_val > float(self.tuning.max_entry_vol20_ann):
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

    def _trailing_sell_qty(self, shares: int) -> int:
        """Trailing-stop sell quantity (0.50 preserves exact v1.25 int() truncation)."""
        frac = float(self.tuning.trail_sell_fraction)
        if abs(frac - 0.50) < 1e-12:
            qty = max(1, int(shares * 0.5))
        else:
            qty = max(1, int(math.ceil(shares * frac)))
        return min(int(shares), qty)

    @staticmethod
    def _compute_atr20_pct(df: Optional[pd.DataFrame]) -> Optional[float]:
        """Causal 20-day simple mean True Range divided by as-of Close."""
        if df is None or len(df) < 21:
            return None
        if not {"High", "Low", "Close"}.issubset(df.columns):
            return None
        sub = df[["High", "Low", "Close"]].tail(21).dropna()
        if len(sub) < 21:
            return None
        high = sub["High"].to_numpy(dtype=float)
        low = sub["Low"].to_numpy(dtype=float)
        close = sub["Close"].to_numpy(dtype=float)
        close_t = float(close[-1])
        if not np.isfinite(close_t) or close_t <= 0.0:
            return None
        prev_c = close[:-1]
        tr = np.maximum(
            high[1:] - low[1:],
            np.maximum(np.abs(high[1:] - prev_c), np.abs(low[1:] - prev_c)),
        )
        atr20 = float(np.mean(tr))
        if not np.isfinite(atr20) or atr20 < 0.0:
            return None
        return atr20 / close_t

    def _effective_hard_stop_mult(self, df: Optional[pd.DataFrame]) -> float:
        """Return 1 - stop_pct using ATR20% when atr_hard_stop_mult is configured."""
        if self.tuning.atr_hard_stop_mult is None:
            return float(self.HARD_STOP_MULT)
        atr20_pct = self._compute_atr20_pct(df)
        if atr20_pct is None or not np.isfinite(atr20_pct):
            return float(self.HARD_STOP_MULT)
        min_pct, max_pct = self.tuning.atr_hard_stop_bounds
        stop_pct = min(
            float(max_pct),
            max(float(min_pct), float(self.tuning.atr_hard_stop_mult) * atr20_pct),
        )
        return 1.0 - stop_pct

    def _held_trading_days(
        self, pos: Position, df: Optional[pd.DataFrame], date: pd.Timestamp
    ) -> int:
        """Number of trading bars elapsed since first entry date."""
        entry_dt = self._first_entry_date(pos)
        if entry_dt is None:
            return 9999
        entry_norm = pd.Timestamp(entry_dt).normalize()
        date_norm = pd.Timestamp(date).normalize()
        if df is not None and not df.empty:
            idx = pd.DatetimeIndex(df.index).normalize()
            return int(((idx > entry_norm) & (idx <= date_norm)).sum())
        return max(0, len(pd.bdate_range(entry_norm, date_norm)) - 1)

    def _append_new_entries(
        self,
        universe_fms: pd.DataFrame,
        positions: Dict[str, Position],
        new_buys: List[str],
        buy_capital_needed: float,
        remaining_spots: int,
        blocked_from_buy: set,
        positions_to_close_intraday: List[str],
        data_map: Dict[str, pd.DataFrame],
        date: pd.Timestamp,
        fx_usdkrw: Optional[pd.Series],
        fx_jpykrw: Optional[pd.Series],
        fx_hkdkrw: Optional[pd.Series],
        potential_buys: Optional[List[str]] = None,
        displaced_today: Optional[set] = None,
    ) -> float:
        if float(self.tuning.fms_vol_rank_power) <= 0.0:
            return super()._append_new_entries(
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

        if remaining_spots <= 0 or len(universe_fms) == 0 or "FMS" not in universe_fms.columns:
            return buy_capital_needed

        rank_col = self._vol_rank_series(universe_fms)
        closed = set(positions_to_close_intraday)
        ban = set(displaced_today or ())
        accum_set = {
            t for t, p in positions.items() if p.is_in and t not in closed
        } | set(new_buys)

        ordered_idx = rank_col.sort_values(ascending=False).index.tolist()
        for cand in ordered_idx:
            if remaining_spots <= 0:
                break
            if cand in blocked_from_buy or cand in positions_to_close_intraday:
                continue
            if cand in ban:
                continue
            if cand in accum_set or cand in new_buys:
                continue

            is_liq_readmit = False
            if cand in positions:
                held = positions[cand]
                if self.unify_out_no_rescue and held.is_selling:
                    is_liq_readmit = True
                else:
                    continue

            if cand not in rank_col.index:
                continue
            raw_r = rank_col.loc[cand]
            if isinstance(raw_r, pd.Series):
                raw_r = raw_r.iloc[-1]
            cand_rank = float(raw_r)
            if cand_rank != cand_rank:
                continue

            tv = self._passes_new_entry_gates(
                cand,
                cand_rank,
                universe_fms,
                accum_set,
                rank_col,
                data_map,
                date,
                fx_usdkrw,
                fx_jpykrw,
                fx_hkdkrw,
            )
            if tv is None:
                continue

            if is_liq_readmit:
                self._clear_liq_to_accum(
                    positions[cand], tag=TRANSITION_READMIT, action=ActionStatus.BUY
                )
                if potential_buys is not None and cand not in potential_buys:
                    potential_buys.append(cand)
            else:
                new_buys.append(cand)

            buy_capital_needed += tv
            accum_set.add(cand)
            remaining_spots -= 1
        return buy_capital_needed

    def _best_replacement_fms(
        self,
        universe_fms: pd.DataFrame,
        positions: Dict[str, Position],
        new_buys: List[str],
        blocked_from_buy: set,
        positions_to_close_intraday: List[str],
        displaced_today: set,
        data_map: Dict[str, pd.DataFrame],
        date: pd.Timestamp,
        fx_usdkrw: Optional[pd.Series],
        fx_jpykrw: Optional[pd.Series],
        fx_hkdkrw: Optional[pd.Series],
    ) -> Optional[float]:
        """Highest FMS among unheld/OUT tickers passing all entry gates."""
        if universe_fms is None or universe_fms.empty or "FMS" not in universe_fms.columns:
            return None
        fms_col = universe_fms["FMS"]
        closed = set(positions_to_close_intraday)
        accum_set = {
            t for t, p in positions.items() if p.is_in and t not in closed
        } | set(new_buys)
        ordered = universe_fms.sort_values("FMS", ascending=False)
        for cand in ordered.index.tolist():
            if cand in blocked_from_buy or cand in closed or cand in displaced_today:
                continue
            if cand in accum_set or cand in new_buys:
                continue
            if cand in positions:
                held = positions[cand]
                if not (self.unify_out_no_rescue and held.is_selling):
                    continue
            if cand not in fms_col.index:
                continue
            raw_val = fms_col.loc[cand]
            if isinstance(raw_val, pd.Series):
                raw_val = raw_val.iloc[-1]
            cand_fms = float(raw_val)
            if not np.isfinite(cand_fms):
                continue
            tv = self._passes_new_entry_gates(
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
            if tv is not None:
                return cand_fms
        return None

    def _get_orders_custom(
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
        """Full 5-step pipeline supporting KRW/local stops and Wave 3 Step-4 churn controls."""
        orders: List[Order] = []
        positions_to_close_intraday: List[str] = []
        blocked_from_buy: set = set()
        displaced_today: set = set()
        intraday_proceeds_krw = 0.0

        for p in list(positions.values()):
            p.transition_tag = ""
            if p.is_in:
                p.set_in_action(ActionStatus.HOLD)

        # Step 1: Hard Stop & Trailing Stop (KRW or local currency)
        for p in list(positions.values()):
            df = data_map.get(p.ticker)
            if df is None or df.empty or not has_bar_on(df, date):
                continue

            day_open = float(df["Open"].iloc[-1])
            day_low = float(df["Low"].iloc[-1])
            day_close = float(df["Close"].iloc[-1])

            hs_mult = self._effective_hard_stop_mult(df)
            if self.tuning.krw_denominated_stops:
                fx_today = fx_rate_to_krw(p.ticker, date, fx_usdkrw, fx_jpykrw, fx_hkdkrw)
                avg_cost_krw = self._avg_cost_krw(p, date, fx_usdkrw, fx_jpykrw, fx_hkdkrw)
                hard_stop_krw = avg_cost_krw * hs_mult
                triggered = False
                exec_price = None
                hs_reason = "HARD_STOP_m"

                if self.hard_stop_mode in (
                    self.HARD_STOP_DAILY_CLOSE,
                    self.HARD_STOP_DAILY_CLOSE_NEXT_OPEN,
                ):
                    triggered = (day_close * fx_today) <= hard_stop_krw
                    if triggered:
                        exec_price = (
                            None
                            if self.hard_stop_mode == self.HARD_STOP_DAILY_CLOSE_NEXT_OPEN
                            else day_close
                        )
                else:
                    triggered = (day_low * fx_today) <= hard_stop_krw
                    if triggered:
                        stop_local = hard_stop_krw / fx_today if fx_today > 0 else day_low
                        exec_price = day_open if day_open < stop_local else stop_local
            else:
                hard_stop_price = p.avg_price * hs_mult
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
                        exec_price = (
                            day_open if day_open < hard_stop_price else hard_stop_price
                        )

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
            if self.tuning.krw_denominated_stops:
                fx_today = fx_rate_to_krw(p.ticker, date, fx_usdkrw, fx_jpykrw, fx_hkdkrw)
                avg_cost_krw = self._avg_cost_krw(p, date, fx_usdkrw, fx_jpykrw, fx_hkdkrw)
                prior_3d_med_krw = self._prior_day_3d_median_krw(
                    p.ticker, df, entry_dt, fx_usdkrw, fx_jpykrw, fx_hkdkrw
                )
                hwm_krw = self._highest_3d_median_krw.get(p.ticker, 0.0)
                if not np.isnan(prior_3d_med_krw):
                    is_active = prior_3d_med_krw >= avg_cost_krw * self.TRAIL_ACTIVATION_MULT
                    if is_active and hwm_krw > 0.0:
                        trail_stop_krw = hwm_krw * self.TRAIL_TRIGGER_MULT
                        if (day_low * fx_today) <= trail_stop_krw:
                            trail_stop_local = (
                                trail_stop_krw / fx_today if fx_today > 0 else day_low
                            )
                            exec_price = (
                                day_open if day_open < trail_stop_local else trail_stop_local
                            )
                            qty_to_sell = self._trailing_sell_qty(p.shares)
                            if qty_to_sell > 0:
                                orders.append(
                                    Order(
                                        p.ticker,
                                        SignalType.SELL,
                                        qty_to_sell,
                                        reason="TRAILING_STOP_HALF_m",
                                        execution_price=exec_price,
                                        reference_3d_median=prior_3d_med_krw / fx_today
                                        if fx_today > 0
                                        else prior_3d_med_krw,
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
                        if prior_3d_med_krw > hwm_krw:
                            self._highest_3d_median_krw[p.ticker] = prior_3d_med_krw
            else:
                prior_3d_median = self.prior_day_3d_median(df, on_or_after=entry_dt)
                if not np.isnan(prior_3d_median):
                    is_active = prior_3d_median >= p.avg_price * self.TRAIL_ACTIVATION_MULT
                    if is_active and p.highest_3d_median > 0:
                        trail_stop_price = p.highest_3d_median * self.TRAIL_TRIGGER_MULT
                        if day_low <= trail_stop_price:
                            exec_price = (
                                day_open if day_open < trail_stop_price else trail_stop_price
                            )
                            qty_to_sell = self._trailing_sell_qty(p.shares)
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

        # Wave 5: On non-rebalance days, stops run daily but Steps 2-5 are skipped
        if not self._ctx_is_rebal_day:
            return orders

        # Step 2: Rescue (no-op under unify_out_no_rescue=True) + Trend exit & IN sizing
        self._rescue_liquidating_above_exit(
            positions, universe_fms, blocked_from_buy, positions_to_close_intraday
        )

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

        # Step 3: Entry1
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

        # Step 4: Force circulation & Entry2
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
                if start_val <= 1_000_000:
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
        need_cash_liq = is_short_cash and self.tuning.force_liq_on_cash_shortage
        need_cap_liq = is_full and self.force_liq_on_cap

        if need_cash_liq or need_cap_liq:
            best_cand_fms: Optional[float] = None
            if need_cap_liq and float(self.tuning.replace_fms_buffer) > 0.0:
                best_cand_fms = self._best_replacement_fms(
                    universe_fms,
                    positions,
                    new_buys,
                    blocked_from_buy,
                    positions_to_close_intraday,
                    displaced_today,
                    data_map,
                    date,
                    fx_usdkrw,
                    fx_jpykrw,
                    fx_hkdkrw,
                )

            min_hold = int(self.tuning.min_holding_days_for_force_liq)
            cand_info = []
            for ticker, p in positions.items():
                if not p.is_in:
                    continue
                if ticker in positions_to_close_intraday or ticker in blocked_from_buy:
                    continue
                df = data_map.get(ticker)
                if df is None or len(df) == 0:
                    continue
                if min_hold > 0 and self._held_trading_days(p, df, date) < min_hold:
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

            def _passes_replace_buffer(cand_fms_val: float, cash_short_now: bool) -> bool:
                if cash_short_now and self.tuning.force_liq_on_cash_shortage:
                    return True
                buf = float(self.tuning.replace_fms_buffer)
                if buf <= 0.0:
                    return True
                if best_cand_fms is None:
                    return False
                in_fms = cand_fms_val if np.isfinite(cand_fms_val) else float("-inf")
                return (best_cand_fms - in_fms) >= buf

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
                if start_val <= 1_000_000:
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
                need_cash_now = is_short_cash and self.tuning.force_liq_on_cash_shortage
                need_cap_now = is_full and self.force_liq_on_cap
                if not need_cash_now and not need_cap_now:
                    break
                if liquidated_count >= 10:
                    break
                if not _passes_replace_buffer(c["fms"], is_short_cash):
                    continue
                _force_liquidate(c)

            is_short_cash = current_projected_cash < buy_capital_needed
            is_full = accumulating_count >= self.max_positions
            need_cash_now = is_short_cash and self.tuning.force_liq_on_cash_shortage
            need_cap_now = is_full and self.force_liq_on_cap
            if (need_cash_now or need_cap_now) and liquidated_count < 10:
                accum_g2 = {
                    t
                    for t, pos in positions.items()
                    if pos.is_in and t not in positions_to_close_intraday
                }
                cohort_vals = [
                    self._vol_rank_score(t, v, universe_fms)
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
                    if min_hold > 0 and self._held_trading_days(positions[t], df, date) < min_hold:
                        continue
                    got = self._finite_fms(t, universe_fms)
                    fms_val = float("nan") if got is None else float(got)
                    rank_val = (
                        self._vol_rank_score(t, fms_val, universe_fms)
                        if np.isfinite(fms_val)
                        else float("nan")
                    )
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
                    need_cash_now = is_short_cash and self.tuning.force_liq_on_cash_shortage
                    need_cap_now = is_full and self.force_liq_on_cap
                    if not need_cash_now and not need_cap_now:
                        break
                    if liquidated_count >= 10:
                        break
                    if not _passes_replace_buffer(c["fms"], is_short_cash):
                        continue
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

        # Step 5: Emit SELLs then BUYs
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
                if start_val <= 1_000_000:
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
            prio_val = (
                self._vol_rank_score(ticker, fms_val, universe_fms)
                if np.isfinite(fms_val)
                else float("-inf")
            )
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
        self._sync_position_state(positions)

        dt_norm = pd.Timestamp(date).normalize()
        if self._last_rebal_date != dt_norm:
            self._rebal_day_idx += 1
            self._last_rebal_date = dt_norm
        interval = max(1, int(self.tuning.rebalance_interval_days))
        self._ctx_is_rebal_day = (interval <= 1) or (self._rebal_day_idx % interval == 0)

        self._ctx_date = date
        self._ctx_positions = positions
        self._ctx_data_map = data_map
        self._ctx_fx_usdkrw = fx_usdkrw
        self._ctx_fx_jpykrw = fx_jpykrw
        self._ctx_fx_hkdkrw = fx_hkdkrw
        self._ctx_unclamped_tv = {}
        # Always compute breadth regime on RAW (undamped) universe_fms
        self._ctx_regime_state = self._compute_regime_state(date, universe_fms)
        self._ctx_market_states = self._compute_market_states(date)
        self._ctx_us_cap_active = self._compute_us_cap_active(date, fx_usdkrw)
        work_fms = self._damp_universe_fms(universe_fms)
        if (
            self.tuning.dynamic_cap_equity_pct is not None
            or self.tuning.dynamic_budget_equity_pct is not None
        ):
            self._ctx_current_equity = self._compute_current_equity(
                date, positions, data_map, cash_balance, fx_usdkrw, fx_jpykrw, fx_hkdkrw
            )
        else:
            self._ctx_current_equity = float(cash_balance)
        self._ctx_effective_cap_krw = self._compute_effective_cap_krw(
            self._ctx_current_equity
        )

        try:
            use_custom = (
                self.tuning.krw_denominated_stops
                or (not self.tuning.force_liq_on_cash_shortage)
                or float(self.tuning.replace_fms_buffer) > 0.0
                or int(self.tuning.min_holding_days_for_force_liq) > 0
                or abs(float(self.tuning.trail_sell_fraction) - 0.50) >= 1e-12
                or (self.tuning.atr_hard_stop_mult is not None)
                or float(self.tuning.fms_vol_rank_power) > 0.0
                or int(self.tuning.rebalance_interval_days) > 1
            )
            if use_custom:
                orders = self._get_orders_custom(
                    date=date,
                    positions=positions,
                    universe_fms=work_fms,
                    data_map=data_map,
                    cash_balance=cash_balance,
                    fx_usdkrw=fx_usdkrw,
                    fx_jpykrw=fx_jpykrw,
                    fx_hkdkrw=fx_hkdkrw,
                )
            else:
                orders = super().get_orders(
                    date=date,
                    positions=positions,
                    universe_fms=work_fms,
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
            self._ctx_us_cap_active = False
            self._ctx_current_equity = 0.0
            self._ctx_effective_cap_krw = None
