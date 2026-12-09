import pandas as pd
import numpy as np
from typing import List, Dict, Optional, Tuple
from enum import Enum
from dataclasses import dataclass, field

from src.logic.currency import has_bar_on, local_to_krw
from src.logic.entry_gate import EntryGateConfig, GATE_NONE, passes_entry_gate
from src.logic.tradeable import is_tradeable_in_frame


class SlotStatus(Enum):
    """Axis 1 — 25-slot roster membership (v1.25.0 2-axis state model)."""

    IN = "IN"
    OUT = "OUT"


class ActionStatus(Enum):
    """Axis 2 — daily trading action paired with SlotStatus."""

    BUY = "BUY"
    HOLD = "HOLD"
    SELL_TREND = "SELL_TREND"
    SELL_FORCE = "SELL_FORCE"
    WATCH = "WATCH"


class PositionStatus(Enum):
    # Legacy persistence enum mapped 1:1 with the 2-axis model:
    #   IN  = ACCUMULATING (BUY if FMS>=4.5 & Tradeable & within cap, else HOLD)
    #   OUT = LIQUIDATING (SELL_TREND / SELL_FORCE) + unheld/0-share (WATCH)
    ACCUMULATING = 1
    LIQUIDATING = 2


# Why a position entered LIQUIDATING (OUT axis: SELL_TREND / SELL_FORCE).
LIQ_REASON_TREND_EXIT = "trend_exit"
LIQ_REASON_FORCE_LIQUIDITY = "force_liquidity"

# Day-scoped transition tag when LIQUIDATING re-enters IN via Top-20 & FMS>=4.5.
TRANSITION_READMIT = "readmit"


@dataclass
class BuyLot:
    date: pd.Timestamp
    price: float
    shares: int


@dataclass
class Position:
    ticker: str
    shares: int = 0
    avg_price: float = 0.0
    total_invested: float = 0.0  # listing-currency notional (for avg_price)
    highest_3d_median: float = 0.0  # For trailing stop
    status: PositionStatus = PositionStatus.ACCUMULATING
    # Axis-2 action while in IN slot (BUY vs HOLD); updated each day by StrategyEngine.
    in_action: ActionStatus = ActionStatus.HOLD

    # FIFO Tracking
    lots: List[BuyLot] = field(default_factory=list)

    # liquidation specific
    liquidation_start_total_val: float = 0.0
    liquidation_start_shares: int = 0
    liquidation_days_passed: int = 0
    newly_liquidating: bool = False
    # ``trend_exit`` (P2 / SELL_TREND) or ``force_liquidity`` (P3 / SELL_FORCE).
    liquidation_reason: str = ""
    # Day-scoped tag for status_events (readmit); cleared after log.
    transition_tag: str = ""

    @property
    def slot(self) -> SlotStatus:
        """Axis 1: IN (occupies 1 of 25 slots) vs OUT (0 slots)."""
        if self.shares <= 0 or self.status == PositionStatus.LIQUIDATING:
            return SlotStatus.OUT
        return SlotStatus.IN

    @property
    def action(self) -> ActionStatus:
        """Axis 2: BUY / HOLD (when IN), SELL_TREND / SELL_FORCE / WATCH (when OUT)."""
        if self.shares <= 0:
            return ActionStatus.WATCH
        if self.status == PositionStatus.LIQUIDATING:
            if self.liquidation_reason == LIQ_REASON_FORCE_LIQUIDITY:
                return ActionStatus.SELL_FORCE
            return ActionStatus.SELL_TREND
        return (
            ActionStatus.BUY
            if self.in_action == ActionStatus.BUY
            else ActionStatus.HOLD
        )

    @property
    def is_in(self) -> bool:
        """True iff held and occupying an IN (ACCUMULATING) slot."""
        return self.status == PositionStatus.ACCUMULATING and self.shares > 0

    @property
    def is_out(self) -> bool:
        """True iff OUT of the 25-slot roster (LIQUIDATING or 0-share WATCH)."""
        return not self.is_in

    @property
    def is_selling(self) -> bool:
        """True iff held on the OUT axis executing installment sells."""
        return self.status == PositionStatus.LIQUIDATING and self.shares > 0

    def set_in_action(self, action: ActionStatus) -> None:
        """Update Axis-2 action while in an IN slot (BUY or HOLD)."""
        if action not in (ActionStatus.BUY, ActionStatus.HOLD):
            raise ValueError(f"IN action must be BUY or HOLD, got {action!r}")
        self.in_action = action

    def enter_in(
        self,
        *,
        action: ActionStatus = ActionStatus.BUY,
        tag: str = "",
    ) -> None:
        """Transition OUT (SELL_*) -> IN (ACCUMULATING) and clear liquidation state."""
        if action not in (ActionStatus.BUY, ActionStatus.HOLD):
            raise ValueError(f"IN action must be BUY or HOLD, got {action!r}")
        self.status = PositionStatus.ACCUMULATING
        self.in_action = action
        self.liquidation_days_passed = 0
        self.newly_liquidating = False
        self.liquidation_start_shares = 0
        self.liquidation_start_total_val = 0.0
        self.liquidation_reason = ""
        self.transition_tag = tag

    def enter_out(
        self,
        *,
        reason: str,
        start_total_val: float,
        start_shares: int,
    ) -> None:
        """Transition IN -> OUT (SELL_TREND or SELL_FORCE) and freeze liquidation sizing."""
        self.status = PositionStatus.LIQUIDATING
        self.in_action = ActionStatus.HOLD
        self.liquidation_reason = reason
        self.liquidation_start_total_val = float(start_total_val)
        self.liquidation_start_shares = int(start_shares)
        self.liquidation_days_passed = 0
        self.newly_liquidating = True


def position_state(pos: Optional[Position]) -> Tuple[SlotStatus, ActionStatus]:
    """Return 2-axis ``(slot, action)`` for any ticker (``None`` -> ``(OUT, WATCH)``)."""
    if pos is None or pos.shares <= 0:
        return SlotStatus.OUT, ActionStatus.WATCH
    return pos.slot, pos.action

class SignalType(Enum):
    BUY = 1
    SELL = 2

@dataclass
class Order:
    ticker: str
    signal_type: SignalType
    quantity: int # Number of shares
    status: str = "PENDING"
    reason: str = ""
    execution_price: Optional[float] = None
    target_value: Optional[float] = None # For dynamic value-based execution (KRW)
    reference_3d_median: Optional[float] = None # For resetting trailing stop limit
    priority: float = 0.0  # Higher FMS first when cash is short at fill time

class StrategyEngine:
    # Combined-rank gate: candidate must be ≤ this FMS rank among
    # (ACCUMULATING ∪ same-day admits ∪ candidate).
    NEW_ENTRY_RANK_LIMIT = 20
    # Absolute FMS cuts (BackTest-owned; Momentum v5.3.0 has no action cuts).
    # Tier names only (no KRW amounts in identifiers): amounts below are tunable.
    FMS_CUT_ACCUM_HIGH = 7.5  # FMS >= this → high FMS tier
    FMS_CUT_ACCUM_MID = 4.5  # FMS >= this (and < HIGH) → mid FMS tier
    # Trend-exit cut. Exclusive: FMS < 1.5 exits; Rescue at FMS >= 1.5.
    FMS_CUT_EXIT = 1.5
    # Daily ACCUM buy budget (KRW) per FMS tier: high 900k, mid 600k (N2 / v1.22.0).
    ACCUM_BUDGET_HIGH_FMS_KRW = 900_000.0
    ACCUM_BUDGET_MID_FMS_KRW = 600_000.0
    # Liquidation pace: small lot (start value <= 1M KRW) sells this much per
    # day; large lot sells ceil(start_shares / LIQ_LARGE_SLICE_DAYS) per day.
    LIQ_SMALL_DAILY_KRW = 200_000.0
    LIQ_LARGE_SLICE_DAYS = 20
    # Intraday risk (STRATEGY_DESCRIPTION §3.C)
    HARD_STOP_MULT = 0.88  # −12% vs avg
    TRAIL_ACTIVATION_MULT = 1.07  # +7% vs avg
    TRAIL_TRIGGER_MULT = 0.93  # −7% vs trail HWM
    TRAIL_MEDIAN_WINDOW = 3
    HARD_STOP_INTRADAY_LOW = "intraday_low"
    HARD_STOP_DAILY_CLOSE = "daily_close"
    HARD_STOP_DAILY_CLOSE_NEXT_OPEN = "daily_close_next_open"
    HARD_STOP_MODES = (
        HARD_STOP_INTRADAY_LOW,
        HARD_STOP_DAILY_CLOSE,
        HARD_STOP_DAILY_CLOSE_NEXT_OPEN,
    )
    TRAILING_STOP_INTRADAY_LOW = "intraday_low"
    TRAILING_STOP_DAILY_CLOSE_NEXT_OPEN = "daily_close_next_open"
    TRAILING_STOP_MODES = (
        TRAILING_STOP_INTRADAY_LOW,
        TRAILING_STOP_DAILY_CLOSE_NEXT_OPEN,
    )

    def __init__(
        self,
        max_positions: int = 25,
        entry_gate: Optional[EntryGateConfig] = None,
        accum_high_krw: Optional[float] = None,
        accum_mid_krw: Optional[float] = None,
        hard_stop_mode: str = HARD_STOP_DAILY_CLOSE_NEXT_OPEN,
        force_liq_on_cap: bool = True,
        intraday_hard_stop_guard_pct: Optional[float] = None,
        trailing_stop_mode: str = TRAILING_STOP_INTRADAY_LOW,
        trailing_intraday_guard_pct: Optional[float] = None,
        trail_activation_pct: Optional[float] = None,
        trail_drop_pct: Optional[float] = None,
        unify_out_no_rescue: bool = True,
    ):
        self.max_positions = max_positions
        # None → production gate (gate_none as of v1.16.0); inject GATE_VOL_CAP for lab.
        self.entry_gate = (
            entry_gate if entry_gate is not None else EntryGateConfig.production()
        )
        # v1.24.0 production default (True): OUT unified (LIQUIDATING + WATCH),
        # no 1.5 Rescue; re-entry only via Top-20 & FMS>=4.5 readmit.
        # Pass False only for legacy v1.20.0 golden reproduction.
        self.unify_out_no_rescue = bool(unify_out_no_rescue)
        # Instance overrides (class constants stay production defaults).
        self.ACCUM_BUDGET_HIGH_FMS_KRW = (
            float(accum_high_krw)
            if accum_high_krw is not None
            else float(type(self).ACCUM_BUDGET_HIGH_FMS_KRW)
        )
        self.ACCUM_BUDGET_MID_FMS_KRW = (
            float(accum_mid_krw)
            if accum_mid_krw is not None
            else float(type(self).ACCUM_BUDGET_MID_FMS_KRW)
        )
        mode = str(hard_stop_mode or self.HARD_STOP_DAILY_CLOSE_NEXT_OPEN)
        if mode not in self.HARD_STOP_MODES:
            raise ValueError(
                f"hard_stop_mode must be one of {self.HARD_STOP_MODES}, got {mode!r}"
            )
        self.hard_stop_mode = mode
        # True (default): slot-full also triggers force_liquidity. False: cash-short only.
        self.force_liq_on_cap = bool(force_liq_on_cap)
        # Opt-in intraday −X% hard-stop guard (only with daily_close_next_open).
        self.intraday_hard_stop_guard_pct = (
            float(intraday_hard_stop_guard_pct)
            if intraday_hard_stop_guard_pct is not None
            else None
        )
        tmode = str(trailing_stop_mode or self.TRAILING_STOP_INTRADAY_LOW)
        if tmode not in self.TRAILING_STOP_MODES:
            raise ValueError(
                f"trailing_stop_mode must be one of {self.TRAILING_STOP_MODES}, got {tmode!r}"
            )
        self.trailing_stop_mode = tmode
        self.trailing_intraday_guard_pct = (
            float(trailing_intraday_guard_pct)
            if trailing_intraday_guard_pct is not None
            else None
        )
        # None → production +7% / −7% via class TRAIL_*_MULT.
        act = 0.07 if trail_activation_pct is None else float(trail_activation_pct)
        drop = 0.07 if trail_drop_pct is None else float(trail_drop_pct)
        self.trail_activation_pct = act
        self.trail_drop_pct = drop
        self.TRAIL_ACTIVATION_MULT = 1.0 + act
        self.TRAIL_TRIGGER_MULT = 1.0 - drop
    
    def calculate_ema(self, prices: pd.Series, span: int) -> float:
        if len(prices) < span:
            return np.nan
        return prices.ewm(span=span, adjust=False).mean().iloc[-1]

    def _finite_fms(self, ticker: str, universe_fms: pd.DataFrame) -> Optional[float]:
        if universe_fms is None or universe_fms.empty:
            return None
        if "FMS" not in universe_fms.columns or ticker not in universe_fms.index:
            return None
        raw = universe_fms.loc[ticker, "FMS"]
        # Duplicate index (e.g. cache chunk overlap / concat) → Series; take first finite.
        if isinstance(raw, pd.Series):
            for v in raw.tolist():
                try:
                    fms_val = float(v)
                except (TypeError, ValueError):
                    continue
                if fms_val == fms_val:
                    return fms_val
            return None
        try:
            fms_val = float(raw)
        except (TypeError, ValueError):
            return None
        if fms_val != fms_val:  # NaN
            return None
        return fms_val

    def meets_trend_exit_gate(
        self, ticker: str, universe_fms: pd.DataFrame
    ) -> bool:
        """
        Priority-2 trend exit: finite pure FMS < FMS_CUT_EXIT (1.5).
        Tradeable is ignored.
        """
        fms_val = self._finite_fms(ticker, universe_fms)
        if fms_val is None:
            return False
        return fms_val < self.FMS_CUT_EXIT

    def meets_rescue_gate(
        self, ticker: str, universe_fms: pd.DataFrame
    ) -> bool:
        """Stop installment sells when finite FMS >= FMS_CUT_EXIT (1.5)."""
        fms_val = self._finite_fms(ticker, universe_fms)
        if fms_val is None:
            return False
        return fms_val >= self.FMS_CUT_EXIT

    def _clear_liq_to_accum(
        self,
        p: Position,
        *,
        tag: str = "",
        action: ActionStatus = ActionStatus.BUY,
    ) -> None:
        """Flip OUT (SELL_*) -> IN (ACCUMULATING) and clear installment state."""
        p.enter_in(action=action, tag=tag)

    def _rescue_liquidating_above_exit(
        self,
        positions: Dict[str, Position],
        universe_fms: pd.DataFrame,
        blocked_from_buy: set,
        positions_to_close_intraday: List[str],
    ) -> None:
        """
        Legacy opt-out (``unify_out_no_rescue=False``) only — v1.20.0 golden compat.

        Priority-2 (SELL_TREND) LIQUIDATING only: FMS >= 1.5 -> stop sells (-> IN).
        Priority-3 SELL_FORCE never auto-rescues. Disabled in production default.
        """
        if self.unify_out_no_rescue:
            return
        closed = set(positions_to_close_intraday)
        for ticker, p in positions.items():
            if not p.is_selling:
                continue
            if p.newly_liquidating:
                continue
            if p.liquidation_reason != LIQ_REASON_TREND_EXIT:
                continue
            if ticker in blocked_from_buy or ticker in closed:
                continue
            if not self.meets_rescue_gate(ticker, universe_fms):
                continue
            self._clear_liq_to_accum(p, tag="", action=ActionStatus.HOLD)

    def prior_day_3d_median(
        self,
        df: pd.DataFrame,
        on_or_after: Optional[pd.Timestamp] = None,
    ) -> float:
        """
        Prior-session 3-day Close median (excludes Day-T) for trailing activation/HWM.
        When ``on_or_after`` is set (first lot date), only post-entry closes are used.
        """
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
        """IN slots: held IN excluding intraday/deferred full exits + same-day unheld admits."""
        closed = set(positions_to_close_intraday or [])
        n = sum(1 for t, p in positions.items() if p.is_in and t not in closed)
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
        """True if one share ≤ target_value + 90,000 KRW (doc §3.B)."""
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
        """
        Daily buy budget (KRW) from absolute FMS cuts.

        ``accumulating_tickers`` is accepted for call-site compatibility but
        unused — budget no longer depends on cohort rank / median.

        Priority:
        - non-finite FMS → 0
        - FMS < 1.5 → 0 (편출 handled by trend-exit gate)
        - Tradeable == False → 0 (적립중단)
        - FMS >= 7.5 → 900,000 (``ACCUM_BUDGET_HIGH_FMS_KRW``)
        - FMS >= 4.5 → 600,000 (``ACCUM_BUDGET_MID_FMS_KRW``)
        - else → 0 (적립중단)
        """
        del accumulating_tickers  # absolute cuts; keep kwarg for callers
        got = self._finite_fms(ticker, universe_fms)
        fms_val = float("nan") if got is None else float(got)

        if fms_val != fms_val:
            return 0.0
        if fms_val < self.FMS_CUT_EXIT:
            return 0.0
        if not is_tradeable_in_frame(universe_fms, ticker):
            return 0.0
        if fms_val >= self.FMS_CUT_ACCUM_HIGH:
            return self.ACCUM_BUDGET_HIGH_FMS_KRW
        if fms_val >= self.FMS_CUT_ACCUM_MID:
            return self.ACCUM_BUDGET_MID_FMS_KRW
        return 0.0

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

    def _candidate_top20_rank(
        self,
        cand: str,
        cand_fms: float,
        accum_set: set,
        fms_col: pd.Series,
    ) -> int:
        combined_scores = []
        for t in accum_set:
            if t in fms_col.index:
                combined_scores.append(float(fms_col.loc[t]))
            else:
                combined_scores.append(float("-inf"))
        combined_scores.append(cand_fms)
        combined_scores.sort(reverse=True)
        rank = 1
        for s in combined_scores:
            if s > cand_fms:
                rank += 1
            else:
                break
        return rank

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
        """Return target_value if cand passes Top20/Tradeable/gate/budget/cap, else None."""
        if self._candidate_top20_rank(cand, cand_fms, accum_set, fms_col) > self.NEW_ENTRY_RANK_LIMIT:
            return None
        if not is_tradeable_in_frame(universe_fms, cand):
            return None
        if self.entry_gate.gate_id != GATE_NONE:
            row = {}
            if cand in universe_fms.index:
                row = universe_fms.loc[cand].to_dict()
            if not passes_entry_gate(
                row, self.entry_gate.gate_id, self.entry_gate.params
            ):
                return None
        tv = self._get_target_value(cand, universe_fms, accum_set)
        if tv <= 0:
            return None
        df = data_map.get(cand)
        if df is not None and not self._within_buy_price_cap(
            cand, df, tv, date, fx_usdkrw, fx_jpykrw, fx_hkdkrw
        ):
            return None
        return tv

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
        """
        Admit unheld names (and, when ``unify_out_no_rescue``, LIQUIDATING
        readmits) in FMS order under Top20 / Tradeable / gate / budget / cap.
        LIQ readmits go to ``potential_buys`` (same-day ACCUM buy), not ``new_buys``.
        ``displaced_today`` tickers are excluded (same-day re-entry ban).
        """
        if remaining_spots <= 0 or len(universe_fms) == 0:
            return buy_capital_needed
        if "FMS" not in universe_fms.columns:
            return buy_capital_needed

        fms_col = universe_fms["FMS"]
        closed = set(positions_to_close_intraday)
        ban = set(displaced_today or ())
        accum_set = {
            t for t, p in positions.items() if p.is_in and t not in closed
        } | set(new_buys)

        ordered = universe_fms.sort_values("FMS", ascending=False)
        for cand in ordered.index.tolist():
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

            if cand not in fms_col.index:
                continue
            cand_fms = float(fms_col.loc[cand])
            if cand_fms != cand_fms:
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

    def get_orders(self, 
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
        displaced_today: set = set()
        intraday_proceeds_krw = 0.0

        # Reset day-scoped markers; IN positions default to HOLD until BUY-qualified.
        for p in list(positions.values()):
            p.transition_tag = ""
            if p.is_in:
                p.set_in_action(ActionStatus.HOLD)

        for p in list(positions.values()):
            df = data_map.get(p.ticker)
            if df is None or df.empty:
                continue

            # Intraday risk: only on a real session for this ticker.
            session_open = has_bar_on(df, date)
            day_open = df['Open'].iloc[-1]
            day_low = df['Low'].iloc[-1] 
            day_close = df['Close'].iloc[-1]

            if session_open:
                # 1. Hard Stop (−12% vs avg); optional intraday guard under next-open mode.
                hard_stop_price = p.avg_price * self.HARD_STOP_MULT
                triggered = False
                exec_price = None
                hs_reason = "HARD_STOP_m"

                if (
                    self.hard_stop_mode == self.HARD_STOP_DAILY_CLOSE_NEXT_OPEN
                    and self.intraday_hard_stop_guard_pct is not None
                ):
                    guard_px = p.avg_price * (1.0 - self.intraday_hard_stop_guard_pct)
                    if day_low <= guard_px:
                        triggered = True
                        hs_reason = "HARD_STOP_GUARD_m"
                        exec_price = day_open if day_open < guard_px else guard_px

                if not triggered and self.hard_stop_mode in (
                    self.HARD_STOP_DAILY_CLOSE,
                    self.HARD_STOP_DAILY_CLOSE_NEXT_OPEN,
                ):
                    triggered = day_close <= hard_stop_price
                    if not triggered:
                        exec_price = None
                    elif self.hard_stop_mode == self.HARD_STOP_DAILY_CLOSE_NEXT_OPEN:
                        # Live-like: decide on Close, fill next Open (execution_price=None).
                        exec_price = None
                    else:
                        exec_price = float(day_close)
                elif not triggered:
                    # Production default: intraday Low breach; fill at open or stop.
                    triggered = day_low <= hard_stop_price
                    exec_price = (
                        (day_open if day_open < hard_stop_price else hard_stop_price)
                        if triggered
                        else None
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
                    # Deferred next-open stops do not credit same-day projected cash.
                    if exec_price is not None:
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
                if np.isnan(prior_3d_median):
                    # Not enough post-entry history yet — do not arm/update from pre-entry.
                    prior_3d_median = np.nan

                # 2. Trailing Stop — activation uses prior-day 3d Close median (doc §3.C)
                if not np.isnan(prior_3d_median):
                    is_active = prior_3d_median >= p.avg_price * self.TRAIL_ACTIVATION_MULT

                    if is_active and p.highest_3d_median > 0:
                        trail_stop_price = p.highest_3d_median * self.TRAIL_TRIGGER_MULT
                        fire = False
                        exec_price = None
                        if self.trailing_stop_mode == self.TRAILING_STOP_DAILY_CLOSE_NEXT_OPEN:
                            # Optional intraday guard: Low vs HWM → immediate trail sell.
                            if self.trailing_intraday_guard_pct is not None:
                                guard_px = p.highest_3d_median * (
                                    1.0 - self.trailing_intraday_guard_pct
                                )
                                if day_low <= guard_px:
                                    fire = True
                                    exec_price = (
                                        day_open if day_open < guard_px else guard_px
                                    )
                            if not fire and day_close <= trail_stop_price:
                                fire = True
                                exec_price = None  # fill next Open
                        else:
                            # Production default: intraday Low breach → immediate.
                            if day_low <= trail_stop_price:
                                fire = True
                                exec_price = (
                                    day_open
                                    if day_open < trail_stop_price
                                    else trail_stop_price
                                )
                        if fire:
                            # 50%; at least 1 share so 1-lot positions can exit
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
                                # Full exit (e.g. 1-share trail) frees ACCUM slot same day.
                                if qty_to_sell >= p.shares:
                                    positions_to_close_intraday.append(p.ticker)
                                if exec_price is not None:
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
        
        # Stop installment sells when FMS recovers to >= 1.5 (before §3.B budgets).
        self._rescue_liquidating_above_exit(
            positions,
            universe_fms,
            blocked_from_buy,
            positions_to_close_intraday,
        )

        # Step 2: Trend exit (IN -> OUT/SELL_TREND) & existing IN buy/hold sizing
        buy_capital_needed = 0.0
        potential_buys = []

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
                            ticker,
                            p.shares,
                            current_close,
                            date,
                            fx_usdkrw,
                            fx_jpykrw,
                            fx_hkdkrw,
                        ),
                        start_shares=p.shares,
                    )

                if p.is_in:
                    accum_now = {
                        t for t, pos in positions.items() if pos.is_in
                    }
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

        # Step 3: Entry1 — new admits (WATCH -> IN/BUY) & readmits (SELL_* -> IN/BUY)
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

        # Step 4: Force circulation (IN -> OUT/SELL_FORCE) & Entry2 slot refill
        current_projected_cash = cash_balance + intraday_proceeds_krw

        for ticker, p in positions.items():
            if ticker in positions_to_close_intraday:
                continue

            if p.is_selling:
                df = data_map.get(ticker)
                curr_price = df["Close"].iloc[-1] if df is not None else 0
                curr_val = self._krw_value(
                    ticker, p.shares, curr_price, date, fx_usdkrw, fx_jpykrw, fx_hkdkrw
                )
                start_val = p.liquidation_start_total_val or curr_val
                start_shares = p.liquidation_start_shares or p.shares

                proceeds = 0.0
                if start_val <= 1_000_000:
                    # Small: daily KRW slice (engine may sell 1 share if Open > target)
                    small = self.LIQ_SMALL_DAILY_KRW
                    proceeds = curr_val if curr_val < small else small
                else:
                    # Large: match scheduled ceil(start_shares/LIQ_LARGE_SLICE_DAYS) × Day-T mark
                    daily_qty = max(
                        1, int(np.ceil(start_shares / float(self.LIQ_LARGE_SLICE_DAYS)))
                    )
                    proceeds = self._krw_value(
                        ticker, daily_qty, curr_price, date, fx_usdkrw, fx_jpykrw, fx_hkdkrw
                    )

                current_projected_cash += proceeds

        is_short_cash = current_projected_cash < buy_capital_needed
        is_full = accumulating_count >= self.max_positions

        # Run when cash-short, or full when force_liq_on_cap (default True).
        # force_liq_on_cap=False: slot-full only blocks new entries via remaining_spots.
        if is_short_cash or (is_full and self.force_liq_on_cap):
            # Group 1 / cand_info: ALL IN positions, not only potential_buys
            cand_info = []
            for ticker, p in positions.items():
                if not p.is_in:
                    continue
                if ticker in positions_to_close_intraday or ticker in blocked_from_buy:
                    continue
                df = data_map.get(ticker)
                if df is None or len(df) == 0:
                    continue
                close = df["Close"].iloc[-1]
                ema50 = self.calculate_ema(df["Close"], 50)
                ema20 = self.calculate_ema(df["Close"], 20)

                if len(df) >= 21:
                    r1m = (close / df["Close"].iloc[-21]) - 1.0
                else:
                    r1m = (close / df["Close"].iloc[0]) - 1.0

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

            # Group 1: Midpoint Breach (Day-T close vs EMA midpoint)
            group1_cands = []
            for c in cand_info:
                if np.isnan(c["ema50"]) or np.isnan(c["ema20"]):
                    continue
                midpoint = (c["ema50"] + c["ema20"]) / 2.0
                # Non-tradeable above midpoint: skip Group1 (doc exception).
                if (not c.get("tradeable", True)) and c["price"] > midpoint:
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

            # Group 2: FMS bottom-half IN by Day-T mark KRW ascending
            is_short_cash = current_projected_cash < buy_capital_needed
            is_full = accumulating_count >= self.max_positions
            if (is_short_cash or is_full) and liquidated_count < 10:
                accum_g2 = {
                    t
                    for t, pos in positions.items()
                    if pos.is_in and t not in positions_to_close_intraday
                }
                cohort_vals: List[float] = []
                for t in accum_g2:
                    v = self._finite_fms(t, universe_fms)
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
                    got = self._finite_fms(t, universe_fms)
                    fms_val = float("nan") if got is None else float(got)
                    if fms_val != fms_val or fms_val >= cohort_median:
                        continue
                    close = float(df["Close"].iloc[-1])
                    mark_krw = self._krw_value(
                        t, positions[t].shares, close, date, fx_usdkrw, fx_jpykrw, fx_hkdkrw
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

            # Same-day slot replace (Entry2): refill freed spots (exclude displaced_today).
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

        # Step 5: Generate Final Orders (OUT installment SELLs first, then IN BUYs)
        for ticker, p in positions.items():
            if ticker in positions_to_close_intraday:
                continue

            if p.is_selling:
                df = data_map.get(ticker)
                # Doc §5: no session bar → keep pending fills; do not schedule another slice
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
                        orders.append(
                            Order(ticker, SignalType.SELL, 0, target_value=small)
                        )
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

        # Generate BUY Orders SECOND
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
            # Absolute cuts / Tradeable can yield tv=0; never emit that BUY
            # (fill path used to treat 0 as +90k → 1-share buys under 90k KRW).
            if tv <= 0:
                continue
            got = self._finite_fms(ticker, universe_fms)
            fms_val = float("-inf") if got is None else float(got)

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

        buy_orders_temp.sort(key=lambda x: x[0], reverse=True)
        for _, order in buy_orders_temp:
            orders.append(order)

        return orders
