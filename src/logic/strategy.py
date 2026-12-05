import pandas as pd
import numpy as np
from typing import List, Dict, Optional
from enum import Enum
from dataclasses import dataclass, field

from src.logic.currency import fx_rate_to_krw, has_bar_on, local_to_krw
from src.logic.entry_gate import EntryGateConfig, GATE_NONE, passes_entry_gate
from src.logic.tradeable import is_tradeable_in_frame


class PositionStatus(Enum):
    ACCUMULATING = 1
    LIQUIDATING = 2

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
    
    # FIFO Tracking
    lots: List[BuyLot] = field(default_factory=list)
    
    # liquidation specific
    liquidation_start_total_val: float = 0.0
    liquidation_start_shares: int = 0
    liquidation_days_passed: int = 0
    newly_liquidating: bool = False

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
    # Intraday risk (STRATEGY_DESCRIPTION §3.C)
    HARD_STOP_MULT = 0.88  # −12% vs avg
    TRAIL_ACTIVATION_MULT = 1.07  # +7% vs avg
    TRAIL_TRIGGER_MULT = 0.93  # −7% vs trail HWM
    TRAIL_MEDIAN_WINDOW = 3

    def __init__(
        self,
        max_positions: int = 100,
        entry_gate: Optional[EntryGateConfig] = None,
    ):
        self.max_positions = max_positions
        # None → production EQ gate; pass EntryGateConfig(GATE_NONE) to disable.
        self.entry_gate = (
            entry_gate if entry_gate is not None else EntryGateConfig.production()
        )
    
    def calculate_ema(self, prices: pd.Series, span: int) -> float:
        if len(prices) < span:
            return np.nan
        return prices.ewm(span=span, adjust=False).mean().iloc[-1]

    def meets_trend_exit_gate(self, df: pd.DataFrame) -> bool:
        """
        Priority-2 trend exit: Day-T close < EMA20 and the last 5 closes
        (incl. Day T) are each below that day's SMA20.
        """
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
        """ACCUM slots: held ACCUM excluding intraday full exits + same-day unheld admits."""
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
        Daily buy budget (KRW) from the **ACCUMULATING cohort** only
        (``accumulating_tickers`` ∪ ``ticker``; caller excludes LIQUIDATING
        and includes same-day admits). Not universe-wide FMS rank.

        - Cohort top 10 by FMS (desc; ticker asc tie-break) → 300,000
        - Else FMS >= cohort median → 200,000
        - Else → 0 (no buy; stay ACCUMULATING)
        - Tradeable == False / FMS NaN → 0 always (Momentum v5.1.0)
        """
        fms_val = float("nan")
        if ticker in universe_fms.index:
            fms_val = float(universe_fms.loc[ticker, "FMS"])

        # Non-tradeable / missing score: never positive daily buy (적립중단).
        if not is_tradeable_in_frame(universe_fms, ticker) or (fms_val != fms_val):
            return 0.0

        cohort = set(accumulating_tickers) | {ticker}
        scores: Dict[str, float] = {}
        for t in cohort:
            if t in universe_fms.index:
                v = float(universe_fms.loc[t, "FMS"])
            elif t == ticker:
                v = float(fms_val)
            else:
                continue
            if v == v:  # drop NaN
                scores[t] = v
        if ticker not in scores:
            return 0.0

        # Stable top-10 cut so tied FMS still yield a finite 300k cohort.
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
        """
        Doc Rescue: LIQUIDATING ∩ FMS top-50 ∩ close >= EMA50 → ACCUMULATING.
        Not gated on free slots. Skip same-day newly_liquidating names.
        """
        if len(universe_fms) == 0:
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
            p.liquidation_days_passed = 0
            p.newly_liquidating = False
            p.liquidation_start_shares = 0
            p.liquidation_start_total_val = 0.0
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
        """
        Admit non-ACCUMULATING names (unheld or LIQUIDATING) in FMS order when
        the candidate would rank within NEW_ENTRY_RANK_LIMIT among
        (current ACCUMULATING + same-day admits + candidate). Limited by
        remaining_spots. Same-day newly_liquidating names are skipped.
        """
        if remaining_spots <= 0 or len(universe_fms) == 0:
            return buy_capital_needed
        if "FMS" not in universe_fms.columns:
            return buy_capital_needed

        fms_col = universe_fms["FMS"]
        # Working set of tickers treated as ACCUMULATING for combined ranking
        # (include prior same-day admits; exclude intraday hard-stopped names).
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

            if cand not in fms_col.index:
                continue
            cand_fms = float(fms_col.loc[cand])

            # Rank cand within accum_set ∪ {cand} by FMS (desc)
            combined_scores = []
            for t in accum_set:
                if t in fms_col.index:
                    combined_scores.append(float(fms_col.loc[t]))
                else:
                    combined_scores.append(float("-inf"))
            combined_scores.append(cand_fms)
            combined_scores.sort(reverse=True)
            # ties: worst (highest) rank among equals — use 1-based position of cand
            rank = 1
            for s in combined_scores:
                if s > cand_fms:
                    rank += 1
                else:
                    break
            if rank > self.NEW_ENTRY_RANK_LIMIT:
                continue

            # Momentum v5.1.0: new admits require Tradeable == True.
            if not is_tradeable_in_frame(universe_fms, cand):
                continue

            # Entry survival gate (Score B): after Top20, before price-cap.
            if self.entry_gate.gate_id != GATE_NONE:
                row = {}
                if cand in universe_fms.index:
                    row = universe_fms.loc[cand].to_dict()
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
                # Restart to ACCUM even when tv=0 (hold/monitor, no buy).
                p.status = PositionStatus.ACCUMULATING
                p.liquidation_days_passed = 0
                p.newly_liquidating = False
                p.liquidation_start_shares = 0
                p.liquidation_start_total_val = 0.0
                if tv > 0 and cand not in potential_buys:
                    potential_buys.append(cand)
                    buy_capital_needed += tv
                accum_set.add(cand)
                remaining_spots -= 1
            else:
                # Unheld: only open a slot when there is a positive buy budget.
                if tv <= 0:
                    continue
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
        intraday_proceeds_krw = 0.0
        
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
                # 1. Hard Stop (−12% vs avg)
                hard_stop_price = p.avg_price * self.HARD_STOP_MULT
                if day_low <= hard_stop_price:
                    exec_price = day_open if day_open < hard_stop_price else hard_stop_price
                    orders.append(Order(p.ticker, SignalType.SELL, p.shares, reason="HARD_STOP_m", execution_price=exec_price))
                    positions_to_close_intraday.append(p.ticker)
                    blocked_from_buy.add(p.ticker)
                    intraday_proceeds_krw += self._krw_value(
                        p.ticker, p.shares, exec_price, date, fx_usdkrw, fx_jpykrw, fx_hkdkrw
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
                        if day_low <= trail_stop_price:
                            exec_price = (
                                day_open if day_open < trail_stop_price else trail_stop_price
                            )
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
        
        buy_capital_needed = 0.0
        potential_buys = []
        
        for ticker, p in positions.items():
            if ticker in positions_to_close_intraday or ticker in blocked_from_buy:
                continue

            if p.status == PositionStatus.ACCUMULATING:
                df = data_map.get(ticker)
                if df is not None and self.meets_trend_exit_gate(df):
                     current_close = float(df["Close"].iloc[-1])
                     p.status = PositionStatus.LIQUIDATING
                     p.liquidation_start_total_val = self._krw_value(
                         ticker, p.shares, current_close, date, fx_usdkrw, fx_jpykrw, fx_hkdkrw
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

        # Rescue before new entries (doc: immediate restore, not slot-gated)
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

        # 4. Entry Signals (New Buys under Max positions cap)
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

        # Liquidity check: force holdings into LIQUIDATING (midpoint, then FMS bottom-half by mark KRW)
        current_projected_cash = cash_balance + intraday_proceeds_krw

        for ticker, p in positions.items():
            if ticker in positions_to_close_intraday:
                continue

            if p.status == PositionStatus.LIQUIDATING:
                df = data_map.get(ticker)
                curr_price = df["Close"].iloc[-1] if df is not None else 0
                curr_val = self._krw_value(
                    ticker, p.shares, curr_price, date, fx_usdkrw, fx_jpykrw, fx_hkdkrw
                )
                start_val = p.liquidation_start_total_val or curr_val
                start_shares = p.liquidation_start_shares or p.shares

                proceeds = 0.0
                if start_val <= 1_000_000:
                    # Small: 200k slice (engine may sell 1 share if Open > 200k)
                    proceeds = curr_val if curr_val < 200_000 else 200_000.0
                else:
                    # Large: match scheduled ceil(start_shares/20) × Day-T mark
                    daily_qty = max(1, int(np.ceil(start_shares / 20.0)))
                    proceeds = self._krw_value(
                        ticker, daily_qty, curr_price, date, fx_usdkrw, fx_jpykrw, fx_hkdkrw
                    )

                current_projected_cash += proceeds

        is_short_cash = current_projected_cash < buy_capital_needed
        is_full = accumulating_count >= self.max_positions

        # Run when cash-short or full — not gated on potential_buys alone (new_buys matter).
        if is_short_cash or is_full:
            # Group 1 / cand_info: ALL ACCUM (doc §3.C), not only potential_buys
            cand_info = []
            for ticker, p in positions.items():
                if p.status != PositionStatus.ACCUMULATING:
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

                fms_val = float("nan")
                if ticker in universe_fms.index:
                    fms_val = float(universe_fms.loc[ticker, "FMS"])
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
                if p.status != PositionStatus.ACCUMULATING:
                    return
                p.status = PositionStatus.LIQUIDATING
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
                    if t in universe_fms.index:
                        v = float(universe_fms.loc[t, "FMS"])
                        if v == v:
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
                    fms_val = float("nan")
                    if t in universe_fms.index:
                        fms_val = float(universe_fms.loc[t, "FMS"])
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

            # Same-day slot replace: refill new entries into freed spots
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

        # Generate Final Orders
        for ticker, p in positions.items():
            if ticker in positions_to_close_intraday:
                continue

            if p.status == PositionStatus.LIQUIDATING:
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
                    if curr_val < 200_000:
                        qty_to_sell = p.shares 
                    else:
                         orders.append(Order(ticker, SignalType.SELL, 0, target_value=200_000.0))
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
            if ticker in positions and positions[ticker].status == PositionStatus.LIQUIDATING:
                continue

            tv = self._get_target_value(ticker, universe_fms, accum_for_budget)
            # Cohort median can rise after same-day admits; never emit tv<=0 BUY
            # (fill path used to treat 0 as +90k → 1-share buys under 90k KRW).
            if tv <= 0:
                continue
            fms_val = float("-inf")
            if len(universe_fms) > 0 and ticker in universe_fms.index:
                fms_val = float(universe_fms.loc[ticker, "FMS"])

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
