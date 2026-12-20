"""v2.1.0 T2 trailing rearm, promoted from research ``trailing_rearm`` policy T2.

Before the first trailing fill the path matches the frozen v2.0.0 B0 champion:
arm when the prior-day 3d Close median is at least ``avg * 1.10``, fire when
``Low <= HWM * 0.93``, sell ``ceil(40%)`` (minimum 1 share), and keep
``no_rebuy_after_trailing``.

On a trailing fill the engine stores the HWM used that day as ``prev_hwm``
before the backtester resets HWM to the fill-basis ``prior_3d_median``. While
disarmed, HWM keeps tracking MED3. Rearm requires a strict breakout
``prior_3d_median > prev_hwm`` **and** ``prior_3d_median >= avg * 1.10``.
Equality does not rearm. A later fire replaces ``prev_hwm`` with that day's
trigger HWM. A full exit clears ``prev_hwm`` and the rest of the trailing life.

T1/T3/T4/T5 and average-cost lots stay in ``research/trailing_rearm``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional

import pandas as pd

from src.logic.champion_engine import ChampionStrategyEngine
from src.logic.strategy import Position


@dataclass
class TrailRearmState:
    """Per open-position T2 lifecycle. Cleared on full exit."""

    disarmed: bool = False
    prev_hwm: Optional[float] = None
    pending_prev_hwm: Optional[float] = None


class TrailingRearmStrategyEngine(ChampionStrategyEngine):
    """Champion engine with T2 breakout rearm. Construct via ``build_strategy_engine``."""

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self._trail_life: Dict[str, TrailRearmState] = {}

    def _life(self, ticker: str) -> TrailRearmState:
        st = self._trail_life.get(ticker)
        if st is None:
            st = TrailRearmState()
            self._trail_life[ticker] = st
        return st

    def _sync_rearm_state(self, positions: Dict[str, Position]) -> None:
        live = {t for t, p in positions.items() if p.shares > 0}
        for stale in list(self._trail_life):
            if stale not in live:
                self._trail_life.pop(stale, None)

    def _t2_armed(
        self,
        st: TrailRearmState,
        prior_3d_median: float,
        avg_price: float,
    ) -> bool:
        plus10 = prior_3d_median >= float(avg_price) * self.TRAIL_ACTIVATION_MULT
        if st.disarmed:
            if st.prev_hwm is None:
                return False
            breakout = prior_3d_median > float(st.prev_hwm)
            return bool(breakout and plus10)
        return plus10

    def _trailing_is_active(self, p: Position, prior_3d_median: float) -> bool:
        st = self._life(p.ticker)
        if st.disarmed and self._t2_armed(st, prior_3d_median, p.avg_price):
            st.disarmed = False
        return (not st.disarmed) and self._t2_armed(st, prior_3d_median, p.avg_price)

    def _capture_trail_trigger_hwm(self, ticker: str, hwm: float) -> None:
        self._life(ticker).pending_prev_hwm = float(hwm)

    def pending_trail_hwm(self, ticker: str) -> Optional[float]:
        st = self._trail_life.get(ticker)
        if st is None or st.pending_prev_hwm is None:
            return None
        return float(st.pending_prev_hwm)

    def on_trailing_fill(
        self,
        ticker: str,
        fill_date: pd.Timestamp,
        fill_price: Optional[float],
        shares_left: int,
        trigger_hwm: Optional[float] = None,
    ) -> None:
        """Record ``prev_hwm`` after the fill. Never called from ``get_orders``."""
        del fill_date, fill_price
        if int(shares_left) <= 0:
            self._trail_life.pop(ticker, None)
            return
        st = self._life(ticker)
        hwm = trigger_hwm if trigger_hwm is not None else st.pending_prev_hwm
        st.prev_hwm = None if hwm is None else float(hwm)
        st.pending_prev_hwm = None
        st.disarmed = True
