import pandas as pd
import numpy as np
from typing import List, Dict, Optional
import logging
import json
import os

from src.logic.universe import UniverseSimulator
from src.logic.analysis import FMSCalculator
from src.logic.strategy import (
    ActionStatus,
    BuyLot,
    Order,
    Position,
    PositionStatus,
    SignalType,
    SlotStatus,
    StrategyEngine,
)
from src.logic.currency import (
    fx_rate_to_krw,
    fx_series_ready_for_ticker,
    has_bar_on,
)
from src.logic.fms_fingerprint import fingerprint_metadata
from src.logic.fms_features import PRODUCTION_FORMULA_ID
from src.logic.fms_lab.formulas_step25 import is_step25_formula, step25_fingerprint_params
from src.logic.entry_gate import GATE_NONE, EntryGateConfig
from src.data.storage import StorageManager
from src.data.fx_loader import load_fx_for_fms
from src.logic.champion_engine import (
    ChampionStrategyEngine,
    build_gate_index_series,
    build_strategy_engine,
)
from src.logic.champion_rules import resolve_strategy_preset
from src.logic.sim_bounds import MIN_BACKTEST_START
from src.logic.run_period import RUN_MODE_UNSPECIFIED

logger = logging.getLogger(__name__)

class Backtester:
    def __init__(self, 
                 start_date: pd.Timestamp, 
                 end_date: pd.Timestamp, 
                 initial_capital: float = 300_000_000,
                 storage: StorageManager = None,
                 benchmark_data: pd.DataFrame = None,
                 simulation_id: str = "default",
                 run_id: int = 1,
                 fx_usdkrw: Optional[pd.Series] = None,
                 fx_jpykrw: Optional[pd.Series] = None,
                 fx_hkdkrw: Optional[pd.Series] = None,
                 seed_symbols: Optional[List[str]] = None,
                 seed_value: float = 10_000_000.0,
                 fms_params: Optional[Dict[str, float]] = None,
                 fms_session_id: Optional[str] = None,
                 fms_formula_id: Optional[str] = None,
                 entry_gate: Optional[EntryGateConfig] = None,
                 write_snapshots: bool = True,
                 run_meta: Optional[Dict] = None,
                 log_dir: str = "logs",
                 fms_provider=None,
                 write_state: bool = True,
                 accum_high_krw: Optional[float] = None,
                 accum_mid_krw: Optional[float] = None,
                 max_positions: Optional[int] = None,
                 hard_stop_mode: Optional[str] = None,
                 force_liq_on_cap: Optional[bool] = None,
                 intraday_hard_stop_guard_pct: Optional[float] = None,
                 trailing_stop_mode: Optional[str] = None,
                 trailing_intraday_guard_pct: Optional[float] = None,
                 trail_activation_pct: Optional[float] = None,
                 trail_drop_pct: Optional[float] = None,
                 initial_snapshot_path: Optional[str] = None,
                 unify_out_no_rescue: Optional[bool] = None,
                 strategy_preset: Optional[str] = None):
        
        start_ts = pd.Timestamp(start_date)
        end_ts = pd.Timestamp(end_date)
        if start_ts < MIN_BACKTEST_START:
            logger.warning(
                "Clamping backtest start %s -> %s (FX/multi-market floor + warm-up)",
                start_ts.date(),
                MIN_BACKTEST_START.date(),
            )
            start_ts = MIN_BACKTEST_START
        if end_ts < start_ts:
            end_ts = start_ts
        self.start_date = start_ts
        self.end_date = end_ts
        self.initial_capital = initial_capital
        self.capital = initial_capital # Used for return calc
        self.cash = initial_capital
        self.storage = storage
        self.benchmark_data = benchmark_data
        
        self.simulation_id = simulation_id
        self.run_id = run_id
        self.fms_params = fms_params
        self.fms_session_id = fms_session_id
        self.fms_formula_id = fms_formula_id
        self.entry_gate = (
            entry_gate if entry_gate is not None else EntryGateConfig.production()
        )
        self.write_snapshots_enabled = bool(write_snapshots)
        # False: skip the daily full-history JSON dump (state still written on the last day).
        self.write_state_enabled = bool(write_state)
        # Opt-in replay of memoized universe + FMS (``src.engine.fms_cache.CachedFmsProvider``).
        self.fms_provider = fms_provider
        if fms_provider is not None:
            want = fms_formula_id or PRODUCTION_FORMULA_ID
            if getattr(fms_provider, "formula_id", None) != want:
                raise ValueError(
                    f"fms_provider formula {getattr(fms_provider, 'formula_id', None)!r} "
                    f"!= backtester formula {want!r}"
                )
            if self.entry_gate.gate_id != GATE_NONE:
                checker = getattr(fms_provider, "supports_entry_gate", None)
                if not (callable(checker) and checker(self.entry_gate.gate_id)):
                    raise ValueError(
                        f"fms_provider replay does not provide required columns for "
                        f"entry gate {self.entry_gate.gate_id!r}"
                    )
        # Run mode / requested+applied period (v1.18.0): "random", "fixed_date", or "unspecified".
        self.run_meta: Dict = dict(run_meta) if run_meta else {"run_mode": RUN_MODE_UNSPECIFIED}
        # Step 4/5 opt-in portfolio knobs (None → StrategyEngine production defaults).
        self.accum_high_krw = accum_high_krw
        self.accum_mid_krw = accum_mid_krw
        self.max_positions = max_positions
        self.hard_stop_mode = hard_stop_mode
        self.force_liq_on_cap = force_liq_on_cap
        self.intraday_hard_stop_guard_pct = intraday_hard_stop_guard_pct
        self.trailing_stop_mode = trailing_stop_mode
        self.trailing_intraday_guard_pct = trailing_intraday_guard_pct
        self.trail_activation_pct = trail_activation_pct
        self.trail_drop_pct = trail_drop_pct
        # v1.24.0 default True (OUT unified / no 1.5 rescue); None → StrategyEngine default.
        self.unify_out_no_rescue = unify_out_no_rescue
        # One-shot portfolio inject (None → production INITIAL_SEED path).
        self.initial_snapshot_path = (
            str(initial_snapshot_path).strip() if initial_snapshot_path else None
        ) or None

        self._fx_usdkrw = fx_usdkrw
        self._fx_jpykrw = fx_jpykrw
        self._fx_hkdkrw = fx_hkdkrw
        if self.initial_snapshot_path:
            self.seed_symbols = [] if seed_symbols is None else list(seed_symbols)
        else:
            self.seed_symbols = (
                seed_symbols
                if seed_symbols is not None
                else ["VOO", "QQQ", "IAU", "102110.KS"]
            )
        self.seed_value = seed_value
        
        self.positions: Dict[str, Position] = {}
        self.history = []
        # Append-only ledgers for reporting (never read by decisions).
        self.fills: List[Dict] = []
        self.status_events: List[Dict] = []
        self._pending_orders: List[Order] = []
        
        # Logic Components
        self.universe_sim = UniverseSimulator(storage)
        strat_kwargs = {"entry_gate": self.entry_gate}
        if max_positions is not None:
            strat_kwargs["max_positions"] = int(max_positions)
        if accum_high_krw is not None:
            strat_kwargs["accum_high_krw"] = float(accum_high_krw)
        if accum_mid_krw is not None:
            strat_kwargs["accum_mid_krw"] = float(accum_mid_krw)
        if hard_stop_mode is not None:
            strat_kwargs["hard_stop_mode"] = hard_stop_mode
        if force_liq_on_cap is not None:
            strat_kwargs["force_liq_on_cap"] = bool(force_liq_on_cap)
        if intraday_hard_stop_guard_pct is not None:
            strat_kwargs["intraday_hard_stop_guard_pct"] = float(
                intraday_hard_stop_guard_pct
            )
        if trailing_stop_mode is not None:
            strat_kwargs["trailing_stop_mode"] = trailing_stop_mode
        if trailing_intraday_guard_pct is not None:
            strat_kwargs["trailing_intraday_guard_pct"] = float(
                trailing_intraday_guard_pct
            )
        if trail_activation_pct is not None:
            strat_kwargs["trail_activation_pct"] = float(trail_activation_pct)
        if trail_drop_pct is not None:
            strat_kwargs["trail_drop_pct"] = float(trail_drop_pct)
        if unify_out_no_rescue is not None:
            strat_kwargs["unify_out_no_rescue"] = bool(unify_out_no_rescue)
        # v2.1.0 T2 rearm by default; "v2.0.0" is frozen B0; "legacy_v125" is v1.25.0.
        self.strategy_preset: str = resolve_strategy_preset(strategy_preset)
        self.strategy = build_strategy_engine(self.strategy_preset, **strat_kwargs)
        self.run_meta.setdefault("strategy_preset", self.strategy_preset)

        self._fms_meta = {
            **fingerprint_metadata(
                (
                    step25_fingerprint_params(fms_formula_id)
                    if fms_params is None and is_step25_formula(fms_formula_id)
                    else fms_params
                ),
                fms_session_id=fms_session_id,
                formula_id=fms_formula_id or PRODUCTION_FORMULA_ID,
            ),
            **self.entry_gate.to_meta(),
            "accum_high_krw": float(self.strategy.ACCUM_BUDGET_HIGH_FMS_KRW),
            "accum_mid_krw": float(self.strategy.ACCUM_BUDGET_MID_FMS_KRW),
            "max_positions": int(self.strategy.max_positions),
            "hard_stop_mode": self.strategy.hard_stop_mode,
            "force_liq_on_cap": bool(self.strategy.force_liq_on_cap),
            "intraday_hard_stop_guard_pct": self.strategy.intraday_hard_stop_guard_pct,
            "trailing_stop_mode": self.strategy.trailing_stop_mode,
            "trailing_intraday_guard_pct": self.strategy.trailing_intraday_guard_pct,
            "trail_activation_pct": float(self.strategy.trail_activation_pct),
            "trail_drop_pct": float(self.strategy.trail_drop_pct),
            "unify_out_no_rescue": bool(self.strategy.unify_out_no_rescue),
        }
        
        # Loader for master symbol list
        self.master_list = [] 
        
        # Dashboard Support
        self.log_dir = log_dir
        self.snapshot_dir = os.path.join(self.log_dir, "snapshots")
        
        os.makedirs(self.log_dir, exist_ok=True)
        os.makedirs(self.snapshot_dir, exist_ok=True)
        self.state_file = os.path.join(self.log_dir, "simulation_state.json")
        self.daily_events = {
            "new_buys": [],         # List of {ticker, amount}
            "new_liquidating": [],  # List of ticker
            "hard_stops": [],       # List of ticker
            "trailing_stops": []    # List of {ticker, return_pct}
        }

        self._snapshot_meta: Dict = {}
        if self.initial_snapshot_path:
            self._apply_initial_snapshot()

    def _apply_initial_snapshot(self) -> None:
        """Load cash + ACCUM positions from ``initial_snapshot_path`` (one-shot)."""
        from src.logic.initial_snapshot import (
            build_positions_from_snapshot,
            load_snapshot_file,
        )

        snap = load_snapshot_file(self.initial_snapshot_path)
        self.initial_capital = float(snap.initial_capital)
        self.capital = float(snap.initial_capital)
        self.cash = float(snap.initial_cash_krw)
        self.seed_symbols = []
        positions, missing = build_positions_from_snapshot(
            snap, storage=self.storage, strategy=self.strategy
        )
        self.positions = positions
        self._snapshot_meta = {
            "initial_snapshot_path": snap.path,
            "initial_snapshot_asof": snap.asof.strftime("%Y-%m-%d"),
            "initial_snapshot_holdings": len(positions),
            "initial_snapshot_missing_tickers": list(missing),
            "initial_cash_krw": float(snap.initial_cash_krw),
        }
        self.run_meta = {**self.run_meta, **self._snapshot_meta}
        self._fms_meta = {**self._fms_meta, **self._snapshot_meta}
        logger.info(
            "Loaded initial snapshot %s asof=%s cash=%.0f capital=%.0f positions=%s missing=%s",
            snap.path,
            snap.asof.date(),
            self.cash,
            self.initial_capital,
            len(positions),
            missing or [],
        )

    def set_master_list(self, symbols: List[str]):
        self.master_list = symbols

    def reset_daily_events(self):
        self.daily_events = {
            "new_buys": [],
            "new_liquidating": [],
            "hard_stops": [],
            "trailing_stops": []
        }

    def _resolve_fx(self):
        if self._fx_usdkrw is not None or self._fx_jpykrw is not None or self._fx_hkdkrw is not None:
            return self._fx_usdkrw, self._fx_jpykrw, self._fx_hkdkrw
        return load_fx_for_fms()

    def _ticker_frame(self, ticker: str) -> Optional[pd.DataFrame]:
        if self.storage is None:
            return None
        return self.storage.load_data(ticker)

    def _attach_champion_gate_series(self) -> None:
        """Feed VOO-in-KRW and 102110.KS into the champion index gate (storage + resolved FX)."""
        if not isinstance(self.strategy, ChampionStrategyEngine):
            return
        voo_krw, kr_idx = build_gate_index_series(
            self._ticker_frame("VOO"),
            self._ticker_frame("102110.KS"),
            self._fx_usdkrw,
        )
        if voo_krw is None or kr_idx is None:
            logger.warning(
                "Champion index gate inputs unavailable (VOO / 102110.KS / USDKRW); gate stays NORMAL"
            )
        self.strategy.set_gate_index_series(voo_krw, kr_idx)

    def _pending_hard_stop_tickers(self) -> set:
        return {
            p.ticker
            for p in self._pending_orders
            if p.signal_type == SignalType.SELL
            and p.execution_price is None
            and "HARD_STOP" in (p.reason or "")
        }

    def _enqueue_next_open(self, orders: List[Order]) -> None:
        """
        Queue next-open decisions. Doc §5: if a fill is deferred (no bar), keep the
        order — do not stack duplicates for the same ticker + signal.
        Holiday harden: drop next-open BUY while a HARD_STOP SELL is already pending.
        """
        hard_pending = self._pending_hard_stop_tickers()
        for order in orders:
            if (
                order.signal_type == SignalType.BUY
                and order.execution_price is None
                and order.ticker in hard_pending
            ):
                continue
            self._pending_orders = [
                p
                for p in self._pending_orders
                if not (
                    p.ticker == order.ticker
                    and p.signal_type == order.signal_type
                    and p.execution_price is None
                    and order.execution_price is None
                )
            ]
            self._pending_orders.append(order)
            if (
                order.signal_type == SignalType.SELL
                and order.execution_price is None
                and "HARD_STOP" in (order.reason or "")
            ):
                hard_pending.add(order.ticker)

    def _try_fill_pending(self, execute_date: pd.Timestamp) -> int:
        """
        Attempt open fills for queued orders on ``execute_date``.
        Orders whose market has no bar that day stay pending (holiday deferral).
        Returns number of orders submitted to execute_orders (may still skip inside).
        """
        if not self._pending_orders:
            return 0
        ready: List[Order] = []
        still: List[Order] = []
        for order in self._pending_orders:
            df = self._ticker_frame(order.ticker)
            if has_bar_on(df, execute_date):
                ready.append(order)
            else:
                still.append(order)
        self._pending_orders = still
        if ready:
            self.execute_orders(ready, execute_date)
        return len(ready)

    def run(self):
        # Generate business days (decision calendar). Per-ticker holidays defer fills only.
        dates = pd.date_range(start=self.start_date, end=self.end_date, freq='B')
        fx_usdkrw, fx_jpykrw, fx_hkdkrw = self._resolve_fx()
        self._fx_usdkrw, self._fx_jpykrw, self._fx_hkdkrw = fx_usdkrw, fx_jpykrw, fx_hkdkrw
        self._attach_champion_gate_series()

        for i, date in enumerate(dates):
            if i % 20 == 0:
                logger.info(f"Processing {date.date()}...")
            self.reset_daily_events()

            # 0. Fill orders decided on prior sessions at today's open (before marking T)
            self._try_fill_pending(date)

            if i == len(dates) - 1:
                # Last calendar day: settle opens only, then mark and stop (no new T+1 queue)
                self.record_state(date, self._data_map_asof(date))
                self.write_simulation_state(date)
                if any(self.daily_events.values()):
                    if self.write_snapshots_enabled:
                        self.write_snapshot(date)
                current_equity = self.history[-1]['equity']
                return_pct = (current_equity - self.capital) / self.capital * 100
                logger.info(f"[{date.date()}] Equity: {current_equity:,.0f} KRW | Return: {return_pct:.2f}%")
                break

            # 1. Universe Generation
            if self.fms_provider is not None:
                universe = self.fms_provider.universe(date)
            else:
                universe = self.universe_sim.get_valid_universe(date, self.master_list)
            
            # 2. Data Loading (as-of date — decisions OK on holidays)
            data_map = self._data_map_asof(date, extra=set(universe) | set(self.positions.keys()))
            
            # 3. FMS Calculation
            if self.fms_provider is not None:
                fms_df = self.fms_provider.fms_frame(
                    date,
                    data_map,
                    fx_usdkrw=fx_usdkrw,
                    fx_jpykrw=fx_jpykrw,
                    fx_hkdkrw=fx_hkdkrw,
                )
            else:
                fms_df = FMSCalculator.calculate_fms(
                    data_map,
                    fx_usdkrw=fx_usdkrw,
                    fx_jpykrw=fx_jpykrw,
                    fx_hkdkrw=fx_hkdkrw,
                    params=self.fms_params,
                    formula_id=self.fms_formula_id,
                )
            
            # 4. Strategy Signal Generation
            prev_status = {t: p.status for t, p in self.positions.items()}
            orders = self.strategy.get_orders(
                date,
                self.positions,
                fms_df,
                data_map,
                self.cash,
                fx_usdkrw=fx_usdkrw,
                fx_jpykrw=fx_jpykrw,
                fx_hkdkrw=fx_hkdkrw,
            )
            self._log_status_changes(date, prev_status)
            
            # --- START SEED INJECTION ---
            if i == 0 and self.seed_symbols:
                for sym in self.seed_symbols:
                    orders.append(
                        Order(
                            sym,
                            SignalType.BUY,
                            0,
                            reason="INITIAL_SEED",
                            target_value=float(self.seed_value),
                        )
                    )
                logger.info(
                    f"[{date.date()}] Injected initial seed orders for {self.seed_symbols}"
                )
            # --- END SEED INJECTION ---

            # 4.5 Immediate (intraday stops) vs next-open queue
            immediate_orders = [o for o in orders if o.execution_price is not None]
            next_open_orders = [o for o in orders if o.execution_price is None]

            # Intraday: only tickers with a real bar today
            imm_ready: List[Order] = []
            for o in immediate_orders:
                df = data_map.get(o.ticker)
                if df is None:
                    df = self._ticker_frame(o.ticker)
                if has_bar_on(df, date):
                    imm_ready.append(o)
                else:
                    logger.info(
                        f"Skip intraday {o.reason} for {o.ticker} on {date.date()} (no session bar)"
                    )
            if imm_ready:
                self.execute_orders(imm_ready, date)

            # Queue next-open decisions (fills on a later session with a bar)
            self._enqueue_next_open(next_open_orders)
            # Rescue / force-liq may invalidate deferred holiday orders
            self._reconcile_pending_with_positions()

            for t, p in self.positions.items():
                if p.is_selling and p.newly_liquidating:
                    if t not in self.daily_events["new_liquidating"]:
                        self.daily_events["new_liquidating"].append(t)
                    p.newly_liquidating = False

            # 6. Record Day-T state BEFORE any T+1 open fills
            self.record_state(date, data_map)
            if self.write_state_enabled:
                self.write_simulation_state(date)
            
            if any(self.daily_events.values()):
                if self.write_snapshots_enabled:
                    self.write_snapshot(date)
            
            current_equity = self.history[-1]['equity']
            return_pct = (current_equity - self.capital) / self.capital * 100
            if i % 20 == 0 or i == len(dates) - 2:
                logger.info(f"[{date.date()}] Equity: {current_equity:,.0f} KRW | Return: {return_pct:.2f}%")

    def _log_status_changes(
        self,
        date: pd.Timestamp,
        prev_status: Dict[str, PositionStatus],
    ) -> None:
        """Log IN->OUT (liquidation_start) and OUT->IN (readmit / legacy rescue)."""
        from src.logic.strategy import TRANSITION_READMIT

        for t, p in self.positions.items():
            before = prev_status.get(t)
            if before is None or before == p.status:
                continue
            if p.is_selling:
                self.status_events.append({
                    "date": date,
                    "ticker": t,
                    "event": "liquidation_start",
                    "reason": p.liquidation_reason or None,
                    "shares": p.shares,
                    "slot": p.slot.value,
                    "action": p.action.value,
                })
                logger.info(
                    f"[{date.date()}] Liquidation started for {t}: {p.shares} shares, "
                    f"reason={p.liquidation_reason or 'n/a'}"
                )
            elif p.is_in:
                is_readmit = p.transition_tag == TRANSITION_READMIT
                event = "readmit" if is_readmit else "rescue"
                self.status_events.append({
                    "date": date,
                    "ticker": t,
                    "event": event,
                    "reason": None,
                    "shares": p.shares,
                    "slot": p.slot.value,
                    "action": p.action.value,
                })
                if is_readmit:
                    logger.info(
                        f"[{date.date()}] Readmit {t} to IN/BUY (Top20): "
                        f"{p.shares} shares"
                    )
                else:
                    logger.info(
                        f"[{date.date()}] Rescued {t} back to IN (FMS recovered): "
                        f"{p.shares} shares"
                    )
            p.transition_tag = ""

    def _data_map_asof(self, date: pd.Timestamp, extra: Optional[set] = None) -> Dict[str, pd.DataFrame]:
        tickers = set(self.positions.keys())
        if extra:
            tickers |= set(extra)
        data_map: Dict[str, pd.DataFrame] = {}
        for t in tickers:
            df = self._ticker_frame(t)
            if df is not None:
                df_slice = df[df.index <= date]
                if not df_slice.empty:
                    data_map[t] = df_slice
        return data_map

    def _reconcile_pending_with_positions(self) -> None:
        """
        Doc §3 Rescue / §5: drop stale next-open orders that conflict with status.
        - Pending SELL while ACCUMULATING (rescued) → cancel
        - Pending BUY while LIQUIDATING → cancel
        """
        kept: List[Order] = []
        for order in self._pending_orders:
            if order.execution_price is not None:
                kept.append(order)
                continue
            p = self.positions.get(order.ticker)
            if order.signal_type == SignalType.SELL:
                # Deferred HARD_STOP / TRAILING stays ACCUMULATING until next-open fill.
                reason = order.reason or ""
                if "HARD_STOP" in reason or "TRAILING_STOP" in reason:
                    if p is None:
                        continue
                    kept.append(order)
                    continue
                if p is None or not p.is_selling:
                    continue
                kept.append(order)
            elif order.signal_type == SignalType.BUY:
                if p is not None and p.is_selling:
                    continue
                kept.append(order)
            else:
                kept.append(order)
        self._pending_orders = kept

    def _notify_trailing_fill(
        self,
        ticker: str,
        fill_date: pd.Timestamp,
        fill_price: float,
    ) -> None:
        """Call the strategy fill hook after a trailing sell and the HWM reset."""
        hook = getattr(self.strategy, "on_trailing_fill", None)
        if not callable(hook):
            return
        shares_left = 0
        held = self.positions.get(ticker)
        if held is not None:
            shares_left = int(held.shares)
        trigger_hwm = None
        pending = getattr(self.strategy, "pending_trail_hwm", None)
        if callable(pending):
            trigger_hwm = pending(ticker)
        hook(
            ticker,
            pd.Timestamp(fill_date),
            float(fill_price),
            shares_left,
            trigger_hwm=trigger_hwm,
        )

    def execute_orders(self, orders: List[Order], execute_date: pd.Timestamp):
        # SELL before BUY; among BUYs higher FMS priority first (doc cash shortage).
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
                    logger.warning(
                        f"[{execute_date.date()}] No price for {order.ticker}, skipping execution"
                    )
                    continue
                # Exact session row (normalized match)
                idx = pd.DatetimeIndex(df.index).normalize()
                target = pd.Timestamp(execute_date).normalize()
                rows = df.loc[idx == target]
                price = float(rows.iloc[0]["Open"])
            
            if np.isnan(price) or price <= 0:
                 continue
            if not fx_series_ready_for_ticker(
                order.ticker, self._fx_usdkrw, self._fx_jpykrw, self._fx_hkdkrw
            ):
                logger.warning(
                    f"FX series not loaded for {order.ticker} on {execute_date.date()}, "
                    "skip fill (refuse 1:1 fallback)"
                )
                continue
            if np.isnan(fx) or fx <= 0:
                logger.warning(
                    f"Missing/invalid FX for {order.ticker} on {execute_date.date()}, skip fill"
                )
                continue

            price_krw = price * fx

            # Handle Value-based Orders (target_value is KRW)
            if order.target_value is not None:
                # Zero/negative budget must not buy (guards +90k 1-share fallback).
                if order.signal_type == SignalType.BUY and order.target_value <= 0:
                    continue
                qty = int(order.target_value / price_krw) if price_krw > 0 else 0
                if qty == 0 and order.signal_type == SignalType.BUY:
                    max_buy_price_krw = order.target_value + 90_000.0
                    if price_krw <= max_buy_price_krw:
                        qty = 1
                    else:
                        qty = 0
                elif qty == 0 and order.signal_type == SignalType.SELL:
                    # Small-lot liquidation progress when 1 share ≥ target_value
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
                    
                    # Lots store listing-currency prices (stops compare to local OHLC)
                    p.lots.append(BuyLot(execute_date, price, order.quantity))

                    p.shares += order.quantity
                    p.total_invested += order.quantity * price
                    
                    if p.shares > 0:
                        p.avg_price = p.total_invested / p.shares
                    
                    self.daily_events["new_buys"].append({
                        "ticker": order.ticker,
                        "amount": cost_krw
                    })
                    self.fills.append({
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
                    })
                    logger.info(
                        f"[{execute_date.date()}] Bought {order.ticker}: "
                        f"{order.quantity} @ {price:.2f} ({cost_krw:,.0f} KRW), "
                        f"{p.shares} held. reason={order.reason or 'ACCUM'}"
                    )
                    
                else:
                    logger.warning(
                        f"[{execute_date.date()}] Insufficient cash to buy {order.ticker}"
                    )
            
            elif order.signal_type == SignalType.SELL:
                if order.ticker not in self.positions: continue
                p = self.positions[order.ticker]
                
                qty = min(order.quantity, p.shares)
                proceeds_krw = qty * price_krw
                self.fills.append({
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
                })
                
                self.cash += proceeds_krw
                p.shares -= qty
                
                shares_to_remove = qty
                while shares_to_remove > 0 and p.lots:
                    first_lot = p.lots[0]
                    if first_lot.shares <= shares_to_remove:
                        shares_to_remove -= first_lot.shares
                        p.lots.pop(0)
                    else:
                        first_lot.shares -= shares_to_remove
                        shares_to_remove = 0
                
                if p.shares > 0 and p.lots:
                    p.total_invested = sum(lot.shares * lot.price for lot in p.lots)
                    p.avg_price = p.total_invested / p.shares
                else:
                    p.total_invested = 0.0
                    p.avg_price = 0.0
                    if p.shares > 0 and not p.lots:
                        p.lots = [] 
                
                if "HARD_STOP" in order.reason:
                    self.daily_events["hard_stops"].append(order.ticker)
                    logger.info(
                        f"[{execute_date.date()}] Executed Hard Stop for {order.ticker}: "
                        f"sold {qty} @ {price:.2f}, {p.shares} left."
                    )
                
                if "TRAILING_STOP" in order.reason:
                    self.daily_events["trailing_stops"].append({
                        "ticker": order.ticker,
                        "price": price
                    })
                    if p.shares == 0:
                        logger.info(
                            f"[{execute_date.date()}] Executed Trailing Stop Exit for {order.ticker}: "
                            f"sold {qty} @ {price:.2f}, 0 left (position closed)."
                        )

                if "HARD_STOP" not in order.reason and "TRAILING_STOP" not in order.reason:
                    closed_note = " (position closed)" if p.shares == 0 else ""
                    logger.info(
                        f"[{execute_date.date()}] Executed Liquidation Sell for {order.ticker}: "
                        f"sold {qty} @ {price:.2f}, {p.shares} left{closed_note}. "
                        f"reason={p.liquidation_reason or order.reason or 'n/a'}"
                    )

                if p.shares == 0:
                     del self.positions[order.ticker]
                else:
                    if "TRAILING_STOP_HALF" in order.reason:
                        new_watermark = getattr(order, 'reference_3d_median', price)
                        if new_watermark is None: new_watermark = price
                        p.highest_3d_median = new_watermark
                        logger.info(
                            f"[{execute_date.date()}] Executed Trailing Stop Half for {order.ticker}: "
                            f"sold {qty} @ {price:.2f}, {p.shares} left. "
                            f"Remainder Avg: {p.avg_price:.2f}, High Watermark Reset to: {p.highest_3d_median:.2f}"
                        )

                if "TRAILING_STOP" in (order.reason or ""):
                    self._notify_trailing_fill(order.ticker, execute_date, price)

    def record_state(self, date, data_map):
        equity = self.cash
        holdings_list = []
        
        for t, p in self.positions.items():
            curr_price = 0.0
            if t in data_map and not data_map[t].empty:
                curr_price = float(data_map[t]['Close'].iloc[-1])
            else:
                df = self._ticker_frame(t)
                if df is not None and not df[df.index <= date].empty:
                    curr_price = float(df[df.index <= date]['Close'].iloc[-1])
            
            if curr_price <= 0 and p.shares > 0:
                curr_price = p.avg_price

            fx = fx_rate_to_krw(
                t, date, self._fx_usdkrw, self._fx_jpykrw, self._fx_hkdkrw
            )
            invested_krw = p.shares * curr_price * fx
            equity += invested_krw
            
            holdings_list.append({
                "ticker": t,
                "shares": p.shares,
                "avg_price": p.avg_price,
                "current_price": curr_price,
                "fx_to_krw": fx,
                "status": p.status.name,
                "slot": p.slot.value,
                "action": p.action.value,
                "invested": invested_krw
            })
            
        holdings_list.sort(key=lambda x: x['invested'], reverse=True)

        self.history.append({
            'date': date,
            'cash': self.cash,
            'equity': equity,
            'positions': len(self.positions),
            'holdings': holdings_list,
            'events': self.daily_events.copy(),
            **self._fms_meta,
            'run_mode': self.run_meta.get("run_mode", RUN_MODE_UNSPECIFIED),
            'run_applied_start': self.start_date.strftime('%Y-%m-%d'),
            'run_applied_end': self.end_date.strftime('%Y-%m-%d'),
        })
        
        if self.benchmark_data is not None and not self.benchmark_data.empty:
            try:
                idx = self.benchmark_data.index.get_indexer([date], method='ffill')[0]
                if idx != -1:
                    voo_price = self.benchmark_data.iloc[idx]['Close']
                    self.history[-1]['benchmark_price'] = float(voo_price)
            except Exception:
                pass

    def write_simulation_state(self, current_date):
        """Serialize history to JSON for dashboard"""
        def default_serializer(obj):
            if isinstance(obj, (pd.Timestamp, pd.DatetimeIndex)):
                return obj.strftime('%Y-%m-%d')
            return str(obj)

        state = {
            "metadata": {
                "start_date": self.start_date.strftime('%Y-%m-%d'),
                "end_date": self.end_date.strftime('%Y-%m-%d'),
                "initial_capital": self.initial_capital,
                "simulation_id": self.simulation_id,
                "run_id": self.run_id,
                **self._fms_meta,
                "run_mode": self.run_meta.get("run_mode", RUN_MODE_UNSPECIFIED),
                "run_period": self.run_meta.get("run_period"),
            },
            "current_date": current_date.strftime('%Y-%m-%d'),
            "history": self.history
        }
        
        try:
            with open(self.state_file, 'w', encoding='utf-8') as f:
                json.dump(state, f, default=default_serializer, indent=2)
        except Exception as e:
            logger.error(f"Failed to write simulation state: {e}")

    def write_snapshot(self, date):
        """Write a snapshot of the current state for event analysis."""
        specific_snap_dir = os.path.join(self.snapshot_dir, self.simulation_id, f"run_{self.run_id}")
        os.makedirs(specific_snap_dir, exist_ok=True)
        
        snapshot_file = os.path.join(specific_snap_dir, f"snapshot_{date.strftime('%Y-%m-%d')}.json")
        
        data = self.history[-1].copy()
        
        def default_serializer(obj):
            if isinstance(obj, (pd.Timestamp, pd.DatetimeIndex)):
                return obj.strftime('%Y-%m-%d')
            return str(obj)
            
        try:
            with open(snapshot_file, 'w', encoding='utf-8') as f:
                json.dump(data, f, default=default_serializer, indent=2)
        except Exception as e:
            logger.error(f"Failed to write snapshot: {e}")
