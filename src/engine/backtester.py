
import pandas as pd
import numpy as np
from typing import List, Dict, Optional
import logging
import json
import os

from src.logic.universe import UniverseSimulator
from src.logic.analysis import FMSCalculator
from src.logic.strategy import StrategyEngine, Position, Order, SignalType, PositionStatus
from src.data.storage import StorageManager
from src.data.fx_loader import load_fx_for_fms

logger = logging.getLogger(__name__)

class Backtester:
    def __init__(self, 
                 start_date: pd.Timestamp, 
                 end_date: pd.Timestamp, 
                 initial_capital: float = 300_000_000,
                 storage: StorageManager = None,
                 benchmark_data: pd.DataFrame = None,
                 simulation_id: str = "default",
                 run_id: int = 1):
        
        self.start_date = start_date
        self.end_date = end_date
        self.current_date = start_date
        self.initial_capital = initial_capital
        self.capital = initial_capital # Used for return calc
        self.cash = initial_capital
        self.storage = storage
        self.benchmark_data = benchmark_data
        
        self.simulation_id = simulation_id
        self.run_id = run_id
        
        self.positions: Dict[str, Position] = {}
        self.history = []
        
        # Logic Components
        self.universe_sim = UniverseSimulator(storage)
        self.strategy = StrategyEngine()
        
        # Loader for master symbol list
        self.master_list = [] 
        
        # Dashboard Support
        self.log_dir = "logs"
        self.snapshot_dir = os.path.join(self.log_dir, "snapshots")
        
        os.makedirs(self.log_dir, exist_ok=True)
        # Snapshot dir creation deferred to write_snapshot for dynamic paths?
        # Or created here? 
        # But we want specific subfolders.
        # Let's just ensure base exists here.
        os.makedirs(self.snapshot_dir, exist_ok=True)
        self.state_file = os.path.join(self.log_dir, "simulation_state.json")
        self.daily_events = {
            "new_buys": [],         # List of {ticker, amount}
            "new_liquidating": [],  # List of ticker
            "hard_stops": [],       # List of ticker
            "trailing_stops": []    # List of {ticker, return_pct}
        }

    def set_master_list(self, symbols: List[str]):
        self.master_list = symbols

    def reset_daily_events(self):
        self.daily_events = {
            "new_buys": [],
            "new_liquidating": [],
            "hard_stops": [],
            "trailing_stops": []
        }

    def run(self):
        # Generate business days
        dates = pd.date_range(start=self.start_date, end=self.end_date, freq='B')
        fx_usdkrw, fx_jpykrw = load_fx_for_fms()

        for i, date in enumerate(dates):
            if i == len(dates) - 1:
                break 
            
            next_date = dates[i+1]
            logger.info(f"Processing {date.date()}...")
            
            # Reset daily log
            self.reset_daily_events()

            # 1. Universe Generation
            universe = self.universe_sim.get_valid_universe(date, self.master_list)
            
            # 2. Data Loading
            relevant_tickers = set(universe) | set(self.positions.keys())
            data_map = {}
            for t in relevant_tickers:
                df = self.storage.load_data(t)
                if df is not None:
                     df_slice = df[df.index <= date]
                     if not df_slice.empty:
                        data_map[t] = df_slice
            
            # 3. FMS Calculation
            universe_map = data_map 
            ref_watchlist = {
                t for t, p in self.positions.items()
                if p.status == PositionStatus.ACCUMULATING
            }
            fms_df = FMSCalculator.calculate_fms(
                universe_map,
                fx_usdkrw=fx_usdkrw,
                fx_jpykrw=fx_jpykrw,
                reference_tickers=ref_watchlist,
            )
            
            # 4. Strategy Signal Generation
            orders = self.strategy.get_orders(date, self.positions, fms_df, data_map, self.cash)
            
            # --- START SEED INJECTION ---
            if i == 0:
                seed_symbols = ["VOO", "QQQ", "IAU", "102110.KS"]
                for sym in seed_symbols:
                    orders.append(Order(sym, SignalType.BUY, 0, reason="INITIAL_SEED", target_value=10_000_000.0))
                logger.info(f"Injected initial seed orders for {seed_symbols}")
            # --- END SEED INJECTION ---

            # 4.5 Separate Immediate (Intraday) vs Next Day Orders
            immediate_orders = [o for o in orders if o.execution_price is not None]
            next_day_orders = [o for o in orders if o.execution_price is None]
            
            # Execute Intraday Orders NOW (at 'date')
            if immediate_orders:
                self.execute_orders(immediate_orders, date) # Executed on 'date'

            # 5. Execution (Next Day Open) - For next morning
            self.execute_orders(next_day_orders, next_date) # Executed on 'next_date'
            
            # Detect State Changes (Accumulating -> Liquidating)
            # StrategyEngine changes status in-place during get_orders.
            # We can scan positions to see who is Liquidating newly? 
            # Difficult to track "newly" unless we compare with previous state.
            # Simplified: Use StrategyEngine logic to infer? 
            # Or track status changes via a wrapper?
            # For now, let's just log current Liquidating list in record_state.
            # Or reliance on StrategyEngine is tricky.
            # Strategy changed status. We can check p.liquidation_days_passed == 0 for new?
            for t, p in self.positions.items():
                if p.status == PositionStatus.LIQUIDATING and p.liquidation_days_passed == 0:
                     if t not in self.daily_events["new_liquidating"]:
                         self.daily_events["new_liquidating"].append(t)

            # 6. Recording & JSON Stream
            self.record_state(date, data_map)
            self.write_simulation_state(date)
            
            # 7. Snapshot (If events occurred)
            if any(self.daily_events.values()):
                self.write_snapshot(date)
            
            # Daily Log to Console
            current_equity = self.history[-1]['equity']
            return_pct = (current_equity - self.capital) / self.capital * 100
            logger.info(f"[{date.date()}] Equity: {current_equity:,.0f} KRW | Return: {return_pct:.2f}%")

    def execute_orders(self, orders: List[Order], execute_date: pd.Timestamp):
        # Guarantee that SELL orders are executed before BUY orders to free up cash
        sorted_orders = sorted(orders, key=lambda o: 0 if o.signal_type == SignalType.SELL else 1)
        for order in sorted_orders:
            # 1. Price Determination
            price = 0.0
            
            if order.execution_price is not None:
                price = order.execution_price
            else:
                df = self.storage.load_data(order.ticker)
                if df is None or execute_date not in df.index:
                    logger.warning(f"No price for {order.ticker} on {execute_date}, skipping execution")
                    continue
                price = df.loc[execute_date, 'Open']
            
            if np.isnan(price) or price <= 0:
                 continue

            # Handle Value-based Orders
            if order.target_value is not None:
                qty = int(order.target_value / price)
                if qty == 0 and order.signal_type == SignalType.BUY:
                    # Target value represents the budget tier (100k, 200k, 300k, etc.)
                    max_buy_price = order.target_value + 90_000.0
                    if price <= max_buy_price:
                        qty = 1
                    else:
                        qty = 0 # Exceeds budget cap + 90k, do not force 1 share
                elif qty == 0 and order.signal_type == SignalType.SELL:
                    continue # Ignore sells that evaluate to 0 shares due to small amounts
                order.quantity = qty

            if order.quantity == 0:
                continue

            cost = order.quantity * price
            
            if order.signal_type == SignalType.BUY:
                if self.cash >= cost:
                    self.cash -= cost
                    
                    if order.ticker not in self.positions:
                        self.positions[order.ticker] = Position(order.ticker)
                    
                    p = self.positions[order.ticker]
                    
                    # FIFO: Add new lot
                    # Note: Import BuyLot in backtester if needed, or just use strategy.BuyLot if exported
                    # Given strategy.py defines BuyLot, we need to ensure it's available.
                    # Assuming Position.lots is initialized.
                    from src.logic.strategy import BuyLot
                    p.lots.append(BuyLot(execute_date, price, order.quantity))

                    p.shares += order.quantity
                    p.total_invested += cost
                    
                    # Recalculate Avg Price from Lots (Weighted Avg)
                    # Or simple cumulative: (old_total + new_cost) / new_shares
                    if p.shares > 0:
                        p.avg_price = p.total_invested / p.shares
                    
                    # Log Event
                    self.daily_events["new_buys"].append({
                        "ticker": order.ticker,
                        "amount": cost
                    })
                    
                else:
                    logger.warning(f"Insufficient cash to buy {order.ticker}")
            
            elif order.signal_type == SignalType.SELL:
                if order.ticker not in self.positions: continue
                p = self.positions[order.ticker]
                
                qty = min(order.quantity, p.shares)
                proceeds = qty * price 
                
                self.cash += proceeds
                p.shares -= qty
                
                # FIFO Logic: Consume Lots
                shares_to_remove = qty
                while shares_to_remove > 0 and p.lots:
                    first_lot = p.lots[0]
                    if first_lot.shares <= shares_to_remove:
                        # Consume entire lot
                        shares_to_remove -= first_lot.shares
                        p.lots.pop(0)
                        # We don't track realized PnL per lot here yet, but could.
                    else:
                        # Partial lot
                        first_lot.shares -= shares_to_remove
                        shares_to_remove = 0
                
                # Recalculate State from Remaining Lots
                if p.shares > 0 and p.lots:
                    p.total_invested = sum(lot.shares * lot.price for lot in p.lots)
                    p.avg_price = p.total_invested / p.shares
                else:
                    # Logic safety if float precision issues or empty
                    p.total_invested = 0.0
                    p.avg_price = 0.0
                    if p.shares > 0 and not p.lots:
                        # Should not happen if logic is correct
                        p.lots = [] 
                
                # Log Event
                if "HARD_STOP" in order.reason:
                    self.daily_events["hard_stops"].append(order.ticker)
                
                if "TRAILING_STOP" in order.reason:
                    self.daily_events["trailing_stops"].append({
                        "ticker": order.ticker,
                        "price": price
                    })

                if p.shares == 0:
                     del self.positions[order.ticker]
                else:
                    if "TRAILING_STOP_HALF" in order.reason:
                        # User Request: DO NOT RESET AVG PRICE. 
                        # We already updated avg_price via FIFO above.
                        # However, we DO reset highest_5d_ma to current price 
                        # to essentially "reset" the trailing stop base 
                        # (otherwise it might trigger again immediately if price < old_highest * 0.9).
                        # Or should we keep highest_5d_ma?
                        # Standard Trailing Stop: If hit, usually closes FULL.
                        # Partial Trailing Stop: Often resets the "Trailing" watermark for the remainder.
                        # Let's reset the watermark to current price.
                        new_watermark = getattr(order, 'reference_5d_ma', price)
                        if new_watermark is None: new_watermark = price
                        p.highest_5d_ma = new_watermark
                        logger.info(f"Executed Trailing Stop Half for {order.ticker}. Remainder Avg: {p.avg_price:.2f}, High Watermark Reset to: {p.highest_5d_ma:.2f}")

    def record_state(self, date, data_map):
        equity = self.cash
        holdings_list = []
        
        for t, p in self.positions.items():
            curr_price = 0
            if t in data_map:
                curr_price = data_map[t]['Close'].iloc[-1]
            else:
                df = self.storage.load_data(t)
                if df is not None and not df[df.index <= date].empty:
                    curr_price = df[df.index <= date]['Close'].iloc[-1]
            
            if curr_price <= 0 and p.shares > 0:
                curr_price = p.avg_price
                
            equity += p.shares * curr_price
            
            holdings_list.append({
                "ticker": t,
                "shares": p.shares,
                "avg_price": p.avg_price,
                "current_price": curr_price,
                "status": p.status.name,
                "invested": p.shares * curr_price
            })
            
        # Sort holdings by invested amount desc
        holdings_list.sort(key=lambda x: x['invested'], reverse=True)

        self.history.append({
            'date': date,
            'cash': self.cash,
            'equity': equity,
            'positions': len(self.positions),
            'holdings': holdings_list,
            'events': self.daily_events.copy()
        })
        
        # Add Benchmark Price
        if self.benchmark_data is not None and not self.benchmark_data.empty:
            # Find price at or before date
            try:
                # Use asof or simple loc if guaranteed index
                # Assuming benchmark_data index is datetime
                # Use searchsorted/get_indexer for safety or reindex prior
                # Simple approach: loc with nearest logic (method='ffill') doesn't work on single loc
                # Use asof logic manually:
                idx = self.benchmark_data.index.get_indexer([date], method='ffill')[0]
                if idx != -1:
                    voo_price = self.benchmark_data.iloc[idx]['Close'] # Assuming Close exists
                    self.history[-1]['benchmark_price'] = float(voo_price)
            except Exception as e:
                pass

    def write_simulation_state(self, current_date):
        """Serialize history to JSON for dashboard"""
        # Convert Timestamps to str
        def default_serializer(obj):
            if isinstance(obj, (pd.Timestamp, pd.DatetimeIndex)):
                return obj.strftime('%Y-%m-%d')
            return str(obj)

        state = {
            "metadata": {
                "start_date": self.start_date.strftime('%Y-%m-%d'),
                "end_date": self.end_date.strftime('%Y-%m-%d'),
                "initial_capital": self.initial_capital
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
        # Use nested directory: snapshots/sim_id/run_id/
        specific_snap_dir = os.path.join(self.snapshot_dir, self.simulation_id, f"run_{self.run_id}")
        os.makedirs(specific_snap_dir, exist_ok=True)
        
        snapshot_file = os.path.join(specific_snap_dir, f"snapshot_{date.strftime('%Y-%m-%d')}.json")
        
        # We can dump the last history item + maybe extra FMS info?
        # For now, just dumping the history record is sufficient as it contains 'events' and 'holdings'
        data = self.history[-1].copy()
        
        # Serialize
        def default_serializer(obj):
            if isinstance(obj, (pd.Timestamp, pd.DatetimeIndex)):
                return obj.strftime('%Y-%m-%d')
            return str(obj)
            
        try:
            with open(snapshot_file, 'w', encoding='utf-8') as f:
                json.dump(data, f, default=default_serializer, indent=2)
        except Exception as e:
            logger.error(f"Failed to write snapshot: {e}")
