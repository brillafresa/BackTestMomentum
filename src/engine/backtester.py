
import pandas as pd
import numpy as np
from datetime import timedelta
from typing import List, Dict, Optional
import logging

from src.logic.universe import UniverseSimulator
from src.logic.analysis import FMSCalculator
from src.logic.strategy import StrategyEngine, Position, Order, SignalType, PositionStatus
from src.data.storage import StorageManager

logger = logging.getLogger(__name__)

class Backtester:
    def __init__(self, 
                 start_date: pd.Timestamp, 
                 end_date: pd.Timestamp, 
                 initial_capital: float = 100_000_000,
                 storage: StorageManager = None):
        self.start_date = start_date
        self.end_date = end_date
        self.capital = initial_capital
        self.cash = initial_capital
        self.positions: Dict[str, Position] = {} # ticker -> Position
        self.storage = storage
        self.universe_sim = UniverseSimulator(storage)
        self.strategy = StrategyEngine()
        self.history: List[Dict] = []
        
        # Loader for master symbol list (lazy load or pass in?)
        # We assume caller provides the master list or we load it.
        self.master_list = [] 

    def set_master_list(self, symbols: List[str]):
        self.master_list = symbols

    def run(self):
        # Generate business days
        dates = pd.date_range(start=self.start_date, end=self.end_date, freq='B')
        
        for i, date in enumerate(dates):
            if i == len(dates) - 1:
                break # Cannot execute next day open for last day
            
            next_date = dates[i+1]
            logger.info(f"Processing {date.date()}...")
            
            # 1. Universe Generation
            universe = self.universe_sim.get_valid_universe(date, self.master_list)
            
            # 2. Data Loading (Batch)
            # We need data for Universe + Current Holdings
            # optimizing: valid universe is subset of master list.
            relevant_tickers = set(universe) | set(self.positions.keys())
            
            data_map = {}
            for t in relevant_tickers:
                # Load whole history then slice? Expensive.
                # Assuming StorageManager loads efficiently or we cache.
                # Ideally we pass 'date' to loader to slice efficiently.
                # for prototype, load all.
                df = self.storage.load_data(t)
                if df is not None:
                     # Slice: data UP TO date (Close of 'date' is known)
                     df_slice = df[df.index <= date]
                     if not df_slice.empty:
                        data_map[t] = df_slice
            
            # 3. FMS Calculation
            # Calculate FMS for Universe + Holdings to ensure we capture disqualifications for held stocks
            # data_map already contains Universe + Holdings
            universe_map = data_map 
            fms_df = FMSCalculator.calculate_fms(universe_map)
            
            # 4. Strategy Signal Generation
            orders = self.strategy.get_orders(date, self.positions, fms_df, data_map, self.cash)
            
            # 4.5 Separate Immediate (Intraday) vs Next Day Orders
            immediate_orders = [o for o in orders if o.execution_price is not None]
            next_day_orders = [o for o in orders if o.execution_price is None]
            
            # Execute Intraday Orders NOW (at 'date' with specific price)
            if immediate_orders:
                self.execute_orders(immediate_orders, date)

            # 5. Execution (Next Day Open)
            self.execute_orders(next_day_orders, next_date)
            
            # 6. Recording
            self.record_state(date, data_map)
            
            # Daily Log
            current_equity = self.history[-1]['equity']
            return_pct = (current_equity - self.capital) / self.capital * 100
            logger.info(f"[{date.date()}] Equity: {current_equity:,.0f} KRW | Return: {return_pct:.2f}%")

    def execute_orders(self, orders: List[Order], execute_date: pd.Timestamp):
        for order in orders:
            # 1. Price Determination
            price = 0.0
            
            if order.execution_price is not None:
                # Intraday Execution (Price is already set)
                price = order.execution_price
            else:
                # Next Day Execution (Open Price)
                df = self.storage.load_data(order.ticker)
                if df is None or execute_date not in df.index:
                    logger.warning(f"No price for {order.ticker} on {execute_date}, skipping execution")
                    continue
                price = df.loc[execute_date, 'Open']
            
            if np.isnan(price) or price <= 0:
                 continue

            # Handle Value-based Orders using determined price
            if order.quantity == -1: # Buy 100k Value
                qty = int(100_000 / price)
                if qty == 0: continue
                order.quantity = qty
            
            if order.quantity == -2: # Sell 200k Value
                qty = int(200_000 / price)
                if qty == 0: continue 
                order.quantity = qty

            cost = order.quantity * price
            
            if order.signal_type == SignalType.BUY:
                if self.cash >= cost:
                    self.cash -= cost
                    
                    if order.ticker not in self.positions:
                        self.positions[order.ticker] = Position(order.ticker)
                    
                    p = self.positions[order.ticker]
                    
                    # Avg Price Update: (Old_Total + New_Cost) / Total_Shares
                    # Update shares
                    p.shares += order.quantity
                    p.total_invested += cost
                    
                    if p.shares > 0:
                        p.avg_price = p.total_invested / p.shares
                    
                else:
                    logger.warning(f"Insufficient cash to buy {order.ticker}")
            
            elif order.signal_type == SignalType.SELL:
                # Cap qty at held shares
                if order.ticker not in self.positions: continue
                p = self.positions[order.ticker]
                
                qty = min(order.quantity, p.shares)
                proceeds = qty * price # proceeds based on execution price
                
                self.cash += proceeds
                p.shares -= qty
                
                # Reduce total invested proportional to shares sold
                # p.total_invested = p.shares * p.avg_price 
                # (Since avg_price stays same on sell, total_invested drops)
                p.total_invested = p.shares * p.avg_price
                
                if p.shares == 0:
                     del self.positions[order.ticker]
                else:
                    # Special Logic: Trailing Stop Half Sell -> Reset Avg Price
                    # Check for TRAILING_STOP_HALF or TRAILING_STOP_HALF_m (intraday)
                    if "TRAILING_STOP_HALF" in order.reason:
                        # Reset Rule:
                        # 1. Avg Buy Price = Current Market Price (Execution Price)
                        p.avg_price = price
                        # 2. Reset total invested based on new basis
                        p.total_invested = p.shares * price
                        # 3. Reset Highest Close tracking
                        # Start tracking from this new "entry"
                        p.highest_close = price 
                        logger.info(f"Executed Trailing Stop Half for {order.ticker}. Reset position @ {price}")

    def record_state(self, date, data_map):
        equity = self.cash
        for t, p in self.positions.items():
            if t in data_map:
                curr_price = data_map[t]['Close'].iloc[-1]
                equity += p.shares * curr_price
        
        self.history.append({
            'date': date,
            'cash': self.cash,
            'equity': equity,
            'positions': len(self.positions)
        })
