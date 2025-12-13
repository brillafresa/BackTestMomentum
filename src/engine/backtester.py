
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
            
            # 5. Execution (Next Day Open)
            self.execute_orders(orders, next_date)
            
            # 6. Recording
            self.record_state(date, data_map)
            
            # Daily Log
            current_equity = self.history[-1]['equity']
            return_pct = (current_equity - self.capital) / self.capital * 100
            logger.info(f"[{date.date()}] Equity: {current_equity:,.0f} KRW | Return: {return_pct:.2f}%")

    def execute_orders(self, orders: List[Order], execute_date: pd.Timestamp):
        for order in orders:
            # Get Open Price of execute_date
            df = self.storage.load_data(order.ticker)
            if df is None or execute_date not in df.index:
                logger.warning(f"No price for {order.ticker} on {execute_date}, skipping execution")
                continue
                
            open_price = df.loc[execute_date, 'Open']
            if np.isnan(open_price) or open_price <= 0:
                continue

            # Handle Value-based Orders
            if order.quantity == -1: # Buy 100k Value
                qty = int(100_000 / open_price)
                if qty == 0: continue
                order.quantity = qty
            
            if order.quantity == -2: # Sell 200k Value
                qty = int(200_000 / open_price)
                if qty == 0: continue # or sell minimum 1? Prompt says "Sell 200k worth".
                order.quantity = qty

            cost = order.quantity * open_price
            
            if order.signal_type == SignalType.BUY:
                if self.cash >= cost:
                    self.cash -= cost
                    
                    if order.ticker not in self.positions:
                        self.positions[order.ticker] = Position(order.ticker)
                    
                    p = self.positions[order.ticker]
                    
                    # Avg Price Update: (Old_Total + New_Cost) / Total_Shares
                    current_val = p.shares * p.avg_price # roughly invested amount basis
                    # Actually we should track "total_invested" correctly?
                    # "Avg Buy Price" = Total Capital Invested / Total Shares
                    # If we sold some, Avg Buy Price doesn't change usually, but Realized PnL is booked.
                    # Unless "Reset Rule" applies.
                    
                    # Update shares
                    p.shares += order.quantity
                    p.total_invested += cost
                    
                    if p.shares > 0:
                        p.avg_price = p.total_invested / p.shares
                    
                    # Reset Rule implies new position tracking?
                    # If we buy more, highest_close tracking continues? 
                    # "Reset Rule" is for Trailing Stop partial sell.
                    # Standard accumulation: Avg Price adjusts.
                    
                else:
                    logger.warning(f"Insufficient cash to buy {order.ticker}")

            elif order.signal_type == SignalType.SELL:
                # Cap qty at held shares
                if order.ticker not in self.positions: continue
                p = self.positions[order.ticker]
                
                qty = min(order.quantity, p.shares)
                proceeds = qty * open_price
                
                self.cash += proceeds
                p.shares -= qty
                
                # Update total invested? 
                # FIFO or Avg Cost? Usually Avg Cost.
                # Reduced invested amount proportional to shares sold
                # p.total_invested = p.shares * p.avg_price 
                # (Since avg_price stays same on sell, total_invested drops)
                p.total_invested = p.shares * p.avg_price
                
                if p.shares == 0:
                    del self.positions[order.ticker]
                else:
                    if order.reason == "TRAILING_STOP_HALF":
                        # Reset Rule:
                        # 1. Avg Buy Price = Current Market Price (Execution Price)
                        p.avg_price = open_price
                        # 2. Reset total invested based on new basis
                        p.total_invested = p.shares * open_price
                        # 3. Reset Highest Close tracking
                        # Start tracking from this new "entry"
                        p.highest_close = open_price 
                        logger.info(f"Executed Trailing Stop Half for {order.ticker}. Reset position @ {open_price}")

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

