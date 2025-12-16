
import pandas as pd
import numpy as np
from typing import List, Dict, Optional, Tuple
from enum import Enum
from dataclasses import dataclass, field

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
    total_invested: float = 0.0 # KRW
    highest_close: float = 0.0  # For trailing stop
    status: PositionStatus = PositionStatus.ACCUMULATING
    
    # FIFO Tracking
    lots: List[BuyLot] = field(default_factory=list)
    
    # liquidation specific
    liquidation_start_total_val: float = 0.0
    liquidation_start_shares: int = 0
    liquidation_days_passed: int = 0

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
    execution_price: Optional[float] = None # If set, execute immediately at this price (Intraday Stop)

class StrategyEngine:
    def __init__(self, daily_buy_amount: float = 100000.0, max_positions: int = 20):
        self.daily_buy_amount = daily_buy_amount
        self.max_positions = max_positions
    
    def calculate_ema(self, prices: pd.Series, span: int) -> float:
        if len(prices) < span:
            return np.nan
        return prices.ewm(span=span, adjust=False).mean().iloc[-1]

    def get_orders(self, 
                   date: pd.Timestamp, 
                   positions: Dict[str, Position], 
                   universe_fms: pd.DataFrame, 
                   data_map: Dict[str, pd.DataFrame], 
                   cash_balance: float
                   ) -> List[Order]:
        
        orders: List[Order] = []
        
        # 1. Update Position Stats & Check Stops (Risk Management)
        # Stops apply to ALL holdings. Priority over other rules.
        
        positions_to_close_intraday = []
        
        for p in list(positions.values()):
            df = data_map.get(p.ticker)
            if df is None or df.empty:
                continue
            
            # Day T Data
            day_open = df['Open'].iloc[-1]
            day_high = df['High'].iloc[-1]
            day_low = df['Low'].iloc[-1] 
            day_close = df['Close'].iloc[-1]
            
            # --- Stop Loss Logic (Intraday Execution) ---
            # 1. Hard Stop
            hard_stop_price = p.avg_price * 0.90
            if day_low <= hard_stop_price:
                # Triggered!
                # Price determination: 
                # If Open < Hard Stop, we sold at Open (Gap Down).
                # Else, we sold at Hard Stop Price (Intraday touch).
                exec_price = day_open if day_open < hard_stop_price else hard_stop_price
                
                # Create Immediate Order for FULL shares
                orders.append(Order(p.ticker, SignalType.SELL, p.shares, reason="HARD_STOP_m", execution_price=exec_price))
                positions_to_close_intraday.append(p.ticker)
                continue # Handled
            
            # 2. Trailing Stop
            # Activation Check (High reached +10%)
            # User Request: "Activation and Trigger High should be based on values confirmed from previous day's close."
            
            is_active = (p.highest_close >= p.avg_price * 1.10)
            
            if is_active and p.highest_close > 0:
                # Trigger Price based on Highest Close (Previous)
                trail_stop_price = p.highest_close * 0.90
                
                # Check against LOW (Intraday execution)
                if day_low <= trail_stop_price:
                     # Triggered Trailing Stop Intraday
                     exec_price = day_open if day_open < trail_stop_price else trail_stop_price
                     
                     qty_to_sell = int(p.shares * 0.5)
                     if qty_to_sell > 0:
                         orders.append(Order(p.ticker, SignalType.SELL, qty_to_sell, reason="TRAILING_STOP_HALF_m", execution_price=exec_price))
                         # Trailing stop sells half. Position remains.
            
            # Update Highest Close for tomorrow
            # We Update it using Today's Close, so it becomes "Previous Day's Close" for tomorrow.
            if p.ticker not in positions_to_close_intraday:
                if day_close > p.highest_close:
                    p.highest_close = day_close
        
        # 2. Check Sell Signals (Exit) for ACCUMULATING positions
        # Condition 1: Trend Break (Close < EMA50)
        
        buy_capital_needed = 0.0
        potential_buys = []
        
        for ticker, p in positions.items():
            # Skip if closed intraday
            if ticker in positions_to_close_intraday:
                continue

            if p.status == PositionStatus.ACCUMULATING:
                # Check Trend Break
                df = data_map.get(ticker)
                if df is not None:
                     current_close = df['Close'].iloc[-1]
                     ema50 = self.calculate_ema(df['Close'], 50)
                     
                     if not np.isnan(ema50) and current_close < ema50:
                         # Switch to LIQUIDATING
                         p.status = PositionStatus.LIQUIDATING
                         p.liquidation_start_total_val = p.shares * current_close # Approximate val
                         p.liquidation_start_shares = p.shares
                         p.liquidation_days_passed = 0
                
                if p.status == PositionStatus.ACCUMULATING:
                    # Plan to buy this
                    buy_capital_needed += self.daily_buy_amount
                    potential_buys.append(ticker)

        # Condition 2: Liquidity Check (Lowest FMS)
        # Trigger: If cash is insufficient for daily buys.
        
        # FIX: Track projected cash from ALL liquidating positions (already existing ones)
        # This prevents triggering new liquidations if executed sales today will cover the buy amount.
        
        current_projected_cash = cash_balance
        
        # Calculate proceeds from EXISTING liquidating positions
        for ticker, p in positions.items():
            if ticker in positions_to_close_intraday:
                continue # Already counted as cash-out? No, intraday closes are separate.
                # Actually, intraday closes (hard stops) execute immediately, so cash reflects them? 
                # Wait, 'cash_balance' passed in likely doesn't reflect pending orders unless executed.
                # But 'positions_to_close_intraday' generated orders (SignalType.SELL) up above.
                # Backtester processes orders NEXT. So cash_balance is "Start of Day".
                # Proceeds from today's stops/sales are NOT in cash_balance yet.
                pass
            
            if p.status == PositionStatus.LIQUIDATING:
                 # Calculate what we WILL sell today
                 df = data_map.get(ticker)
                 curr_price = df['Close'].iloc[-1] if df is not None else 0
                 curr_val = p.shares * curr_price
                 
                 proceeds = 0.0
                 if curr_val <= 1000000:
                     if curr_val < 200000:
                         proceeds = curr_val # All
                     else:
                         proceeds = 200000.0 # Fixed 200k
                 else:
                     # 1/20th
                     proceeds = (p.shares * curr_price) / 20.0
                     
                 current_projected_cash += proceeds

        # Loop for NEW liquidations (Max 1 per day)
        if current_projected_cash < buy_capital_needed and len(potential_buys) > 0:
             # Need to liquidate lowest FMS
             # Sort accumulating positions by FMS (asc)
             sorted_holdings = []
             for ticker in potential_buys:
                 fms_val = -999.0
                 if ticker in universe_fms.index:
                     fms_val = universe_fms.loc[ticker, 'FMS']
                 sorted_holdings.append((ticker, fms_val))
             
             sorted_holdings.sort(key=lambda x: x[1]) # Ascending FMS
             
             # Identify ONE victim
             victim_ticker = None
             for tick, fms in sorted_holdings:
                 # Exception: FMS -999 BUT Close > EMA20 -> Do NOT sell
                 if fms <= -999.0:
                     df = data_map.get(tick)
                     if df is not None:
                         close = df['Close'].iloc[-1]
                         ema20 = self.calculate_ema(df['Close'], 20)
                         if not np.isnan(ema20) and close > ema20:
                             continue # Skip this one
                 
                 victim_ticker = tick
                 break
             
             if victim_ticker:
                 # Switch to LIQUIDATING
                 p = positions[victim_ticker]
                 p.status = PositionStatus.LIQUIDATING
                 # Recalculate start values
                 df = data_map.get(victim_ticker)
                 price = df['Close'].iloc[-1] if df is not None else 0
                 
                 # Initialize Liquidation Config
                 p.liquidation_start_total_val = p.shares * price
                 p.liquidation_start_shares = p.shares
                 p.liquidation_days_passed = 0
                 
                 # Remove from potential_buys so we don't buy it
                 if victim_ticker in potential_buys:
                     potential_buys.remove(victim_ticker)
                     
                 # BREAK after ONE victim (Max 1 per day rule)
                 # We do not loop again.


        # 3. Generate Orders for positions
        
        # BUYING (Accumulation)
        for ticker in potential_buys:
            p = positions[ticker]
            # Verify we didn't just switch it to Liquidating
            if p.status == PositionStatus.ACCUMULATING:
                # Buy 100k
                # Quantity calculated at execution (Next Open). 
                # We send "Value" order? Or just let execution logic handle?
                # Let's send a special quantity or handle in backtester?
                # The generic Order expects Quantity. We can set quantity=0 and handle "Value Buy" in execution
                # Or estimate based on Close (risky if Open gaps).
                # Prompt: "Quantity: floor(100,000 / Next_Open)"
                # We can't know Next Open. So we must pass the INTENT to buy 100k value.
                # Let's use a convention: Quantity = -1 implies "Buy 100k Value".
                orders.append(Order(ticker, SignalType.BUY, -1))

        # SELLING (Liquidation)
        for ticker, p in positions.items():
            if ticker in positions_to_close_intraday:
                continue

            if p.status == PositionStatus.LIQUIDATING:
                # Logic A: Total Value <= 1M -> Sell 200k daily
                # Logic B: Total Value > 1M -> Sell over 20 days
                
                # Check current value
                df = data_map.get(ticker)
                curr_price = df['Close'].iloc[-1] if df is not None else 0
                curr_val = p.shares * curr_price
                
                qty_to_sell = 0
                
                if curr_val <= 1000000:
                    # Sell 200k worth
                    # Again, dependent on Next Open.
                    # Use Convention: Quantity = -2 implies "Sell 200k Value"
                    # If remaining < 200k value (approx), sell all.
                    if curr_val < 200000:
                        qty_to_sell = p.shares # Sell All
                    else:
                         # We use -2 for "200k Value"
                         orders.append(Order(ticker, SignalType.SELL, -2))
                         continue
                else:
                    # > 1M: Sell over 20 days
                    # Fixed Qty = Total_Shares_at_Decision / 20
                    # We stored 'liquidation_start_shares'
                    daily_qty = int(p.liquidation_start_shares / 20)
                    qty_to_sell = daily_qty
                    
                    # If last day or remainder?
                    p.liquidation_days_passed += 1
                    if p.liquidation_days_passed >= 20:
                         qty_to_sell = p.shares # Sell Remainder
                
                if qty_to_sell > 0:
                     orders.append(Order(ticker, SignalType.SELL, qty_to_sell))


        # 4. Entry Signals (New Buys)
        
        top_20 = universe_fms.head(20).index.tolist()
        
        for cand in top_20:
            if cand not in positions:
                # Entry Trigger
                # Start Buying Logic
                orders.append(Order(cand, SignalType.BUY, -1))

        return orders
