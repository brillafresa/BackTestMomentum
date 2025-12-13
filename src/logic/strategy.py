
import pandas as pd
import numpy as np
from typing import List, Dict, Optional, Tuple
from enum import Enum
from dataclasses import dataclass

class PositionStatus(Enum):
    ACCUMULATING = 1
    LIQUIDATING = 2

@dataclass
class Position:
    ticker: str
    shares: int = 0
    avg_price: float = 0.0
    total_invested: float = 0.0 # KRW
    highest_close: float = 0.0  # For trailing stop
    status: PositionStatus = PositionStatus.ACCUMULATING
    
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
        
        # We need "Next Day Open" for execution usually, but decision is made on "Current Close" (after market).
        # Simulation: We are at Day T Close. We decide orders for T+1 Open.
        
        for p in list(positions.values()):
            df = data_map.get(p.ticker)
            if df is None or df.empty:
                continue
            
            # Latest close (Day T)
            current_close = df['Close'].iloc[-1]
            current_high = df['High'].iloc[-1] 
            
            # --- Stop Loss Logic ---
            # 1. Hard Stop
            if current_close < (p.avg_price * 0.93):
                # Sell 100%
                orders.append(Order(p.ticker, SignalType.SELL, p.shares))
                continue # Position closed/closing, skip other logic
            
            # 2. Trailing Stop
            # Activation
            if current_high >= (p.avg_price * 1.07):
                # Track highest close. Logic says "Track Highest Close since entry".
                # If we just hit activation, we ensure highest_close is updated.
                # NOTE: The prompt says "Track Highest Close since entry". 
                # Does it mean we only start tracking AFTER activation? Or we track always but only trigger AFTER activation?
                # "Activation: When High >= 1.07 ... Logic: Track Highest Close ... Trigger: If Close < Highest Close * 0.93"
                # Implies we track highest close always (or from activation), but trigger condition is gated by activation.
                # Let's assume Highest Close is tracked globally for the position, but the *check* runs if we are "Active".
                # But wait, "Reset Rule" says "Reset Highest Close tracking". So it implies stateful tracking.
                pass 

            # Update Highest Close (Always track or only if activated? "Track the Highest Close since entry" implies always).
            if current_close > p.highest_close:
                p.highest_close = current_close
            
            # Check Trailing Trigger
            # Only if we have touched the +7% gain line at some point? 
            # Prompt: "Activation: When High >= (Avg Buy Price * 1.07)"
            # This implies a state "TrailingActive".
            # Simpler check: Just check if current_close < highest_close * 0.93 AND highest_close >= avg_price * 1.07?
            # Or if we strictly follow "Activation", we might need a flag.
            # Let's use: If p.highest_close >= p.avg_price * 1.07 (Implies we reached the gain threshold)
            
            if p.highest_close >= (p.avg_price * 1.07):
                if current_close < (p.highest_close * 0.93):
                    # Action: Sell 50%
                    qty_to_sell = int(p.shares * 0.5)
                    if qty_to_sell > 0:
                        orders.append(Order(p.ticker, SignalType.SELL, qty_to_sell, reason="TRAILING_STOP_HALF"))
                    continue
        
        # 2. Check Sell Signals (Exit) for ACCUMULATING positions
        # Condition 1: Trend Break (Close < EMA50)
        
        buy_capital_needed = 0.0
        potential_buys = []
        
        for ticker, p in positions.items():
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
        # Condition 2: Liquidity Check (Lowest FMS)
        # Trigger: If cash is insufficient for daily buys.
        
        # We need to iteratively "kill" accumulating positions until cash_balance >= buy_capital_needed
        # or we run out of accumulating positions.
        
        while cash_balance < buy_capital_needed and len(potential_buys) > 0:
             # Need to liquidate lowest FMS
             # Sort accumulating positions by FMS (asc)
             # We need FMS for current holdings.
             
             sorted_holdings = []
             for ticker in potential_buys:
                 fms_val = -999.0
                 if ticker in universe_fms.index:
                     fms_val = universe_fms.loc[ticker, 'FMS']
                 sorted_holdings.append((ticker, fms_val))
             
             sorted_holdings.sort(key=lambda x: x[1]) # Ascending FMS
             
             # Identify victim
             victim_ticker = None
             for tick, fms in sorted_holdings:
                 # Exception: FMS -999 BUT Close > EMA20 -> Do NOT sell.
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
                 p.liquidation_start_total_val = p.shares * price
                 p.liquidation_start_shares = p.shares
                 p.liquidation_days_passed = 0
                 
                 # Remove from potential_buys so we don't buy it, and don't loop it again
                 if victim_ticker in potential_buys:
                     potential_buys.remove(victim_ticker)
                     buy_capital_needed -= self.daily_buy_amount # Reduce need
             else:
                 # No suitable victim found (e.g. all remaining have FMS -999 but > EMA20)
                 # Break loop to avoid infinite loop
                 break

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
        # Only if we have space? Prompt doesn't specify max positions, 
        # but "Buy Signal" -> "If stock is in Top 20 AND NOT currently held".
        # This implies we scan Top 20.
        
        top_20 = universe_fms.head(20).index.tolist()
        
        for cand in top_20:
            if cand not in positions:
                # Entry Trigger
                # Start Buying Logic
                # But do we have cash? 
                # Prompt: "Trigger a 'Buy Decision'. Start the 'Buying Logic'."
                # Buying Logic requires cash. If no cash, Liquidity check might trigger sells later.
                # But liquidity check is "If cash is insufficient for DAILY BUYS".
                # New entry ADDS a Daily Buy requirement.
                # So we should add it.
                
                # We need to register this new position.
                # We issue a BUY order for 100k (Day 1).
                orders.append(Order(cand, SignalType.BUY, -1))

        return orders
