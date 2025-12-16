
import pandas as pd
import numpy as np
from typing import Dict, List, Optional

from scipy.stats import linregress

class FMSCalculator:
    """
    Calculates Financial Momentum Score (FMS) for a batch of stocks.
    Now includes disqualification logic (Volatility & Downside Risk).
    """

    @staticmethod
    def calculate_tradeability_filters(df: pd.DataFrame) -> bool:
        """
        Returns True if DISQUALIFIED.
        Logic copied from analysis_utils.py
        """
        # Data sufficiency check
        if len(df) < 63:
            return True
            
        high = df['High']
        low = df['Low']
        close = df['Close']
        
        # We need OHLC.
        # prev values
        prev_close = close.shift(1)
        prev_high = high.shift(1)
        prev_low = low.shift(1)
        
        # Fix 0 values logic from reference
        # invalid_high_low = (high == 0) & (low == 0) & (prev_close > 0) ...
        # Simplified: if High/Low are 0, use prev.
        # For simplicity in this engine, we assume data is barely clean or fix simple zeroes.
        
        high_fixed = high.copy()
        low_fixed = low.copy()
        mask_zero = (high == 0) & (low == 0)
        high_fixed[mask_zero] = prev_high[mask_zero]
        low_fixed[mask_zero] = prev_low[mask_zero]
        
        # True Range Calculation
        # max(H-L, |H-PC|, |L-PC|)
        tr1 = high_fixed - low_fixed
        tr2 = (high_fixed - prev_close).abs()
        tr3 = (low_fixed - prev_close).abs()
        
        true_range = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
        
        # Daily True Range Volatility %
        # Avoid division by zero
        daily_true_range_vol = true_range / prev_close.replace(0, np.nan)
        
        # Daily Downside Risk %
        daily_downside_risk = (low_fixed / prev_close.replace(0, np.nan)) - 1.0

        # 1. Fatal Volatility: > 30% in last 63 days
        extreme_days = daily_true_range_vol.tail(63)
        if (extreme_days > 0.30).any():
            return True
            
        # 2. Repetitive Downside Risk: < -10% counts >= 4 in last 20 days
        severe_days = daily_downside_risk.tail(20)
        if (severe_days < -0.10).sum() >= 4:
            return True
            
        return False


    @staticmethod
    def calculate_fms(data_map: Dict[str, pd.DataFrame]) -> pd.DataFrame:
        """
        data_map: Dictionary {ticker: DataFrame (history up to current date)}
        """
        
        metrics = []
        tickers = []
        disqualified_tickers = set()

        for tickers_sym, df in data_map.items():
            if df.empty or len(df) < 63: 
                continue
            
            # Check Disqualification First
            if FMSCalculator.calculate_tradeability_filters(df):
                disqualified_tickers.add(tickers_sym)
            
            # Use Adj Close if poss
            price_col = 'Adj Close' if 'Adj Close' in df.columns else 'Close'
            s = df[price_col]

            # R_1M (21 days)
            r_1m = s.iloc[-1] / s.iloc[-21-1] - 1.0 if len(s) > 21 else np.nan
            
            # R_3M (63 days)
            r_3m = s.iloc[-1] / s.iloc[-63-1] - 1.0 if len(s) > 63 else np.nan
            
            # AboveEMA50
            ema50_series = s.ewm(span=50, adjust=False).mean()
            ema50_val = ema50_series.iloc[-1]
            above_ema50 = (s.iloc[-1] / ema50_val - 1.0) if ema50_val > 0 else np.nan
            
            # Vol20 (Annualized)
            pct_change = s.pct_change()
            vol20 = pct_change.tail(20).std() * np.sqrt(252.0)
            
            # R2_3M (New Metric) - R-Squared of Log Returns over trading days
            r2_3m = np.nan
            if len(s) >= 63:
                recent = s.tail(63)
                try:
                    # Log returns relative to start of period
                    # Logic from reference: log(price / price[0])
                    log_rets = np.log(recent / recent.iloc[0])
                    x = np.arange(len(log_rets))
                    y = log_rets.values
                    slope, intercept, r_value, p_value, std_err = linregress(x, y)
                    r2_3m = r_value ** 2
                except Exception:
                    r2_3m = np.nan

            tickers.append(tickers_sym)
            metrics.append({
                'R_1M': r_1m,
                'R_3M': r_3m,
                'R2_3M': r2_3m,
                'AboveEMA50': above_ema50,
                'Vol20': vol20
            })
        
        if not metrics:
            return pd.DataFrame()

        df_metrics = pd.DataFrame(metrics, index=tickers)
        
        # Z-Score function with exclusion
        def z_score(series: pd.Series, exclude_indices: set) -> pd.Series:
            s_valid = series[~series.index.isin(exclude_indices)].astype(float)
            # Remove NaNs from statistics calculation
            s_valid = s_valid.dropna()
            
            if s_valid.empty:
               return series * 0.0 # Fallback
               
            m = np.nanmean(s_valid)
            sd = np.nanstd(s_valid)
            
            if sd == 0 or np.isnan(sd):
                return series * 0.0
            
            # Apply to ALL
            return (series - m) / sd

        z_r_1m = z_score(df_metrics['R_1M'], disqualified_tickers)
        z_r_3m = z_score(df_metrics['R_3M'], disqualified_tickers)
        z_r2 = z_score(df_metrics['R2_3M'].fillna(0), disqualified_tickers)
        z_ema = z_score(df_metrics['AboveEMA50'], disqualified_tickers)
        
        vol20_filled = df_metrics['Vol20'].fillna(df_metrics['Vol20'].median())
        z_vol = z_score(vol20_filled, disqualified_tickers)
        
        # New FMS Calculation Formula (Updated)
        # 0.2 * R_1M + 0.3 * R_3M + 0.3 * R2 + 0.2 * EMA - 0.2 * Vol
        fms = (0.2 * z_r_1m) + (0.3 * z_r_3m) + (0.3 * z_r2) + (0.2 * z_ema) - (0.2 * z_vol)
        
        df_metrics['FMS'] = fms
        
        # Override Disqualified with -999
        for t in disqualified_tickers:
            if t in df_metrics.index:
                df_metrics.loc[t, 'FMS'] = -999.0
        
        return df_metrics.sort_values('FMS', ascending=False)
