
import pandas as pd
import numpy as np
from typing import Dict, List, Optional

class FMSCalculator:
    """
    Calculates Financial Momentum Score (FMS) for a batch of stocks.
    Adapted from analysis_utils.py
    """

    @staticmethod
    def calculate_fms(data_map: Dict[str, pd.DataFrame]) -> pd.DataFrame:
        """
        data_map: Dictionary {ticker: DataFrame (history up to current date)}
        DataFrame must contain 'Close' (and 'Adj Close' if available, otherwise Close).
        We assume the last row is the 'current' state.
        """
        
        # 1. Extract Metrics
        # We need to construct a DataFrame where columns are Tickers and rows are prices to vectorize easily,
        # OR compute metrics per ticker and then assemble.
        # Vectorizing is better for Z-score.

        # Let's simple-loop to get the scalar values for the "current" moment (last row)
        # R_1M (21 days), R_3M (63 days), AboveEMA50, Vol20 (annualized)

        metrics = []
        tickers = []

        for tickers_sym, df in data_map.items():
            if df.empty or len(df) < 63: # Min Req for 3M
                continue
            
            # Use Adj Close if poss, else Close
            price_col = 'Adj Close' if 'Adj Close' in df.columns else 'Close'
            s = df[price_col]

            # R_1M (21 days)
            r_1m = s.iloc[-1] / s.iloc[-21-1] - 1.0 if len(s) > 21 else np.nan
            
            # R_3M (63 days)
            r_3m = s.iloc[-1] / s.iloc[-63-1] - 1.0 if len(s) > 63 else np.nan
            
            # AboveEMA50
            # We need EMA50 series.
            ema50_series = s.ewm(span=50, adjust=False).mean()
            ema50_val = ema50_series.iloc[-1]
            above_ema50 = (s.iloc[-1] / ema50_val - 1.0) if ema50_val > 0 else np.nan
            
            # Vol20 (Annualized)
            # Std dev of daily returns over last 20 days
            # daily returns
            pct_change = s.pct_change()
            vol20 = pct_change.tail(20).std() * np.sqrt(252.0)

            tickers.append(tickers_sym)
            metrics.append({
                'R_1M': r_1m,
                'R_3M': r_3m,
                'AboveEMA50': above_ema50,
                'Vol20': vol20
            })
        
        if not metrics:
            return pd.DataFrame()

        df_metrics = pd.DataFrame(metrics, index=tickers)
        
        # 2. Z-Score Calculation (Cross-Sectional)
        # Handle outliers/NaNs? The reference uses:
        # z = (x - mean) / std (if std > 0)
        # fillna median for Vol20? Ref says: z(vol20.fillna(vol20.median()))
        
        def z_score(series: pd.Series) -> pd.Series:
            # fillna with 0.0 or median as per ref?
            # Ref: vol20 uses median fill. Others just dropna implicitly in calculation? 
            # Ref: "m = np.nanmean(valid_x); sd = np.nanstd(valid_x); return (x-m)/sd"
            # It handles NaNs by ignoring them in mean/std, producing NaN in output if input was NaN.
            
            s = series.astype(float)
            m = np.nanmean(s)
            sd = np.nanstd(s)
            
            if sd == 0 or np.isnan(sd):
                return s * 0.0
            
            return (s - m) / sd

        z_r_1m = z_score(df_metrics['R_1M'])
        z_r_3m = z_score(df_metrics['R_3M'])
        z_ema = z_score(df_metrics['AboveEMA50'])
        
        # Vol20 fillna median before Z
        vol20_filled = df_metrics['Vol20'].fillna(df_metrics['Vol20'].median())
        z_vol = z_score(vol20_filled)
        
        # 3. FMS Calculation
        # FMS = 0.4*Z(1M) + 0.3*Z(3M) + 0.2*Z(EMA) - 0.4*Z(Vol)
        fms = (0.4 * z_r_1m) + (0.3 * z_r_3m) + (0.2 * z_ema) - (0.4 * z_vol)
        
        df_metrics['FMS'] = fms
        
        # Sort desc
        return df_metrics.sort_values('FMS', ascending=False)
