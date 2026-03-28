import pandas as pd
import numpy as np
from typing import Dict, List, Optional, Set, Tuple
from scipy.stats import linregress

class FMSCalculator:
    """
    Calculates Financial Momentum Score (FMS) for a batch of stocks.
    Updated to match Momentum base project FMS V3 formula and tradeability filters.
    """

    @staticmethod
    def calculate_tradeability_filters(df: pd.DataFrame) -> bool:
        """
        Returns True if DISQUALIFIED.
        Matches logic from Momentum base project.
        """
        if len(df) < 63:
            return True
            
        high = df['High']
        low = df['Low']
        close = df['Close']
        
        prev_close = close.shift(1)
        prev_high = high.shift(1)
        prev_low = low.shift(1)
        
        # Zero high/low fix
        invalid_high_low = (high == 0) & (low == 0) & (prev_close > 0) & (prev_high > 0) & (prev_low > 0)
        high_fixed = high.copy()
        low_fixed = low.copy()
        high_fixed[invalid_high_low] = prev_high[invalid_high_low]
        low_fixed[invalid_high_low] = prev_low[invalid_high_low]
        
        # True Range
        true_range = pd.concat([
            high_fixed - low_fixed,
            (high_fixed - prev_close).abs(),
            (low_fixed - prev_close).abs()
        ], axis=1).max(axis=1, skipna=False)
        
        # We need to replace 0 with np.nan for division
        safe_prev_close = prev_close.replace(0, np.nan)
        daily_true_range_vol = true_range / safe_prev_close
        daily_downside_risk = (low_fixed / safe_prev_close) - 1.0

        extreme_days = daily_true_range_vol.tail(63)
        if (extreme_days > 0.30).any():
            return True
            
        severe_days = daily_downside_risk.tail(20)
        if (severe_days < -0.07).sum() >= 4:
            return True
            
        return False

    @staticmethod
    def _smoothstep(x: pd.Series, edge0: float, edge1: float) -> pd.Series:
        if edge1 == edge0:
            return pd.Series(0.0, index=x.index)
        t = ((x - edge0) / (edge1 - edge0)).clip(lower=0.0, upper=1.0)
        return t * t * (3.0 - 2.0 * t)

    @staticmethod
    def _z(x: pd.Series, mask_exclude: set) -> pd.Series:
        x = x.astype(float)
        if mask_exclude:
            valid_idx = [idx for idx in x.index if idx not in mask_exclude]
            valid_x = x.loc[valid_idx] if valid_idx else x
        else:
            valid_x = x
        m = np.nanmean(valid_x)
        sd = np.nanstd(valid_x)
        return (x - m) / sd if sd and not np.isnan(sd) else x * 0.0

    @staticmethod
    def _z_ref_momentum(
        x: pd.Series,
        ref_labels: List[str],
    ) -> Optional[pd.Series]:
        """
        Same as Momentum ``z_ref``: mean/std from ``ref_labels`` rows only, applied to all ``x``.
        Returns None if reference is too small or std is degenerate (caller falls back to ``_z``).
        """
        labels = [t for t in ref_labels if t in x.index]
        if len(labels) < 2:
            return None
        ref_x = x.loc[labels].astype(float)
        m = np.nanmean(ref_x)
        sd = np.nanstd(ref_x)
        if not sd or np.isnan(sd) or sd <= 0:
            return None
        return (x.astype(float) - m) / sd

    @staticmethod
    def _symbol_region(sym: str) -> str:
        u = str(sym).upper().strip()
        if u.endswith(".KS") or u.endswith(".KQ"):
            return "KOR"
        if u.endswith(".T"):
            return "JPN"
        return "USA"

    @staticmethod
    def _krw_price_series_for_fms(
        ticker_sym: str,
        df: pd.DataFrame,
        fx_usdkrw: Optional[pd.Series],
        fx_jpykrw: Optional[pd.Series],
    ) -> pd.Series:
        """
        Match Momentum ``calculate_fms_for_batch``: US/JP prices scaled to KRW for FMS features.
        Tradeability filters still use raw OHLC on ``df`` (unchanged).
        """
        price_col = "Adj Close" if "Adj Close" in df.columns else "Close"
        s = df[price_col].dropna().astype(float)
        if s.empty:
            return s
        region = FMSCalculator._symbol_region(ticker_sym)
        if region == "USA" and fx_usdkrw is not None and not fx_usdkrw.empty:
            fx = fx_usdkrw.reindex(s.index).ffill().bfill()
            if fx.notna().any():
                return (s * fx).dropna()
        if region == "JPN" and fx_jpykrw is not None and not fx_jpykrw.empty:
            fx = fx_jpykrw.reindex(s.index).ffill().bfill()
            if fx.notna().any():
                return (s * fx).dropna()
        return s

    @staticmethod
    def calculate_fms(
        data_map: Dict[str, pd.DataFrame],
        fx_usdkrw: Optional[pd.Series] = None,
        fx_jpykrw: Optional[pd.Series] = None,
        reference_tickers: Optional[Set[str]] = None,
    ) -> pd.DataFrame:
        """
        data_map: Dictionary {ticker: DataFrame (history up to current date)}

        fx_usdkrw / fx_jpykrw: optional daily series (from ``load_fx_for_fms``) so US / JP
        FMS matches Momentum's KRW-based ``_mom_snapshot`` when reference_prices are absent.

        reference_tickers: When set (e.g. **ACCUMULATING** positions only), z-scores for the
        main FMS terms follow Momentum's ``reference_prices_krw`` branch: mean/std are taken
        over this subset only. Shape / streak terms stay universe-based ``_z`` like Momentum.
        """
        metrics = []
        tickers = []
        disqualified_tickers = set()

        for ticker_sym, df in data_map.items():
            if df.empty or len(df) < 63: 
                continue
            
            if FMSCalculator.calculate_tradeability_filters(df):
                disqualified_tickers.add(ticker_sym)
            
            s = FMSCalculator._krw_price_series_for_fms(
                ticker_sym, df, fx_usdkrw, fx_jpykrw
            )
            if s.empty:
                continue

            r_1m = s.iloc[-1] / s.iloc[-21-1] - 1.0 if len(s) > 21 else np.nan
            r_3m = s.iloc[-1] / s.iloc[-63-1] - 1.0 if len(s) > 63 else np.nan
            r_6m = s.iloc[-1] / s.iloc[-126-1] - 1.0 if len(s) > 126 else np.nan

            e50 = s.ewm(span=50, adjust=False).mean()
            above_ema50 = (s.iloc[-1] / e50.iloc[-1] - 1.0) if e50.iloc[-1] > 0 else np.nan

            pct_change = s.pct_change(fill_method=None).dropna()
            vol20 = pct_change.rolling(20).std().iloc[-1] * np.sqrt(252.0) if len(pct_change) >= 20 else np.nan
            
            # Max DD
            roll_max = s.cummax()
            dd = (s / roll_max - 1.0) * 100.0
            max_dd = float(dd.min())

            # R2_3M
            r2_3m = np.nan
            if len(s) >= 63:
                recent = s.tail(63)
                log_rets = np.log(recent / recent.iloc[0])
                x = np.arange(len(log_rets))
                y = log_rets.values
                try:
                    slope, intercept, r_value, p_value, std_err = linregress(x, y)
                    r2_3m = r_value ** 2
                except Exception:
                    pass

            r_10d = s.iloc[-1] / s.iloc[-10-1] - 1.0 if len(s) > 10 else np.nan
            r_5d = s.iloc[-1] / s.iloc[-5-1] - 1.0 if len(s) > 5 else np.nan

            e20 = s.ewm(span=20, adjust=False).mean()

            ema20_slope_10d = np.nan
            if len(e20) >= 10:
                last10_e20 = e20.iloc[-10:]
                x10 = np.arange(10, dtype=float)
                y10 = np.log(last10_e20.replace(0, np.nan)).dropna()
                if len(y10) == 10:
                    ema20_slope_10d = float(np.polyfit(x10, y10, 1)[0])

            ema20_curv_20d = np.nan
            if len(e20) >= 20:
                first10_e20 = e20.iloc[-20:-10]
                last10_e20 = e20.iloc[-10:]
                x_seg = np.arange(10, dtype=float)
                y_first = np.log(first10_e20.replace(0, np.nan)).dropna()
                y_last = np.log(last10_e20.replace(0, np.nan)).dropna()
                if len(y_first) == 10 and len(y_last) == 10:
                    s_first = float(np.polyfit(x_seg, y_first, 1)[0])
                    s_last = float(np.polyfit(x_seg, y_last, 1)[0])
                    ema20_curv_20d = s_last - s_first

            tail60 = s.iloc[-60:] if len(s) >= 60 else s
            e20_60 = e20.reindex(tail60.index)
            mask_under = tail60 < e20_60
            if not mask_under.any():
                under_ema20_depth = 0.0
                under_ema20_days = 0
            else:
                rel = tail60[mask_under] / e20_60[mask_under] - 1.0
                under_ema20_depth = float(rel.min())
                under_ema20_days = int(mask_under.sum())

            down_streak_5d = 0
            if len(s) >= 5:
                last5_s = s.iloc[-5:]
                diff5 = last5_s.diff()
                is_down = diff5 < 0
                max_run = 0; cur = 0
                for v in is_down.iloc[1:]:
                    if bool(v):
                        cur += 1
                        max_run = max(max_run, cur)
                    else:
                        cur = 0
                down_streak_5d = max_run
            else:
                down_streak_5d = np.nan

            tickers.append(ticker_sym)
            metrics.append({
                'R_1M': r_1m,
                'R_3M': r_3m,
                'R_6M': r_6m,
                'R2_3M': r2_3m,
                'AboveEMA50': above_ema50,
                'Vol20': vol20,
                'MaxDD': max_dd,
                'R_10D': r_10d,
                'R_5D': r_5d,
                'EMA20_slope_10d': ema20_slope_10d,
                'EMA20_curv_20d': ema20_curv_20d,
                'under_ema20_depth': under_ema20_depth,
                'under_ema20_days': under_ema20_days,
                'down_streak_5d': down_streak_5d
            })

        if not metrics:
            return pd.DataFrame()

        df_m = pd.DataFrame(metrics, index=tickers)
        
        # We fill NaNs carefully
        df_m['Vol20'] = df_m['Vol20'].fillna(df_m['Vol20'].median())
        df_m = df_m.fillna(0.0) 

        P_W_R3 = 0.46869
        P_W_R6 = 0.417409
        P_W_R2 = 0.505669
        P_W_EMA = 0.323264
        P_W_R1_POS = 0.213603
        P_W_DD = 0.28298
        P_W_VOL = 0.291973
        P_W_R1_NEG = 0.174149
        P_R2_TRANSITION_W = 0.04552
        P_GATE_R3_W = 0.019359
        P_GATE_R6_W = 0.006355
        P_LEVEL_R3_HI = 0.205305
        P_LEVEL_R6_HI = 0.430268
        P_R2_FLOOR = 0.734629

        _z = FMSCalculator._z
        _z_ref = FMSCalculator._z_ref_momentum
        _smoothstep = FMSCalculator._smoothstep

        ref_labels = sorted(set(reference_tickers or set()) & set(df_m.index))

        r_1m = df_m['R_1M']
        r_3m = df_m['R_3M']
        r_6m = df_m['R_6M']
        r2_3m = df_m['R2_3M']

        # R2 Gate
        r2_gate = _smoothstep(r_3m, 0.05 - P_GATE_R3_W, 0.05 + P_GATE_R3_W) * _smoothstep(r_6m, 0.08 - P_GATE_R6_W, 0.08 + P_GATE_R6_W)
        r2_level = _smoothstep(r_3m, 0.05, P_LEVEL_R3_HI) * _smoothstep(r_6m, 0.08, P_LEVEL_R6_HI)
        r2_strength = r2_gate * (P_R2_FLOOR + (1.0 - P_R2_FLOOR) * r2_level)
        r2_clip = r2_3m.clip(lower=0.0, upper=1.0)
        w_mid = _smoothstep(r2_clip, 0.70 - P_R2_TRANSITION_W, 0.70 + P_R2_TRANSITION_W)
        w_high = _smoothstep(r2_clip, 0.90 - P_R2_TRANSITION_W, 0.90 + P_R2_TRANSITION_W)
        r2_mult = 0.2 + 0.4 * w_mid + 0.6 * w_high
        r2_eff_gated = pd.Series((r2_mult * r2_clip) * r2_strength, index=r2_3m.index)

        zr = _z_ref(r2_eff_gated, ref_labels)
        r2_term = zr if zr is not None else _z(r2_eff_gated, disqualified_tickers)

        # MaxDD
        max_dd = df_m['MaxDD']
        dd_mag = (-max_dd).clip(lower=0.0)
        dd_soft = dd_mag.clip(upper=30.0)
        dd_hard = ((dd_mag - 30.0).clip(lower=0.0) ** 2) / (70.0 ** 2) * 70.0
        dd_combined = dd_soft + dd_hard
        zr = _z_ref(dd_combined, ref_labels)
        dd_penalty = zr if zr is not None else _z(dd_combined, disqualified_tickers)

        # Vol20 (reference branch: 70th pct from ref vol, same as Momentum)
        vol20 = df_m['Vol20']
        v = vol20.clip(lower=0.0)
        if len(ref_labels) >= 2:
            v_ref = v.loc[ref_labels]
            q_ref = np.nanpercentile(v_ref, 70) if not v_ref.dropna().empty else np.nan
            if np.isnan(q_ref):
                q_ref = np.nanpercentile(v, 70) if not v.dropna().empty else 0.0
            v_soft = v.clip(upper=q_ref)
            v_hard = (v - q_ref).clip(lower=0.0) ** 1.5
            v_combined = v_soft + v_hard
            zr = _z_ref(v_combined, ref_labels)
            vol_penalty = zr if zr is not None else _z(v_combined, disqualified_tickers)
        else:
            q = np.nanpercentile(v, 70) if not v.dropna().empty else 0.0
            v_soft = v.clip(upper=q)
            v_hard = (v - q).clip(lower=0.0) ** 1.5
            v_combined = v_soft + v_hard
            vol_penalty = _z(v_combined, disqualified_tickers)

        zr = _z_ref(r_3m, ref_labels)
        r3_term = zr if zr is not None else _z(r_3m, disqualified_tickers)
        zr = _z_ref(r_6m, ref_labels)
        r6_term = zr if zr is not None else _z(r_6m, disqualified_tickers)
        zr = _z_ref(df_m['AboveEMA50'], ref_labels)
        ema_term = zr if zr is not None else _z(df_m['AboveEMA50'], disqualified_tickers)

        quality_mask = (r2_3m > 0.85) & (r_3m > 0.3) & (r_6m > 0.5)
        r1_good = pd.Series(np.where(quality_mask, r_1m, 0.0), index=r_1m.index)
        r1_bad = pd.Series(np.where(~quality_mask & (r_1m > 0.3), r_1m, 0.0), index=r_1m.index)
        zr = _z_ref(r1_good, ref_labels)
        r1_pos = zr if zr is not None else _z(r1_good, disqualified_tickers)
        zr = _z_ref(r1_bad, ref_labels)
        r1_neg = zr if zr is not None else _z(r1_bad, disqualified_tickers)

        slope_term = _z(df_m['EMA20_slope_10d'], disqualified_tickers)
        curv_penalty_raw = df_m['EMA20_curv_20d'].clip(lower=0.0)
        curv_reward_raw = (-df_m['EMA20_curv_20d']).clip(lower=0.0)
        curv_penalty = _z(curv_penalty_raw, disqualified_tickers)
        curv_reward = _z(curv_reward_raw, disqualified_tickers)
        ema_shape_term = 0.7 * slope_term + 0.3 * curv_reward - 0.3 * curv_penalty

        r_10d = df_m['R_10D']
        recent_accel_term = _z(r_10d + 0.5 * df_m['R_5D'], disqualified_tickers)
        recent_break_raw = pd.Series(
            np.where(quality_mask & (r_10d < 0.0), -r_10d, 0.0),
            index=r_10d.index,
        )
        recent_break_term = _z(recent_break_raw, disqualified_tickers)
        depth_term = _z(df_m['under_ema20_depth'], disqualified_tickers)
        days_term = _z(df_m['under_ema20_days'].astype(float), disqualified_tickers)
        down5_term = _z(df_m['down_streak_5d'].astype(float), disqualified_tickers)

        Pos = (
            0.519348 * r3_term
            + 0.430148 * r6_term
            + 0.519626 * r2_term
            + 0.398466 * ema_term
            + 0.387801 * ema_shape_term
            + 0.183015 * recent_accel_term
            + 0.270777 * r1_pos
        )
        Neg = (
            0.265056 * dd_penalty
            + 0.218807 * vol_penalty
            + 0.212139 * r1_neg
            + 0.228832 * recent_break_term
            + 0.186758 * down5_term
            + 0.19622 * depth_term
            + 0.097883 * days_term
        )
        fms = Pos - Neg

        df_m['FMS'] = fms
        
        # Override Disqualified with -999
        for t in disqualified_tickers:
            if t in df_m.index:
                df_m.loc[t, 'FMS'] = -999.0
        
        return df_m.sort_values('FMS', ascending=False)
