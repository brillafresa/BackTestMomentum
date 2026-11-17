"""Financial Momentum Score (FMS) calculator — Momentum v5.0.0 alive_pullback.

Public entry: ``FMSCalculator.calculate_fms``. Scoring is absolute nonlinear
(``src.logic.fms_features``); ``reference_tickers`` is accepted for API
compatibility with the backtester but does not affect the score.
"""

from __future__ import annotations

from typing import Dict, Mapping, Optional, Set

import numpy as np
import pandas as pd

from src.logic.fms_features import (
    PRODUCTION_ALIVE_PULLBACK_PARAMS,
    PRODUCTION_FORMULA_ID,
    PRODUCTION_FMS_COLUMNS,
    build_panel_feature_frame,
    score_production_fms_features,
)
from src.logic.fms_indicators import (
    harmonize_calendar,
    mask_non_positive_prices,
    rolling_close_median,
)


class FMSCalculator:
    """Calculates FMS for a batch of stocks (Momentum v5 alive_pullback)."""

    @staticmethod
    def calculate_tradeability_filters(df: pd.DataFrame) -> bool:
        """
        Returns True if DISQUALIFIED.

        Mirrors Momentum ``core.tradeability.calculate_tradeability_filters``
        (v5.0.15): fatal TR/prev_close > 30% in 63d; repeated downside
        (low / MED3(close)_t - 1) < -7% on >=4 of last 20 sessions.
        """
        if df is None or df.empty:
            return True
        if not all(c in df.columns for c in ("High", "Low", "Close")):
            return True

        high = df["High"].dropna()
        low = df["Low"].dropna()
        close = df["Close"].dropna()
        if len(close) < 63:
            return True

        prev_close = close.shift(1)
        prev_high = high.shift(1)
        prev_low = low.shift(1)

        invalid_high_low = (
            (high == 0) & (low == 0) & (prev_close > 0) & (prev_high > 0) & (prev_low > 0)
        )
        high_fixed = high.copy()
        low_fixed = low.copy()
        high_fixed[invalid_high_low] = prev_high[invalid_high_low]
        low_fixed[invalid_high_low] = prev_low[invalid_high_low]

        true_range = pd.concat(
            [
                high_fixed - low_fixed,
                (high_fixed - prev_close).abs(),
                (low_fixed - prev_close).abs(),
            ],
            axis=1,
        ).max(axis=1, skipna=False)

        # Momentum divides by prev_close directly (zeros → inf/NaN, not bfilled).
        daily_true_range_vol = true_range / prev_close
        # Momentum v5.0.15: repeated downside vs same-bar MED3(close) (no shift).
        med3 = rolling_close_median(close, window=3)
        daily_downside_risk = (low_fixed / med3) - 1.0

        extreme_days = daily_true_range_vol.tail(63)
        if (extreme_days > 0.30).any():
            return True

        severe_days = daily_downside_risk.tail(20)
        if (severe_days < -0.07).sum() >= 4:
            return True

        return False

    @staticmethod
    def _symbol_region(sym: str) -> str:
        u = str(sym).upper().strip()
        if u.endswith(".KS") or u.endswith(".KQ"):
            return "KOR"
        if u.endswith(".HK"):
            return "HKG"
        if u.endswith(".T"):
            return "JPN"
        return "USA"

    @staticmethod
    def _krw_price_series_for_fms(
        ticker_sym: str,
        df: pd.DataFrame,
        fx_usdkrw: Optional[pd.Series],
        fx_jpykrw: Optional[pd.Series],
        fx_hkdkrw: Optional[pd.Series] = None,
    ) -> pd.Series:
        """US/JP/HK prices scaled to KRW (Momentum batch: ffill only)."""
        price_col = "Adj Close" if "Adj Close" in df.columns else "Close"
        s = df[price_col].dropna().astype(float)
        if s.empty:
            return s
        region = FMSCalculator._symbol_region(ticker_sym)
        if region == "USA" and fx_usdkrw is not None and not fx_usdkrw.empty:
            fx = fx_usdkrw.reindex(s.index).ffill()
            if fx.notna().any():
                return (s * fx).dropna()
        if region == "JPN" and fx_jpykrw is not None and not fx_jpykrw.empty:
            fx = fx_jpykrw.reindex(s.index).ffill()
            if fx.notna().any():
                return (s * fx).dropna()
        if region == "HKG" and fx_hkdkrw is not None and not fx_hkdkrw.empty:
            fx = fx_hkdkrw.reindex(s.index).ffill()
            if fx.notna().any():
                return (s * fx).dropna()
        return s

    @staticmethod
    def calculate_fms(
        data_map: Dict[str, pd.DataFrame],
        fx_usdkrw: Optional[pd.Series] = None,
        fx_jpykrw: Optional[pd.Series] = None,
        fx_hkdkrw: Optional[pd.Series] = None,
        reference_tickers: Optional[Set[str]] = None,
        params: Optional[Mapping[str, float]] = None,
        formula_id: Optional[str] = None,
    ) -> pd.DataFrame:
        """
        data_map: {ticker: OHLCV history up to current date}

        Scores Momentum v5.0.0 ``alive_pullback`` absolute FMS on KRW-scaled
        prices. ``reference_tickers`` is ignored for scoring (API compat).
        Tradeability failures receive ``FMS = -999``.

        ``params`` injects alive_pullback weights (lab / gate BT). Default
        ``None`` uses frozen PRODUCTION params — never overwrite those in place
        during search.

        ``formula_id`` defaults to production; L2 lab ids dispatch to
        ``src.logic.fms_lab.formulas_l2`` without editing PRODUCTION.

        Multi-market panels use ``harmonize_calendar`` so each column stops at
        its native last trading day (no trailing ffill past as-of).
        """
        del reference_tickers  # absolute scorer; keep kwarg for call-site compat
        fid = formula_id or PRODUCTION_FORMULA_ID

        series_map: Dict[str, pd.Series] = {}
        disqualified: Set[str] = set()

        for ticker_sym, df in data_map.items():
            if df is None or df.empty:
                continue
            if len(df) < 63 or FMSCalculator.calculate_tradeability_filters(df):
                disqualified.add(ticker_sym)
            s = FMSCalculator._krw_price_series_for_fms(
                ticker_sym, df, fx_usdkrw, fx_jpykrw, fx_hkdkrw
            )
            if s.empty or len(s.dropna()) < 63:
                continue
            series_map[ticker_sym] = s

        if not series_map:
            if not disqualified:
                return pd.DataFrame()
            return pd.DataFrame(
                {"FMS": [-999.0] * len(disqualified)}, index=sorted(disqualified)
            ).sort_values("FMS", ascending=False)

        prices_krw = mask_non_positive_prices(pd.DataFrame(series_map))
        # Momentum v5.0.2 native as-of: do not invent bars past each symbol's last print
        # coverage=None: do not drop short FX/listing suffixes from a long panel
        prices_krw = harmonize_calendar(prices_krw, coverage=None)
        if prices_krw.empty:
            return pd.DataFrame()

        features = build_panel_feature_frame(
            prices_krw, symbols=list(prices_krw.columns)
        )
        if features.empty:
            return pd.DataFrame()

        if fid == PRODUCTION_FORMULA_ID:
            fms = score_production_fms_features(
                features, disqualified_symbols=disqualified, params=params
            )
        else:
            use_params = (
                PRODUCTION_ALIVE_PULLBACK_PARAMS if params is None else params
            )
            if fid.startswith("alive_pullback_l3_"):
                from src.logic.fms_lab.formulas_l3 import score_l3

                fms = score_l3(fid, features, use_params)
            else:
                from src.logic.fms_lab.formulas_l2 import score_l2

                fms = score_l2(fid, features, use_params)
            if disqualified:
                fms.loc[fms.index.intersection(disqualified)] = -999.0
            fms = fms.rename("FMS")

        from src.logic.fms_lab.formulas_l3 import L3_EXTRA_COLUMNS

        keep_cols = [
            c
            for c in (
                "R_1M",
                "R_3M",
                "R_4M",
                "R2_3M",
                "AboveEMA50",
                "Vol20_Ann",
                "MaxDD_Pct",
                *PRODUCTION_FMS_COLUMNS,
                *L3_EXTRA_COLUMNS,
            )
            if c in features.columns
        ]
        # de-dupe while preserving order
        keep_cols = list(dict.fromkeys(keep_cols))
        out = features.reindex(columns=keep_cols).copy()
        out["FMS"] = fms
        for t in disqualified:
            out.loc[t, "FMS"] = -999.0
        return out.sort_values("FMS", ascending=False)
