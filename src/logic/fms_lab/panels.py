"""As-of feature panels + forward labels for FMS lab."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Optional, Sequence

import numpy as np
import pandas as pd

from src.logic.analysis import FMSCalculator
from src.logic.fms_features import (
    PRODUCTION_ALIVE_PULLBACK_PARAMS,
    build_panel_feature_frame,
    score_alive_pullback_from_params,
)
from src.logic.fms_indicators import harmonize_calendar, mask_non_positive_prices
from src.logic.universe import UniverseSimulator


def weekly_asofs(start: str, end: str, weekday: int = 2) -> List[pd.Timestamp]:
    """Business-day as-ofs: each calendar week on ``weekday`` (0=Mon … 2=Wed)."""
    days = pd.bdate_range(start, end)
    out: List[pd.Timestamp] = []
    for d in days:
        if d.weekday() == weekday:
            out.append(pd.Timestamp(d))
    return out


def forward_labels(
    close: pd.Series, asof: pd.Timestamp
) -> Dict[str, Optional[float]]:
    """y_n = close[t+n]/close[t]-1; hit_m7_30d if any close <= 0.93*asof within 30 bars."""
    s = close.dropna().astype(float).sort_index()
    s = s[s.index >= asof]
    if s.empty:
        return {"y_5": None, "y_20": None, "y_60": None, "hit_m7_30d": None}
    # align to first bar on/after asof
    px0 = float(s.iloc[0])
    if px0 <= 0:
        return {"y_5": None, "y_20": None, "y_60": None, "hit_m7_30d": None}

    def ret_n(n: int) -> Optional[float]:
        if len(s) <= n:
            return None
        return float(s.iloc[n] / px0 - 1.0)

    window = s.iloc[: min(31, len(s))]
    hit = bool((window <= px0 * 0.93).any()) if len(window) else None
    return {
        "y_5": ret_n(5),
        "y_20": ret_n(20),
        "y_60": ret_n(60),
        "hit_m7_30d": float(hit) if hit is not None else None,
    }


def build_asof_feature_rows(
    data_map: Dict[str, pd.DataFrame],
    asof: pd.Timestamp,
    *,
    fx_usdkrw: Optional[pd.Series] = None,
    fx_jpykrw: Optional[pd.Series] = None,
    fx_hkdkrw: Optional[pd.Series] = None,
    eligible: Optional[Sequence[str]] = None,
) -> pd.DataFrame:
    """Feature frame for tickers with history <= asof (tradeability applied later via FMS)."""
    truncated: Dict[str, pd.DataFrame] = {}
    symbols = list(eligible) if eligible is not None else list(data_map.keys())
    for t in symbols:
        df = data_map.get(t)
        if df is None or df.empty:
            continue
        sub = df[df.index <= asof]
        if len(sub) < 63:
            continue
        truncated[t] = sub
    if not truncated:
        return pd.DataFrame()
    return FMSCalculator.calculate_fms(
        truncated,
        fx_usdkrw=fx_usdkrw,
        fx_jpykrw=fx_jpykrw,
        fx_hkdkrw=fx_hkdkrw,
    )


def attach_labels(
    fms_df: pd.DataFrame,
    data_map: Dict[str, pd.DataFrame],
    asof: pd.Timestamp,
) -> pd.DataFrame:
    rows = []
    for t in fms_df.index:
        df = data_map.get(t)
        if df is None or df.empty:
            continue
        price_col = "Adj Close" if "Adj Close" in df.columns else "Close"
        labs = forward_labels(df[price_col], asof)
        row = {"ticker": t, "asof": asof, "FMS": float(fms_df.loc[t, "FMS"])}
        row.update(labs)
        rows.append(row)
    return pd.DataFrame(rows)


def score_feature_cache(
    feature_cache: pd.DataFrame,
    params: Mapping[str, float],
    *,
    formula_id: Optional[str] = None,
) -> pd.Series:
    """Re-score a cached feature panel (columns = PRODUCTION feature names)."""
    from src.logic.fms_features import (
        PRODUCTION_FORMULA_ID,
        PRODUCTION_FMS_COLUMNS,
    )

    from src.logic.fms_lab.formulas_l3 import L3_EXTRA_COLUMNS

    want = list(PRODUCTION_FMS_COLUMNS) + list(L3_EXTRA_COLUMNS)
    cols = list(dict.fromkeys([c for c in want if c in feature_cache.columns]))
    feats = feature_cache[cols].copy()
    fid = formula_id or PRODUCTION_FORMULA_ID
    if fid.startswith("alive_pullback_l3_"):
        from src.logic.fms_lab.formulas_l3 import score_l3

        return score_l3(fid, feats, params)
    if fid != PRODUCTION_FORMULA_ID:
        from src.logic.fms_lab.formulas_l2 import score_l2

        return score_l2(fid, feats, params)
    return score_alive_pullback_from_params(feats, params)


def resolve_eligible(
    asof: pd.Timestamp,
    master_list: Sequence[str],
    storage,
    *,
    use_universe_sim: bool = True,
) -> List[str]:
    """As-of eligible tickers via UniverseSimulator (no look-ahead screens)."""
    if not use_universe_sim:
        return list(master_list)
    sim = UniverseSimulator(storage)
    return list(sim.get_valid_universe(asof, list(master_list)))


def save_panel_parquet(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path)


def load_panel_parquet(path: Path) -> pd.DataFrame:
    return pd.read_parquet(path)
