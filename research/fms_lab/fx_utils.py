"""Local FX cache management for research/fms_lab (aligns with src.data.fx_loader)."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Tuple

import pandas as pd

from research.fms_lab import DEFAULT_FX_CACHE_PATH, PANEL_START_DATE
from src.logic.fms_lab.fx_integrity import usd_fx_stuck_at_one

FxTriple = Tuple[Optional[pd.Series], Optional[pd.Series], Optional[pd.Series]]


def _clean_series(df: pd.DataFrame, col: str) -> Optional[pd.Series]:
    if col not in df.columns:
        return None
    s = pd.to_numeric(df[col], errors="coerce").dropna().astype(float)
    if s.empty:
        return None
    s.index = pd.to_datetime(s.index)
    return s.sort_index()


def load_or_cache_fx(
    cache_path: Path = DEFAULT_FX_CACHE_PATH,
    *,
    allow_fetch: bool = True,
    injected_fx: Optional[FxTriple] = None,
) -> FxTriple:
    """Return ``(usdkrw, jpykrw, hkdkrw)`` from local Parquet cache or one-time loader."""
    if injected_fx is not None:
        return injected_fx

    cache_path = Path(cache_path)
    if cache_path.exists():
        df = pd.read_parquet(cache_path)
        return (
            _clean_series(df, "usdkrw"),
            _clean_series(df, "jpykrw"),
            _clean_series(df, "hkdkrw"),
        )

    if not allow_fetch:
        raise FileNotFoundError(
            f"FX cache not found at {cache_path} and allow_fetch=False"
        )

    from src.data.fx_loader import load_fx_for_fms

    usd, jpy, hkd = load_fx_for_fms()
    frames: Dict[str, pd.Series] = {}
    if usd is not None and not usd.empty:
        frames["usdkrw"] = usd.astype(float)
    if jpy is not None and not jpy.empty:
        frames["jpykrw"] = jpy.astype(float)
    if hkd is not None and not hkd.empty:
        frames["hkdkrw"] = hkd.astype(float)

    if frames:
        out_df = pd.DataFrame(frames).sort_index()
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        out_df.to_parquet(cache_path)
    return usd, jpy, hkd


def validate_fx_series(
    usdkrw: Optional[pd.Series],
    start: str = PANEL_START_DATE,
    end: Optional[str] = None,
) -> List[Dict[str, str]]:
    """Return corrupt spans where USDKRW is missing or stuck at 1.0."""
    return usd_fx_stuck_at_one(usdkrw, start=start, end=end)
