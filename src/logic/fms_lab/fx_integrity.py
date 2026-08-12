"""FX integrity helpers for FMS lab folds."""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import pandas as pd


def usd_fx_stuck_at_one(
    fx_usdkrw: Optional[pd.Series],
    *,
    start: Optional[str] = None,
    end: Optional[str] = None,
    min_days: int = 5,
) -> List[Dict[str, str]]:
    """Return spans where USDKRW is stuck near 1.0 (accounting bug signature)."""
    if fx_usdkrw is None or fx_usdkrw.empty:
        return [{"start": "unknown", "end": "unknown", "reason": "missing_usdkrw"}]
    s = fx_usdkrw.astype(float).dropna().sort_index()
    if start:
        s = s[s.index >= pd.Timestamp(start)]
    if end:
        s = s[s.index <= pd.Timestamp(end)]
    bad = s[(s - 1.0).abs() < 1e-6]
    if bad.empty:
        return []
    # Collapse contiguous bad days into spans
    spans: List[Dict[str, str]] = []
    idx = list(bad.index)
    run_start = idx[0]
    prev = idx[0]
    count = 1
    for cur in idx[1:]:
        if (cur - prev).days <= 5:
            count += 1
            prev = cur
            continue
        if count >= min_days:
            spans.append(
                {
                    "start": str(run_start.date()),
                    "end": str(prev.date()),
                    "reason": "usdkrw_eq_1",
                }
            )
        run_start = cur
        prev = cur
        count = 1
    if count >= min_days:
        spans.append(
            {
                "start": str(run_start.date()),
                "end": str(prev.date()),
                "reason": "usdkrw_eq_1",
            }
        )
    return spans


def date_in_excluded(date: pd.Timestamp, excluded: List[Dict[str, str]]) -> bool:
    d = pd.Timestamp(date).normalize()
    for sp in excluded:
        if sp.get("reason") == "missing_usdkrw":
            return True
        a = pd.Timestamp(sp["start"])
        b = pd.Timestamp(sp["end"])
        if a <= d <= b:
            return True
    return False


def filter_asofs(
    asofs: List[pd.Timestamp], excluded: List[Dict[str, str]]
) -> Tuple[List[pd.Timestamp], int]:
    kept = [d for d in asofs if not date_in_excluded(d, excluded)]
    return kept, len(asofs) - len(kept)
