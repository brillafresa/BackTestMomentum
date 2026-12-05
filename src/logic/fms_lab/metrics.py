"""Ranking metrics for FMS lab (Spearman IC, Top20 excess, hit_m7)."""

from __future__ import annotations

from typing import Any, Dict, Optional

import numpy as np
import pandas as pd


def _finite_score_mask(score: pd.Series) -> pd.Series:
    """Keep finite FMS rows (drops legacy archive -999 if present)."""
    a = pd.to_numeric(score, errors="coerce")
    return a.notna() & np.isfinite(a) & (a > -900)


def spearman_ic(score: pd.Series, label: pd.Series) -> Optional[float]:
    a = score.astype(float)
    b = label.astype(float)
    mask = _finite_score_mask(a) & b.notna()
    if mask.sum() < 5:
        return None
    return float(a[mask].corr(b[mask], method="spearman"))


def top_k_excess(
    score: pd.Series, label: pd.Series, k: int = 20
) -> Optional[float]:
    a = score.astype(float)
    b = label.astype(float)
    mask = _finite_score_mask(a) & b.notna()
    if mask.sum() < k + 5:
        return None
    sub_s = a[mask].sort_values(ascending=False)
    top = sub_s.head(k).index
    rest = sub_s.iloc[k:].index
    if len(rest) == 0:
        return None
    return float(b.loc[top].mean() - b.loc[rest].mean())


def top_k_hit_rate(
    score: pd.Series, hit: pd.Series, k: int = 20
) -> Optional[float]:
    a = score.astype(float)
    h = hit.astype(float)
    mask = _finite_score_mask(a) & h.notna()
    if mask.sum() < k:
        return None
    top = a[mask].sort_values(ascending=False).head(k).index
    return float(h.loc[top].mean())


def summarize_day(panel: pd.DataFrame) -> Dict[str, Any]:
    """panel columns: FMS, optional Tradeable, y_20, y_60, hit_m7_30d."""
    out: Dict[str, Any] = {"n": int(len(panel))}
    if "FMS" not in panel.columns:
        return out
    score = panel["FMS"]
    if "Tradeable" in panel.columns:
        from src.logic.tradeable import coerce_tradeable

        tradable = panel["Tradeable"].map(coerce_tradeable)
        score = score.where(tradable)
    if "y_20" in panel.columns:
        out["rank_ic_20"] = spearman_ic(score, panel["y_20"])
        out["top20_excess_20"] = top_k_excess(score, panel["y_20"], 20)
    if "y_60" in panel.columns:
        out["rank_ic_60"] = spearman_ic(score, panel["y_60"])
        out["top20_excess_60"] = top_k_excess(score, panel["y_60"], 20)
    if "hit_m7_30d" in panel.columns:
        out["top20_hit_m7_30d"] = top_k_hit_rate(score, panel["hit_m7_30d"], 20)
    return out


def aggregate_metrics(day_rows: list) -> Dict[str, Any]:
    if not day_rows:
        return {}
    df = pd.DataFrame(day_rows)

    def mean_col(c: str) -> Optional[float]:
        if c not in df.columns:
            return None
        s = pd.to_numeric(df[c], errors="coerce").dropna()
        return float(s.mean()) if len(s) else None

    return {
        "n_days": int(len(df)),
        "mean_rank_ic_20": mean_col("rank_ic_20"),
        "mean_rank_ic_60": mean_col("rank_ic_60"),
        "mean_top20_excess_20": mean_col("top20_excess_20"),
        "mean_top20_excess_60": mean_col("top20_excess_60"),
        "mean_top20_hit_m7_30d": mean_col("top20_hit_m7_30d"),
    }


def beats_baseline(
    cand: Dict[str, Any],
    base: Dict[str, Any],
    *,
    min_ic_delta: float,
    min_excess_delta: float,
    max_hit_worsen: float,
) -> bool:
    """Gate B consensus (val margins)."""
    ic_b = base.get("mean_rank_ic_20")
    ic_c = cand.get("mean_rank_ic_20")
    ex_b = base.get("mean_top20_excess_20")
    ex_c = cand.get("mean_top20_excess_20")
    hit_b = base.get("mean_top20_hit_m7_30d")
    hit_c = cand.get("mean_top20_hit_m7_30d")

    ic_ok = (
        ic_b is not None
        and ic_c is not None
        and (ic_c - ic_b) >= min_ic_delta
    )
    ex_ok = (
        ex_b is not None
        and ex_c is not None
        and (ex_c - ex_b) >= min_excess_delta
    )
    if not (ic_ok or ex_ok):
        return False
    if hit_b is not None and hit_c is not None:
        if (hit_c - hit_b) > max_hit_worsen:
            return False
    return True
