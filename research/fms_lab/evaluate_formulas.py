"""Fast Step 1 evaluator over ``research_panel.parquet`` (< 5s).

Enforces strict temporal separation:
  - Train: 2018-01-01 .. 2020-12-31
  - Validation: 2021-01-01 .. 2022-12-31
  - Test: >= 2023-01-01 (SEALED by default; stripped before any scoring unless ``--unlock-test``)
"""

from __future__ import annotations

import argparse
from datetime import datetime
import json
from pathlib import Path
import time
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import pandas as pd
from scipy.stats import rankdata

from research.fms_lab import (
    DEFAULT_OUTPUT_DIR,
    DEFAULT_PANEL_PATH,
    SUSTAINED_GAIN_MIN_RET,
    TEST_START,
    TRAIN_END,
    TRAIN_START,
    VAL_END,
    VAL_START,
)
from research.fms_lab.formulas import BASELINE_FORMULAS, REQUIRED_FORMULA_COLUMNS, score_all_formulas
from src.logic.tradeable import coerce_tradeable

PROD_SCORE_BANDS = (
    (1, "<1.5", -np.inf, 1.5),
    (2, "1.5~4.5", 1.5, 4.5),
    (3, "4.5~7.5", 4.5, 7.5),
    (4, "7.5~12", 7.5, 12.0),
    (5, ">=12", 12.0, np.inf),
)


def _bool_array_notna(s: pd.Series) -> tuple[np.ndarray, np.ndarray]:
    """Convert bool/object Series to ``(bool_vals, is_na_mask)`` without Pandas downcasting warnings."""
    na_mask = s.isna().to_numpy(dtype=bool)
    vals = np.zeros(len(s), dtype=bool)
    if (~na_mask).any():
        vals[~na_mask] = s.loc[~na_mask].astype(bool).to_numpy(dtype=bool)
    return vals, na_mask


def assign_split_and_seal(
    df: pd.DataFrame,
    *,
    unlock_test: bool = False,
    audit_log_path: Optional[Path] = None,
) -> pd.DataFrame:
    """Assign ``split`` and physically drop ``2023+`` Test rows unless ``unlock_test=True``."""
    work = df.copy()
    work["asof"] = pd.to_datetime(work["asof"])

    test_ts = pd.Timestamp(TEST_START)
    if not unlock_test:
        work = work.loc[work["asof"] < test_ts].copy()
    elif audit_log_path is not None:
        audit_log_path.parent.mkdir(parents=True, exist_ok=True)
        entry = {
            "unlocked_at": datetime.now().isoformat(timespec="seconds"),
            "n_test_rows": int((work["asof"] >= test_ts).sum()),
        }
        with open(audit_log_path, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(entry, ensure_ascii=False) + "\n")

    t_start = pd.Timestamp(TRAIN_START)
    t_end = pd.Timestamp(TRAIN_END)
    v_start = pd.Timestamp(VAL_START)
    v_end = pd.Timestamp(VAL_END)

    asof = work["asof"]
    split = np.full(len(work), "other", dtype=object)
    split[(asof >= t_start) & (asof <= t_end)] = "train"
    split[(asof >= v_start) & (asof <= v_end)] = "val"
    if unlock_test:
        split[asof >= test_ts] = "test"

    work["split"] = split
    allowed = {"train", "val", "test"} if unlock_test else {"train", "val"}
    return work.loc[work["split"].isin(allowed)].reset_index(drop=True)


def _evaluate_split_fast(
    formula_name: str,
    split_name: str,
    sub: pd.DataFrame,
) -> tuple[Dict[str, Any], pd.DataFrame]:
    """Single-pass per-date NumPy evaluation of ICs, Top-20/30 baskets, and D1..D10 deciles."""
    # sub is pre-sorted by (asof, ticker) ascending!
    asof_vals = sub["asof"].to_numpy()
    _, day_starts = np.unique(asof_vals, return_index=True)
    day_ends = np.append(day_starts[1:], len(sub))
    n_dates = len(day_starts)
    avg_n_trad = float(len(sub) / max(1, n_dates))

    score = sub["score"].to_numpy(dtype=np.float64)
    ret20 = sub["fwd_ret_20d"].to_numpy(dtype=np.float64)
    ret40 = sub["fwd_ret_40d"].to_numpy(dtype=np.float64)
    ret60 = sub["fwd_ret_60d"].to_numpy(dtype=np.float64)
    alpha60 = sub["fwd_alpha_60d"].to_numpy(dtype=np.float64)
    radj60 = sub["risk_adj_60d"].to_numpy(dtype=np.float64)
    win60 = sub["win_60d"].to_numpy(dtype=np.float64)
    hs12_60 = sub["hs12_60d_num"].to_numpy(dtype=np.float64)
    sust60 = sub["sustained_60d_num"].to_numpy(dtype=np.float64)

    s_ok = np.isfinite(score)
    r20_ok = np.isfinite(ret20)
    r60_ok = np.isfinite(ret60)
    ra_ok = np.isfinite(radj60)

    ic20_list: List[float] = []
    ic60_list: List[float] = []
    icra_list: List[float] = []

    # Daily Top-20 and Top-30 accumulators + pooled pick lists for median
    t20_days: List[np.ndarray] = []
    t30_days: List[np.ndarray] = []
    t20_pool_20: List[np.ndarray] = []
    t20_pool_40: List[np.ndarray] = []
    t20_pool_60: List[np.ndarray] = []
    t30_pool_20: List[np.ndarray] = []
    t30_pool_40: List[np.ndarray] = []
    t30_pool_60: List[np.ndarray] = []

    # Decile accumulators: 10 buckets of per-day means + pooled ret60 for median
    dec_day_means: List[List[np.ndarray]] = [[] for _ in range(10)]
    dec_pool_ret60: List[List[np.ndarray]] = [[] for _ in range(10)]
    dec_obs_cnt = np.zeros(10, dtype=np.int64)

    def _corr_spearman(a: np.ndarray, b: np.ndarray) -> Optional[float]:
        if len(a) < 10:
            return None
        ra = rankdata(a, method="average")
        rb = rankdata(b, method="average")
        da = ra - ra.mean()
        db = rb - rb.mean()
        denom = float(np.sqrt(np.dot(da, da) * np.dot(db, db)))
        return float(np.dot(da, db) / denom) if denom > 1e-12 else None

    for s_i, e_i in zip(day_starts, day_ends):
        sl = slice(s_i, e_i)
        sc_d = score[sl]
        sok_d = s_ok[sl]

        # 1. Rank ICs
        m20 = sok_d & r20_ok[sl]
        if int(m20.sum()) >= 10:
            c20 = _corr_spearman(sc_d[m20], ret20[sl][m20])
            if c20 is not None:
                ic20_list.append(c20)

        m60 = sok_d & r60_ok[sl]
        n60 = int(m60.sum())
        if n60 >= 10:
            c60 = _corr_spearman(sc_d[m60], ret60[sl][m60])
            if c60 is not None:
                ic60_list.append(c60)

        mra = sok_d & ra_ok[sl]
        if int(mra.sum()) >= 10:
            cra = _corr_spearman(sc_d[mra], radj60[sl][mra])
            if cra is not None:
                icra_list.append(cra)

        if n60 == 0:
            continue

        # Because sub within each day is already sorted by ticker ascending:
        # - Stable mergesort on ``-sc_v`` orders by score DESC, tie-broken by ticker ASC!
        # - Stable mergesort on ``+sc_v`` orders by score ASC, tie-broken by ticker ASC!
        valid_idx = np.flatnonzero(m60)
        sc_v = sc_d[valid_idx]
        r20_v = ret20[sl][valid_idx]
        r40_v = ret40[sl][valid_idx]
        r60_v = ret60[sl][valid_idx]
        al60_v = alpha60[sl][valid_idx]
        w60_v = win60[sl][valid_idx]
        hs_v = hs12_60[sl][valid_idx]
        su_v = sust60[sl][valid_idx]

        desc_ord = np.argsort(-sc_v, kind="mergesort")
        k20 = desc_ord[:20]
        k30 = desc_ord[:30]

        t20_days.append(
            np.array(
                [
                    np.nanmean(r20_v[k20]),
                    np.nanmean(r40_v[k20]),
                    float(r60_v[k20].mean()),
                    np.nanmean(al60_v[k20]),
                    float(w60_v[k20].mean()),
                    np.nanmean(hs_v[k20]),
                    float(su_v[k20].mean()),
                ],
                dtype=np.float64,
            )
        )
        t20_pool_20.append(r20_v[k20])
        t20_pool_40.append(r40_v[k20])
        t20_pool_60.append(r60_v[k20])

        t30_days.append(
            np.array(
                [
                    np.nanmean(r20_v[k30]),
                    np.nanmean(r40_v[k30]),
                    float(r60_v[k30].mean()),
                    np.nanmean(al60_v[k30]),
                    float(w60_v[k30].mean()),
                    np.nanmean(hs_v[k30]),
                    float(su_v[k30].mean()),
                ],
                dtype=np.float64,
            )
        )
        t30_pool_20.append(r20_v[k30])
        t30_pool_40.append(r40_v[k30])
        t30_pool_60.append(r60_v[k30])

        if n60 >= 10:
            asc_ord = np.argsort(sc_v, kind="mergesort")
            dec_bins = np.clip((np.arange(n60) * 10) // n60, 0, 9)
            boundaries = np.flatnonzero(np.diff(dec_bins)) + 1
            starts_b = np.concatenate(([0], boundaries))
            ends_b = np.concatenate((boundaries, [n60]))
            for b_s, b_e in zip(starts_b, ends_b):
                d_idx = int(dec_bins[b_s])
                sel = asc_ord[b_s:b_e]
                dec_obs_cnt[d_idx] += len(sel)
                dec_pool_ret60[d_idx].append(r60_v[sel])
                dec_day_means[d_idx].append(
                    np.array(
                        [
                            float(sc_v[sel].mean()),
                            np.nanmean(r20_v[sel]),
                            np.nanmean(r40_v[sel]),
                            float(r60_v[sel].mean()),
                            np.nanmean(al60_v[sel]),
                            float(w60_v[sel].mean()),
                            np.nanmean(hs_v[sel]),
                            float(su_v[sel].mean()),
                        ],
                        dtype=np.float64,
                    )
                )

    def _ic_stats(vals: List[float]) -> tuple[float, float]:
        if not vals:
            return np.nan, np.nan
        arr = np.asarray(vals, dtype=np.float64)
        m = float(arr.mean())
        sd = float(arr.std(ddof=1)) if len(arr) > 1 else np.nan
        ir = m / sd if (np.isfinite(sd) and sd > 1e-12) else np.nan
        return m, ir

    ic20_m, ic20_ir = _ic_stats(ic20_list)
    ic60_m, ic60_ir = _ic_stats(ic60_list)
    icra_m, icra_ir = _ic_stats(icra_list)

    def _pack_topk(
        k: int,
        day_arrs: List[np.ndarray],
        p20: List[np.ndarray],
        p40: List[np.ndarray],
        p60: List[np.ndarray],
    ) -> Dict[str, float]:
        if not day_arrs:
            return {
                f"top{k}_ret_20d_mean": np.nan,
                f"top{k}_ret_20d_median": np.nan,
                f"top{k}_ret_40d_mean": np.nan,
                f"top{k}_ret_40d_median": np.nan,
                f"top{k}_ret_60d_mean": np.nan,
                f"top{k}_ret_60d_median": np.nan,
                f"top{k}_alpha_60d_mean": np.nan,
                f"top{k}_win_rate_60d": np.nan,
                f"top{k}_hit_hs12_60d": np.nan,
                f"top{k}_sustained_gain_60d": np.nan,
            }
        mat = np.vstack(day_arrs)
        means = np.nanmean(mat, axis=0)
        return {
            f"top{k}_ret_20d_mean": float(means[0]),
            f"top{k}_ret_20d_median": float(np.nanmedian(np.concatenate(p20))),
            f"top{k}_ret_40d_mean": float(means[1]),
            f"top{k}_ret_40d_median": float(np.nanmedian(np.concatenate(p40))),
            f"top{k}_ret_60d_mean": float(means[2]),
            f"top{k}_ret_60d_median": float(np.nanmedian(np.concatenate(p60))),
            f"top{k}_alpha_60d_mean": float(means[3]),
            f"top{k}_win_rate_60d": float(means[4]),
            f"top{k}_hit_hs12_60d": float(means[5]),
            f"top{k}_sustained_gain_60d": float(means[6]),
        }

    t20_dict = _pack_topk(20, t20_days, t20_pool_20, t20_pool_40, t20_pool_60)
    t30_dict = _pack_topk(30, t30_days, t30_pool_20, t30_pool_40, t30_pool_60)

    dec_rows: List[Dict[str, Any]] = []
    for d_idx in range(10):
        if not dec_day_means[d_idx]:
            continue
        dmat = np.vstack(dec_day_means[d_idx])
        dm = np.nanmean(dmat, axis=0)
        p60_all = np.concatenate(dec_pool_ret60[d_idx])
        dec_rows.append(
            {
                "formula": formula_name,
                "split": split_name,
                "decile": f"D{d_idx + 1}",
                "decile_num": d_idx + 1,
                "n_dates": int(len(dmat)),
                "n_obs": int(dec_obs_cnt[d_idx]),
                "score_mean": float(dm[0]),
                "fwd_ret_20d_mean": float(dm[1]),
                "fwd_ret_40d_mean": float(dm[2]),
                "fwd_ret_60d_mean": float(dm[3]),
                "fwd_ret_60d_median": float(np.nanmedian(p60_all)),
                "fwd_alpha_60d_mean": float(dm[4]),
                "win_rate_60d": float(dm[5]),
                "hit_hs12_60d_rate": float(dm[6]),
                "sustained_gain_60d_rate": float(dm[7]),
            }
        )
    dec_df = pd.DataFrame(dec_rows)

    d10_minus_d1 = np.nan
    dec_mono_rho = np.nan
    if not dec_df.empty and len(dec_df) >= 2:
        if 1 in set(dec_df["decile_num"]) and 10 in set(dec_df["decile_num"]):
            r_d10 = float(dec_df.loc[dec_df["decile_num"] == 10, "fwd_ret_60d_mean"].iloc[0])
            r_d1 = float(dec_df.loc[dec_df["decile_num"] == 1, "fwd_ret_60d_mean"].iloc[0])
            d10_minus_d1 = r_d10 - r_d1
        if dec_df["fwd_ret_60d_mean"].nunique(dropna=True) > 1:
            dec_mono_rho = float(
                dec_df["decile_num"].corr(dec_df["fwd_ret_60d_mean"], method="spearman")
            )

    summary_row = {
        "formula": formula_name,
        "split": split_name,
        "n_dates": n_dates,
        "avg_n_tradeable": round(avg_n_trad, 1),
        "ic_20d_mean": ic20_m,
        "ic_20d_ir": ic20_ir,
        "ic_60d_mean": ic60_m,
        "ic_60d_ir": ic60_ir,
        "ic_risk_adj_60d_mean": icra_m,
        "ic_risk_adj_60d_ir": icra_ir,
        **t20_dict,
        **t30_dict,
        "d10_minus_d1_ret_60d": d10_minus_d1,
        "decile_monotonicity_rho": dec_mono_rho,
    }
    return summary_row, dec_df


def _compute_prod_bands(prod_df: pd.DataFrame, splits: Sequence[str]) -> pd.DataFrame:
    """Absolute score band breakdown for ``prod_alive_pullback_v5``."""
    rows: List[Dict[str, Any]] = []
    for sp in splits:
        sub = prod_df.loc[
            (prod_df["split"] == sp)
            & prod_df["score"].notna()
            & np.isfinite(prod_df["score"])
            & prod_df["fwd_ret_60d"].notna()
        ]
        total_n = len(sub)
        n_dates_total = max(1, int(sub["asof"].nunique()))
        if total_n == 0:
            continue
        sc = sub["score"].to_numpy(dtype=np.float64)
        for order_idx, label, lo, hi in PROD_SCORE_BANDS:
            mask = (sc >= lo) & (sc < hi)
            bsub = sub.loc[mask]
            n_obs = len(bsub)
            if n_obs == 0:
                rows.append(
                    {
                        "split": sp,
                        "band_order": order_idx,
                        "band": label,
                        "n_obs": 0,
                        "pct_of_universe": 0.0,
                        "avg_stocks_per_date": 0.0,
                        "score_mean": np.nan,
                        "fwd_ret_20d_mean": np.nan,
                        "fwd_ret_40d_mean": np.nan,
                        "fwd_ret_60d_mean": np.nan,
                        "fwd_ret_60d_median": np.nan,
                        "fwd_alpha_60d_mean": np.nan,
                        "win_rate_60d": np.nan,
                        "hit_hs12_60d_rate": np.nan,
                        "sustained_gain_60d_rate": np.nan,
                    }
                )
                continue
            rows.append(
                {
                    "split": sp,
                    "band_order": order_idx,
                    "band": label,
                    "n_obs": int(n_obs),
                    "pct_of_universe": float(n_obs / total_n),
                    "avg_stocks_per_date": float(n_obs / n_dates_total),
                    "score_mean": float(bsub["score"].mean()),
                    "fwd_ret_20d_mean": float(bsub["fwd_ret_20d"].mean()),
                    "fwd_ret_40d_mean": float(bsub["fwd_ret_40d"].mean()),
                    "fwd_ret_60d_mean": float(bsub["fwd_ret_60d"].mean()),
                    "fwd_ret_60d_median": float(bsub["fwd_ret_60d"].median()),
                    "fwd_alpha_60d_mean": float(bsub["fwd_alpha_60d"].mean()),
                    "win_rate_60d": float(bsub["win_60d"].mean()),
                    "hit_hs12_60d_rate": float(bsub["hs12_60d_num"].mean()),
                    "sustained_gain_60d_rate": float(bsub["sustained_60d_num"].mean()),
                }
            )
    return pd.DataFrame(rows)


def evaluate_panel(
    panel: pd.DataFrame,
    *,
    unlock_test: bool = False,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    formula_names: Optional[Sequence[str]] = None,
) -> Dict[str, pd.DataFrame]:
    """Evaluate all candidate formulas on ``tradeable == True`` and write Step 1 CSVs."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    audit_path = output_dir / "test_unlock_audit.jsonl"

    sealed = assign_split_and_seal(
        panel, unlock_test=unlock_test, audit_log_path=audit_path
    )
    if sealed["tradeable"].dtype == bool:
        trad = sealed.loc[sealed["tradeable"]].copy()
    else:
        trad_mask = sealed["tradeable"].map(coerce_tradeable).astype(bool)
        trad = sealed.loc[trad_mask].copy()

    # Sort once by (asof, ticker) ascending so all per-day tie-breaking is deterministic
    trad = trad.sort_values(["asof", "ticker"], ascending=[True, True]).reset_index(drop=True)

    ret60_arr = trad["fwd_ret_60d"].to_numpy(dtype=np.float64)
    mae_arr = np.abs(trad["mae_low_60d"].to_numpy(dtype=np.float64))
    mae_denom = np.where(np.isnan(mae_arr), np.nan, np.maximum(mae_arr, 0.05))
    trad["risk_adj_60d"] = ret60_arr / mae_denom

    win_arr = np.where(np.isnan(ret60_arr), np.nan, (ret60_arr > 0.0).astype(np.float64))
    trad["win_60d"] = win_arr

    hs_bool, hs_na = _bool_array_notna(trad["hit_hs12_60d"])
    trad["hs12_60d_num"] = np.where(hs_na, np.nan, hs_bool.astype(np.float64))

    if "sustained_gain_60d" in trad.columns:
        su_bool, _ = _bool_array_notna(trad["sustained_gain_60d"])
    else:
        su_bool = (ret60_arr >= SUSTAINED_GAIN_MIN_RET) & (~hs_bool)
    trad["sustained_60d_num"] = np.where(np.isnan(ret60_arr), np.nan, su_bool.astype(np.float64))

    score_map = score_all_formulas(trad, formula_names=formula_names)
    splits = ["train", "val"] + (["test"] if unlock_test and (trad["split"] == "test").any() else [])

    summary_rows: List[Dict[str, Any]] = []
    decile_frames: List[pd.DataFrame] = []

    eval_cols = [
        "asof",
        "ticker",
        "split",
        "fwd_ret_20d",
        "fwd_ret_40d",
        "fwd_ret_60d",
        "fwd_alpha_60d",
        "risk_adj_60d",
        "win_60d",
        "hs12_60d_num",
        "sustained_60d_num",
    ]
    base_eval = trad[eval_cols].copy()
    split_masks = {sp: (base_eval["split"] == sp).to_numpy() for sp in splits}

    for fname, fseries in score_map.items():
        base_eval["score"] = fseries.to_numpy(dtype=np.float64)
        for sp in splits:
            sub = base_eval.loc[split_masks[sp]]
            if sub.empty:
                continue
            s_row, d_df = _evaluate_split_fast(fname, sp, sub)
            summary_rows.append(s_row)
            if not d_df.empty:
                decile_frames.append(d_df)

    summary_df = pd.DataFrame(summary_rows)
    deciles_df = (
        pd.concat(decile_frames, ignore_index=True) if decile_frames else pd.DataFrame()
    )

    if "prod_alive_pullback_v5" in score_map:
        base_eval["score"] = score_map["prod_alive_pullback_v5"].to_numpy(dtype=np.float64)
        bands_df = _compute_prod_bands(base_eval, splits)
    else:
        bands_df = pd.DataFrame()

    summary_csv = output_dir / "step1_baseline_summary.csv"
    decile_csv = output_dir / "step1_decile_monotonicity.csv"
    band_csv = output_dir / "step1_prod_band_breakdown.csv"

    summary_df.to_csv(summary_csv, index=False)
    deciles_df.to_csv(decile_csv, index=False)
    bands_df.to_csv(band_csv, index=False)

    return {
        "summary": summary_df,
        "deciles": deciles_df,
        "bands": bands_df,
    }


def _print_terminal_report(results: Dict[str, pd.DataFrame], elapsed: float, unlocked: bool) -> None:
    summary = results["summary"]
    bands = results["bands"]
    lock_tag = "UNLOCKED (WARNING: OOS TEST EXPOSED)" if unlocked else "SEALED (2023+ OOS LOCKED)"
    print(f"\n=== FMS Research Harness Step 1 ({elapsed:.2f}s) | Test: {lock_tag} ===")

    if not summary.empty:
        disp_cols = [
            "formula",
            "split",
            "n_dates",
            "avg_n_tradeable",
            "ic_20d_mean",
            "ic_60d_mean",
            "ic_risk_adj_60d_mean",
            "top20_ret_60d_mean",
            "top20_alpha_60d_mean",
            "top20_win_rate_60d",
            "top20_hit_hs12_60d",
            "top20_sustained_gain_60d",
            "d10_minus_d1_ret_60d",
            "decile_monotonicity_rho",
        ]
        keep = [c for c in disp_cols if c in summary.columns]
        for sp in summary["split"].unique():
            print(f"\n--- [{sp.upper()}] Baseline Formula Comparison (tradeable == True) ---")
            sub = summary.loc[summary["split"] == sp, keep].copy()
            with pd.option_context(
                "display.max_columns", 30,
                "display.width", 220,
                "display.float_format", lambda x: f"{x:.4f}",
            ):
                print(sub.to_string(index=False))

    if not bands.empty:
        print("\n--- [prod_alive_pullback_v5] Absolute Score Band Breakdown ---")
        with pd.option_context(
            "display.max_columns", 25,
            "display.width", 220,
            "display.float_format", lambda x: f"{x:.4f}",
        ):
            print(bands.to_string(index=False))


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Evaluate baseline FMS formulas on research_panel.parquet")
    ap.add_argument("--panel", default=str(DEFAULT_PANEL_PATH))
    ap.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR))
    ap.add_argument(
        "--formulas",
        nargs="*",
        default=None,
        choices=list(BASELINE_FORMULAS.keys()),
        help="Optional subset of formulas (default: all 7 baselines)",
    )
    ap.add_argument(
        "--unlock-test",
        action="store_true",
        help="Explicitly unseal 2023+ Out-of-Sample Test fold (keep OFF until final Step 3)",
    )
    args = ap.parse_args(argv)

    t0 = time.perf_counter()
    panel_path = Path(args.panel)
    if not panel_path.exists():
        raise FileNotFoundError(
            f"Research panel not found at {panel_path}. Run `python -m research.fms_lab.build_panel` first."
        )

    # PyArrow row-group + column pushdown: filter tradeable==True & seal 2023+ directly at Parquet read time!
    import pyarrow.parquet as pq

    pq_filters: List[tuple] = [("tradeable", "==", True)]
    if not args.unlock_test:
        pq_filters.append(("asof", "<", pd.Timestamp(TEST_START)))

    avail_cols = set(pq.read_schema(panel_path).names)
    want_cols = [
        c
        for c in dict.fromkeys(
            [
                "asof",
                "ticker",
                "tradeable",
                *REQUIRED_FORMULA_COLUMNS,
                "fwd_ret_20d",
                "fwd_ret_40d",
                "fwd_ret_60d",
                "fwd_alpha_60d",
                "mae_low_60d",
                "hit_hs12_60d",
                "sustained_gain_60d",
            ]
        )
        if c in avail_cols
    ]
    panel = pd.read_parquet(panel_path, columns=want_cols, filters=pq_filters)
    results = evaluate_panel(
        panel,
        unlock_test=bool(args.unlock_test),
        output_dir=Path(args.output_dir),
        formula_names=args.formulas,
    )
    elapsed = time.perf_counter() - t0
    _print_terminal_report(results, elapsed, unlocked=bool(args.unlock_test))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
