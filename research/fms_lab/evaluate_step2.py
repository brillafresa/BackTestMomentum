"""Step 2: per-feature cross-sectional diagnostics + nonlinear heuristic candidate evaluation.

Reads ``research_panel.parquet`` as-is (no rebuild). Train 2018-2020 vs Validation 2021-2022 only;
the 2023+ Test fold is stripped at Parquet read time unless ``--unlock-test`` is passed.
"""

from __future__ import annotations

import argparse
from concurrent.futures import Executor, ProcessPoolExecutor
import os
from pathlib import Path
import time
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from research.fms_lab import DEFAULT_OUTPUT_DIR, DEFAULT_PANEL_PATH, TEST_START
from research.fms_lab.evaluate_formulas import assign_split_and_seal
from research.fms_lab.step2_engine import add_derived_targets, submit_matrix, warmup
from research.fms_lab.step2_formulas import STEP2_FORMULAS, score_step2_formulas
from src.logic.fms_features import FEATURE_DIRECTION
from src.logic.tradeable import coerce_tradeable

EXCLUDED_PREFIXES = ("fwd_", "mae_", "mfe_", "hit_", "sustained_", "entry_", "post_entry_")
EXCLUDED_COLUMNS = {
    "asof",
    "ticker",
    "region",
    "tradeable",
    "filter_status",
    "split",
    "risk_adj_60d",
    "win_60d",
    "hs12_60d_num",
    "sustained_60d_num",
}
SKIP_LOAD_COLUMNS = {"filter_status", "entry_date"}
TARGET_LOAD_COLUMNS = {
    "fwd_ret_20d",
    "fwd_ret_40d",
    "fwd_ret_60d",
    "fwd_alpha_60d",
    "mae_low_60d",
    "hit_hs12_60d",
    "sustained_gain_60d",
}
SIGN_MIN_ABS_IC = 0.01
N_JOBS = max(1, min(5, (os.cpu_count() or 2) - 1))
FEATURE_CHUNKS = 8
FORMULA_CHUNKS = 4
PARALLEL_MIN_ROWS = 100_000

DIAG_CSV = "step2_feature_diagnostics.csv"
SUMMARY_CSV = "step2_nonlinear_summary.csv"
DECILE_CSV = "step2_nonlinear_deciles.csv"


def feature_columns(df: pd.DataFrame) -> List[str]:
    cols: List[str] = []
    for c in df.columns:
        if c in EXCLUDED_COLUMNS or c.startswith(EXCLUDED_PREFIXES):
            continue
        if pd.api.types.is_bool_dtype(df[c]) or not pd.api.types.is_numeric_dtype(df[c]):
            continue
        cols.append(c)
    return cols


def _prepare_tradeable(panel: pd.DataFrame, *, unlock_test: bool, output_dir: Path) -> pd.DataFrame:
    sealed = assign_split_and_seal(
        panel, unlock_test=unlock_test, audit_log_path=output_dir / "test_unlock_audit.jsonl"
    )
    if sealed["tradeable"].dtype == bool:
        trad = sealed.loc[sealed["tradeable"]]
    else:
        trad = sealed.loc[sealed["tradeable"].map(coerce_tradeable).astype(bool)]
    if _is_sorted_by_asof_ticker(trad):
        trad = trad.reset_index(drop=True)
    else:
        trad = trad.sort_values(["asof", "ticker"], ascending=[True, True]).reset_index(drop=True)
    return add_derived_targets(trad, inplace=True)


def _is_sorted_by_asof_ticker(df: pd.DataFrame) -> bool:
    a = df["asof"].to_numpy()
    t = df["ticker"].to_numpy()
    if len(a) < 2:
        return True
    same = a[1:] == a[:-1]
    return bool((a[1:] >= a[:-1]).all() and (t[1:][same] > t[:-1][same]).all())


def _submit_feature_diagnostics(
    executor: Optional[Executor], trad: pd.DataFrame, splits: List[str]
) -> Callable[[], pd.DataFrame]:
    feats = feature_columns(trad)
    X = trad[feats].to_numpy(dtype=np.float64)
    collect = submit_matrix(
        executor,
        trad,
        X,
        feats,
        splits,
        with_topk=False,
        full_deciles=False,
        n_chunks=FEATURE_CHUNKS if executor is not None else 1,
    )
    return lambda: _finish_feature_diagnostics(*collect())


def _finish_feature_diagnostics(summary: pd.DataFrame, deciles: pd.DataFrame) -> pd.DataFrame:
    if summary.empty:
        return pd.DataFrame()

    def _dec_hit(num: int) -> pd.Series:
        sub = deciles.loc[deciles["decile_num"] == num, ["name", "split", "hit_hs12_60d_rate"]]
        return sub.set_index(["name", "split"])["hit_hs12_60d_rate"]

    diag = summary.rename(columns={"name": "feature", "d10_minus_d1_ret_60d": "d10_minus_d1_60d"})
    keys = pd.MultiIndex.from_frame(diag[["feature", "split"]])
    diag["d10_hit_hs12_60d"] = _dec_hit(10).reindex(keys).to_numpy()
    diag["d1_hit_hs12_60d"] = _dec_hit(1).reindex(keys).to_numpy()
    diag["feature_direction"] = diag["feature"].map(FEATURE_DIRECTION)

    wide = diag.pivot(index="feature", columns="split", values="ic_60d_mean")
    tr = wide["train"] if "train" in wide else pd.Series(np.nan, index=wide.index)
    va = wide["val"] if "val" in wide else pd.Series(np.nan, index=wide.index)
    both_big = (tr.abs() >= SIGN_MIN_ABS_IC) & (va.abs() >= SIGN_MIN_ABS_IC)
    consistent = both_big & (np.sign(tr) == np.sign(va))
    flip = (np.sign(tr) * np.sign(va)) < 0
    diag["sign_consistent_ic60"] = diag["feature"].map(consistent).fillna(False).astype(bool)
    diag["sign_flip_ic60"] = diag["feature"].map(flip).fillna(False).astype(bool)

    cols = [
        "feature",
        "split",
        "ic_20d_mean",
        "ic_60d_mean",
        "ic_60d_ir",
        "ic_risk_adj_60d_mean",
        "ic_risk_adj_60d_ir",
        "d10_minus_d1_60d",
        "d10_hit_hs12_60d",
        "d1_hit_hs12_60d",
        "feature_direction",
        "sign_consistent_ic60",
        "sign_flip_ic60",
    ]
    return diag[cols]


def _submit_formula_eval(
    executor: Optional[Executor], trad: pd.DataFrame, splits: List[str]
) -> Callable[[], Tuple[pd.DataFrame, pd.DataFrame]]:
    scores = score_step2_formulas(trad)
    names = list(scores)
    X = np.column_stack([scores[n].to_numpy(dtype=np.float64) for n in names])
    collect = submit_matrix(
        executor,
        trad,
        X,
        names,
        splits,
        with_topk=True,
        n_chunks=FORMULA_CHUNKS if executor is not None else 1,
    )

    def _finish() -> Tuple[pd.DataFrame, pd.DataFrame]:
        summary, deciles = collect()
        return (
            summary.rename(columns={"name": "formula"}),
            deciles.rename(columns={"name": "formula"}),
        )

    return _finish


def run_step2(
    panel: pd.DataFrame,
    *,
    unlock_test: bool = False,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    executor: Optional[Executor] = None,
) -> Dict[str, pd.DataFrame]:
    """Write the 3 Step 2 CSVs. ``executor`` (process pool) changes speed; results match to ~1e-16."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    trad = _prepare_tradeable(panel, unlock_test=unlock_test, output_dir=output_dir)
    splits = ["train", "val"] + (["test"] if unlock_test and (trad["split"] == "test").any() else [])

    diag_job = _submit_feature_diagnostics(executor, trad, splits)
    formula_job = _submit_formula_eval(executor, trad, splits)
    summary, deciles = formula_job()
    diag = diag_job()

    diag.to_csv(output_dir / DIAG_CSV, index=False)
    summary.to_csv(output_dir / SUMMARY_CSV, index=False)
    deciles.to_csv(output_dir / DECILE_CSV, index=False)
    return {"diagnostics": diag, "summary": summary, "deciles": deciles}


def _side_by_side(summary: pd.DataFrame, metrics: List[str]) -> pd.DataFrame:
    tr = summary.loc[summary["split"] == "train"].set_index("formula")
    va = summary.loc[summary["split"] == "val"].set_index("formula")
    out = pd.DataFrame(index=va.index)
    for m in metrics:
        out[f"V:{m}"] = va[m]
        out[f"T:{m}"] = tr[m].reindex(va.index)
    return out


def _print_report(results: Dict[str, pd.DataFrame], elapsed: float, unlocked: bool) -> None:
    lock_tag = "UNLOCKED (WARNING: OOS EXPOSED)" if unlocked else "SEALED (2023+ OOS locked)"
    print(f"\n=== FMS Step 2 ({elapsed:.2f}s) | Test: {lock_tag} | V = Val 2021-22, T = Train 2018-20 ===")
    fmt = {
        "display.max_columns": 40,
        "display.width": 240,
        "display.float_format": lambda x: f"{x:.4f}",
    }

    diag = results["diagnostics"]
    if not diag.empty:
        wide = diag.pivot(index="feature", columns="split", values="ic_60d_mean")
        flags = diag.drop_duplicates("feature").set_index("feature")
        tbl = pd.DataFrame(
            {
                "V:ic60": wide.get("val"),
                "T:ic60": wide.get("train"),
                "dir": flags["feature_direction"],
            }
        )
        cons = tbl.loc[flags["sign_consistent_ic60"].reindex(tbl.index).fillna(False)].copy()
        cons["min_abs"] = np.minimum(cons["V:ic60"].abs(), cons["T:ic60"].abs())
        flip = tbl.loc[flags["sign_flip_ic60"].reindex(tbl.index).fillna(False)].copy()
        flip["gap"] = (flip["V:ic60"] - flip["T:ic60"]).abs()
        with pd.option_context(*[x for kv in fmt.items() for x in kv]):
            print(f"\n--- Feature IC60 sign-consistent (|IC|>={SIGN_MIN_ABS_IC}) : {len(cons)} of {len(tbl)} ---")
            print(cons.sort_values("min_abs", ascending=False).head(15).to_string())
            print(f"\n--- Feature IC60 sign-flip Train vs Val : {len(flip)} ---")
            print(flip.sort_values("gap", ascending=False).head(15).to_string())

    summary = results["summary"]
    if summary.empty or not {"train", "val"} <= set(summary["split"]):
        return
    perf = _side_by_side(
        summary,
        ["ic_risk_adj_60d_mean", "ic_60d_mean", "top20_ret_60d_mean", "top20_alpha_60d_mean",
         "top20_hit_hs12_60d", "top20_sustained_gain_60d"],
    )
    order = perf.sort_values("V:ic_risk_adj_60d_mean", ascending=False).index
    health = _side_by_side(summary, ["top20_weekly_turnover", "top20_avg_vol60"])
    va = summary.loc[summary["split"] == "val"].set_index("formula")
    for tag in ("us", "kr", "hk", "other"):
        health[f"V:{tag}"] = va[f"top20_{tag}_pct"]
    perf.columns = [c.replace("_mean", "").replace("top20_", "t20_") for c in perf.columns]
    health.columns = [c.replace("top20_", "t20_") for c in health.columns]
    with pd.option_context(*[x for kv in fmt.items() for x in kv]):
        print("\n--- Formulas sorted by V:ic_risk_adj_60d (no winner declared; Step 3 decides on sealed OOS) ---")
        print(perf.loc[order].to_string())
        print("\n--- Top-20 health (turnover / raw Vol60 / Val market mix) ---")
        print(health.loc[order].to_string())


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="FMS Step 2 feature diagnostics + nonlinear candidates")
    ap.add_argument("--panel", default=str(DEFAULT_PANEL_PATH))
    ap.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR))
    ap.add_argument(
        "--unlock-test",
        action="store_true",
        help="Explicitly unseal the 2023+ OOS Test fold (keep OFF until Step 3)",
    )
    ap.add_argument(
        "--jobs",
        type=int,
        default=N_JOBS,
        help=f"Worker processes for large panels (>= {PARALLEL_MIN_ROWS:,} rows); 1 = sequential",
    )
    args = ap.parse_args(argv)

    t0 = time.perf_counter()
    panel_path = Path(args.panel)
    if not panel_path.exists():
        raise FileNotFoundError(
            f"Research panel not found at {panel_path}. Run `python -m research.fms_lab.build_panel` first."
        )

    import pyarrow.parquet as pq

    pool: Optional[ProcessPoolExecutor] = None
    if args.jobs > 1 and pq.read_metadata(panel_path).num_rows >= PARALLEL_MIN_ROWS:
        pool = ProcessPoolExecutor(max_workers=args.jobs)
        for _ in range(args.jobs):
            pool.submit(warmup)
    try:
        filters: List[tuple] = [("tradeable", "==", True)]
        if not args.unlock_test:
            filters.append(("asof", "<", pd.Timestamp(TEST_START)))
        cols = [
            c
            for c in pq.read_schema(panel_path).names
            if c not in SKIP_LOAD_COLUMNS
            and (not c.startswith(EXCLUDED_PREFIXES) or c in TARGET_LOAD_COLUMNS)
        ]
        panel = pd.read_parquet(panel_path, columns=cols, filters=filters)
        results = run_step2(
            panel,
            unlock_test=bool(args.unlock_test),
            output_dir=Path(args.output_dir),
            executor=pool,
        )
    finally:
        if pool is not None:
            pool.shutdown(wait=True, cancel_futures=True)
    _print_report(results, time.perf_counter() - t0, unlocked=bool(args.unlock_test))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
