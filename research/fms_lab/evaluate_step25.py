"""Step 2.5 evaluator: 0-preserving regime-invariant FMS candidates + 5-year (2018-2022) breakdown.

Reads ``research_panel.parquet`` read-only (~22 columns) and reuses ``step2_engine.py``:
  1. ``logs/fms_lab/step25_nonlinear_summary.csv``  (train 2018-20, val 2021-22 + 5Y robustness)
  2. ``logs/fms_lab/step25_yearly_breakdown.csv``   (independent 2018..2022 metrics vs VOO & base_sharpe_3m)
  3. ``logs/fms_lab/step25_nonlinear_deciles.csv``  (D1..D10 monotonicity across train & val)

``2023+`` OOS Test rows are stripped at Parquet read time unless ``--unlock-test`` is passed.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import time
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from research.fms_lab import DEFAULT_OUTPUT_DIR, DEFAULT_PANEL_PATH, TEST_START
from research.fms_lab.evaluate_formulas import assign_split_and_seal
from research.fms_lab.step25_formulas import (
    REQUIRED_STEP25_COLUMNS,
    STEP25_FORMULAS,
    score_step25_formulas,
)
from research.fms_lab.step2_engine import add_derived_targets, evaluate_matrix
from src.logic.tradeable import coerce_tradeable

FIVE_YEARS = ("2018", "2019", "2020", "2021", "2022")
# Sealed OOS years; their yearly rows are produced ONLY when --unlock-test is on.
OOS_YEARS = ("2023", "2024", "2025", "2026")
BASE3M_NAME = "base_sharpe_3m"

SUMMARY_CSV = "step25_nonlinear_summary.csv"
YEARLY_CSV = "step25_yearly_breakdown.csv"
DECILE_CSV = "step25_nonlinear_deciles.csv"

TARGET_COLUMNS = (
    "fwd_ret_20d",
    "fwd_ret_40d",
    "fwd_ret_60d",
    "fwd_alpha_60d",
    "mae_low_60d",
    "hit_hs12_60d",
    "sustained_gain_60d",
)


def _is_sorted_by_asof_ticker(df: pd.DataFrame) -> bool:
    if len(df) < 2:
        return True
    a = df["asof"].to_numpy()
    t = df["ticker"].to_numpy()
    same = a[1:] == a[:-1]
    return bool((a[1:] >= a[:-1]).all() and (t[1:][same] > t[:-1][same]).all())


def _validate_formulas(formulas: Optional[Sequence[str]]) -> List[str]:
    """Return a de-duplicated, order-preserving formula list; reject names outside the registry."""
    if not formulas:
        return list(STEP25_FORMULAS)
    names = list(dict.fromkeys(f.strip() for f in formulas if f and f.strip()))
    unknown = [n for n in names if n not in STEP25_FORMULAS]
    if unknown:
        raise ValueError(f"Unknown formula name(s): {unknown}. Valid: {list(STEP25_FORMULAS)}")
    return names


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


def _compute_annual_voo_ret60(trad: pd.DataFrame, years: List[str]) -> Dict[int, float]:
    """Exact date-matched annual VOO 60d forward KRW return (``fwd_ret_60d - fwd_alpha_60d``)."""
    valid = trad.loc[trad["fwd_ret_60d"].notna() & trad["fwd_alpha_60d"].notna(), ["asof", "fwd_ret_60d", "fwd_alpha_60d"]]
    if valid.empty:
        return {}
    by_day = (
        valid.assign(voo=valid["fwd_ret_60d"] - valid["fwd_alpha_60d"])
        .groupby("asof", sort=True)["voo"]
        .first()
    )
    yr_series = by_day.index.year.astype(str)
    out: Dict[int, float] = {}
    for y in years:
        sub = by_day.loc[yr_series == y]
        if len(sub):
            out[int(y)] = float(sub.mean())
    return out


def _build_yearly_breakdown(
    trad: pd.DataFrame,
    X: np.ndarray,
    names: List[str],
    *,
    unlock_test: bool = False,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Evaluate each year independently; 5-year aggregates always cover 2018..2022 only.

    With ``unlock_test`` the sealed ``OOS_YEARS`` (2023..2026) are also emitted as yearly rows,
    with their own ``*_oos`` aggregates. The ``*_5y`` / ``worst_year_*`` columns never change.
    """
    yr_str = trad["asof"].dt.year.astype(str)
    candidate_years = FIVE_YEARS + (OOS_YEARS if unlock_test else ())
    present_years = [y for y in candidate_years if (yr_str == y).any()]
    if not present_years:
        return pd.DataFrame(), pd.DataFrame(), pd.DataFrame()

    year_view = trad.assign(split=yr_str.to_numpy())
    yr_summary, _ = evaluate_matrix(
        year_view, X, names, present_years, with_topk=True, full_deciles=False
    )
    if yr_summary.empty:
        return pd.DataFrame(), pd.DataFrame(), pd.DataFrame()

    yearly = yr_summary.rename(columns={"name": "formula", "split": "year"}).copy()
    yearly["year"] = yearly["year"].astype(int)

    voo_map = _compute_annual_voo_ret60(trad, present_years)
    yearly["voo_ret_60d_mean"] = yearly["year"].map(voo_map)
    yearly["beat_voo_ret60"] = (
        yearly["top20_ret_60d_mean"] > yearly["voo_ret_60d_mean"]
    ).fillna(False).astype(bool)

    if BASE3M_NAME in set(yearly["formula"]):
        b3 = yearly.loc[yearly["formula"] == BASE3M_NAME].set_index("year")
        b3_ic = yearly["year"].map(b3["ic_risk_adj_60d_mean"])
        b3_ret = yearly["year"].map(b3["top20_ret_60d_mean"])
        not_self = yearly["formula"] != BASE3M_NAME
        yearly["beat_base3m_ic_radj"] = (
            not_self & (yearly["ic_risk_adj_60d_mean"] > b3_ic)
        ).fillna(False).astype(bool)
        yearly["beat_base3m_ret60"] = (
            not_self & (yearly["top20_ret_60d_mean"] > b3_ret)
        ).fillna(False).astype(bool)
    else:
        yearly["beat_base3m_ic_radj"] = False
        yearly["beat_base3m_ret60"] = False

    def _aggregate(year_set: Sequence[int], suffix: str, wins: str) -> pd.DataFrame:
        rows: List[Dict[str, object]] = []
        pool = yearly.loc[yearly["year"].isin(list(year_set))]
        for fname in names:
            grp = pool.loc[pool["formula"] == fname]
            if grp.empty:
                continue
            ic_idx = grp["ic_risk_adj_60d_mean"].idxmin()
            ret_idx = grp["top20_ret_60d_mean"].idxmin()
            if suffix == "5y":
                rows.append(
                    {
                        "formula": fname,
                        f"years_beat_voo_{wins}": int(grp["beat_voo_ret60"].sum()),
                        f"years_beat_base3m_ic_radj_{wins}": int(grp["beat_base3m_ic_radj"].sum()),
                        f"years_beat_base3m_ret60_{wins}": int(grp["beat_base3m_ret60"].sum()),
                        "worst_year_ic_risk_adj_60d": float(grp["ic_risk_adj_60d_mean"].min()),
                        "worst_ic_year": int(grp.loc[ic_idx, "year"]) if pd.notna(ic_idx) else -1,
                        "worst_year_top20_ret_60d": float(grp["top20_ret_60d_mean"].min()),
                        "worst_ret_year": int(grp.loc[ret_idx, "year"]) if pd.notna(ret_idx) else -1,
                        "worst_year_top20_alpha_60d": float(grp["top20_alpha_60d_mean"].min()),
                    }
                )
            else:
                rows.append(
                    {
                        "formula": fname,
                        "years_beat_voo_oos": int(grp["beat_voo_ret60"].sum()),
                        "years_beat_base3m_ic_radj_oos": int(grp["beat_base3m_ic_radj"].sum()),
                        "years_beat_base3m_ret60_oos": int(grp["beat_base3m_ret60"].sum()),
                        "worst_year_ic_risk_adj_60d_oos": float(grp["ic_risk_adj_60d_mean"].min()),
                        "worst_ic_year_oos": int(grp.loc[ic_idx, "year"]) if pd.notna(ic_idx) else -1,
                        "worst_year_top20_ret_60d_oos": float(grp["top20_ret_60d_mean"].min()),
                        "worst_ret_year_oos": int(grp.loc[ret_idx, "year"]) if pd.notna(ret_idx) else -1,
                        "worst_year_top20_alpha_60d_oos": float(grp["top20_alpha_60d_mean"].min()),
                    }
                )
        return pd.DataFrame(rows)

    agg_df = _aggregate([int(y) for y in FIVE_YEARS], "5y", "5y")
    yearly = yearly.merge(agg_df, on="formula", how="left")

    agg_oos = pd.DataFrame()
    if unlock_test:
        oos_years = [int(y) for y in OOS_YEARS if y in present_years]
        agg_oos = _aggregate(oos_years, "oos", "oos")
        if not agg_oos.empty:
            yearly = yearly.merge(agg_oos, on="formula", how="left")
        # Flag the latest (calendar-incomplete) year, e.g. 2026 = Jan..May only.
        last_asof = trad["asof"].max()
        last_year = int(last_asof.year)
        yearly["is_partial_year"] = (yearly["year"] == last_year) & (
            last_asof < pd.Timestamp(year=last_year, month=12, day=15)
        )

    ordered_cols = [
        "formula",
        "year",
        "n_dates",
        "avg_n_tradeable",
        "ic_20d_mean",
        "ic_60d_mean",
        "ic_risk_adj_60d_mean",
        "top20_ret_60d_mean",
        "top20_ret_60d_median",
        "top20_alpha_60d_mean",
        "voo_ret_60d_mean",
        "top20_win_rate_60d",
        "top20_hit_hs12_60d",
        "top20_sustained_gain_60d",
        "top20_weekly_turnover",
        "top20_avg_vol60",
        "top20_us_pct",
        "top20_kr_pct",
        "top20_hk_pct",
        "beat_voo_ret60",
        "beat_base3m_ic_radj",
        "beat_base3m_ret60",
        "years_beat_voo_5y",
        "years_beat_base3m_ic_radj_5y",
        "years_beat_base3m_ret60_5y",
        "worst_year_ic_risk_adj_60d",
        "worst_ic_year",
        "worst_year_top20_ret_60d",
        "worst_ret_year",
        "worst_year_top20_alpha_60d",
    ]
    if unlock_test:
        ordered_cols.insert(ordered_cols.index("n_dates") + 1, "is_partial_year")
        ordered_cols += [c for c in agg_oos.columns if c != "formula"]
    keep = [c for c in ordered_cols if c in yearly.columns]
    yearly = yearly.loc[:, keep].sort_values(["formula", "year"]).reset_index(drop=True)
    # Restore canonical formula order
    f_order = {n: i for i, n in enumerate(names)}
    yearly["_ord"] = yearly["formula"].map(f_order)
    yearly = yearly.sort_values(["_ord", "year"]).drop(columns=["_ord"]).reset_index(drop=True)
    return yearly, agg_df, agg_oos


def run_step25(
    panel: pd.DataFrame,
    *,
    unlock_test: bool = False,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    formulas: Optional[Sequence[str]] = None,
) -> Dict[str, pd.DataFrame]:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    trad = _prepare_tradeable(panel, unlock_test=unlock_test, output_dir=output_dir)
    splits = ["train", "val"] + (["test"] if unlock_test and (trad["split"] == "test").any() else [])

    scores = score_step25_formulas(trad, list(_validate_formulas(formulas)) if formulas else None)
    names = list(scores)
    X = np.column_stack([scores[n].to_numpy(dtype=np.float64) for n in names])

    summary, deciles = evaluate_matrix(trad, X, names, splits, with_topk=True, full_deciles=True)
    summary = summary.rename(columns={"name": "formula"})
    deciles = deciles.rename(columns={"name": "formula"})

    yearly, agg_5y, agg_oos = _build_yearly_breakdown(trad, X, names, unlock_test=unlock_test)
    if not agg_5y.empty and not summary.empty:
        summary = summary.merge(agg_5y, on="formula", how="left")
    if not agg_oos.empty and not summary.empty:
        summary = summary.merge(agg_oos, on="formula", how="left")

    summary.to_csv(output_dir / SUMMARY_CSV, index=False)
    yearly.to_csv(output_dir / YEARLY_CSV, index=False)
    deciles.to_csv(output_dir / DECILE_CSV, index=False)
    return {"summary": summary, "yearly": yearly, "deciles": deciles}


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
    print(
        f"\n=== FMS Step 2.5 ({elapsed:.2f}s) | Test: {lock_tag} | V = Val 2021-22, T = Train 2018-20 ==="
    )
    fmt = [
        "display.max_columns", 40,
        "display.width", 240,
        "display.float_format", lambda x: f"{x:.4f}",
    ]
    summary = results["summary"]
    yearly = results["yearly"]
    if summary.empty or not {"train", "val"} <= set(summary["split"]):
        return

    perf = _side_by_side(
        summary,
        [
            "ic_risk_adj_60d_mean",
            "ic_60d_mean",
            "top20_ret_60d_mean",
            "top20_alpha_60d_mean",
            "top20_hit_hs12_60d",
            "top20_sustained_gain_60d",
        ],
    )
    order = perf.sort_values("V:ic_risk_adj_60d_mean", ascending=False).index
    health = _side_by_side(summary, ["top20_weekly_turnover", "top20_avg_vol60"])
    va = summary.loc[summary["split"] == "val"].set_index("formula")
    for tag in ("us", "kr", "hk"):
        health[f"V:{tag}"] = va[f"top20_{tag}_pct"]

    perf.columns = [c.replace("_mean", "").replace("top20_", "t20_") for c in perf.columns]
    health.columns = [c.replace("top20_", "t20_") for c in health.columns]

    with pd.option_context(*fmt):
        print(
            "\n--- [1] Train vs Val Summary sorted by V:ic_risk_adj_60d (no winner declared; Step 3 sealed OOS) ---"
        )
        print(perf.loc[order].to_string())
        print("\n--- [2] Top-20 Portfolio Health (weekly turnover / raw Vol60 / Val market mix) ---")
        print(health.loc[order].to_string())

    if yearly.empty:
        return

    yearly_all = yearly
    yearly = yearly.loc[yearly["year"].isin([int(y) for y in FIVE_YEARS])]
    voo_by_yr = (
        yearly.drop_duplicates("year").set_index("year")["voo_ret_60d_mean"].to_dict()
    )
    voo_hdr = ", ".join(f"{yr}:{v:+.2%}" for yr, v in sorted(voo_by_yr.items()))

    piv_ic = yearly.pivot(index="formula", columns="year", values="ic_risk_adj_60d_mean")
    piv_ic.columns = [f"ic_ra_{c}" for c in piv_ic.columns]
    piv_ret = yearly.pivot(index="formula", columns="year", values="top20_ret_60d_mean")
    piv_ret.columns = [f"ret60_{c}" for c in piv_ret.columns]
    agg = yearly.drop_duplicates("formula").set_index("formula")

    ic_tbl = piv_ic.copy()
    ic_tbl["worst_ic_ra"] = agg["worst_year_ic_risk_adj_60d"]
    ic_tbl["worst_yr"] = agg["worst_ic_year"]
    ic_tbl["beat_b3_ic(5y)"] = agg["years_beat_base3m_ic_radj_5y"]

    ret_tbl = piv_ret.copy()
    ret_tbl["worst_ret60"] = agg["worst_year_top20_ret_60d"]
    ret_tbl["worst_yr"] = agg["worst_ret_year"]
    ret_tbl["beat_voo(5y)"] = agg["years_beat_voo_5y"]
    ret_tbl["beat_b3_ret(5y)"] = agg["years_beat_base3m_ret60_5y"]

    with pd.option_context(*fmt):
        print("\n--- [3A] 5-Year Regime Breakdown: Annual ic_risk_adj_60d_mean (2018..2022) ---")
        print(ic_tbl.loc[order].to_string())
        print(
            f"\n--- [3B] 5-Year Regime Breakdown: Annual Top-20 60d Return (VOO 60d KRW: {voo_hdr}) ---"
        )
        print(ret_tbl.loc[order].to_string())

    if unlocked and "test" in set(summary["split"]):
        _print_oos_report(summary, yearly_all, fmt)


def _print_oos_report(summary: pd.DataFrame, yearly: pd.DataFrame, fmt: list) -> None:
    """Test (2023+) integrated summary and 2023..2026 yearly Top-20 return vs VOO / -12% hit rate."""
    te = summary.loc[summary["split"] == "test"].set_index("formula")
    cols = [
        "ic_20d_mean", "ic_60d_mean", "ic_risk_adj_60d_mean",
        "top20_ret_60d_mean", "top20_ret_60d_median", "top30_ret_60d_mean", "top30_ret_60d_median",
        "top20_alpha_60d_mean", "top20_win_rate_60d", "top20_hit_hs12_60d",
        "top20_sustained_gain_60d", "top20_weekly_turnover", "top20_avg_vol60",
        "top20_us_pct", "top20_kr_pct", "top20_hk_pct",
    ]
    cols = [c for c in cols if c in te.columns]
    oos_years = [int(y) for y in OOS_YEARS]
    yo = yearly.loc[yearly["year"].isin(oos_years)]
    with pd.option_context(*fmt):
        print("\n--- [4] OOS Test (2023+) integrated summary (one-time open; no retuning) ---")
        print(te[cols].to_string())
        if yo.empty:
            return
        piv_ret = yo.pivot(index="formula", columns="year", values="top20_ret_60d_mean")
        piv_hs = yo.pivot(index="formula", columns="year", values="top20_hit_hs12_60d")
        voo = yo.drop_duplicates("year").set_index("year")["voo_ret_60d_mean"]
        n_dates = yo.drop_duplicates("year").set_index("year")["n_dates"]
        hdr = ", ".join(f"{y}:{voo[y]:+.2%}(n={int(n_dates[y])})" for y in voo.index)
        piv_ret = piv_ret.reindex(te.index)
        piv_hs = piv_hs.reindex(te.index)
        print(f"\n--- [5A] OOS yearly Top-20 60d return (VOO: {hdr}; last year may be partial) ---")
        print(piv_ret.to_string())
        print("\n--- [5B] OOS yearly Top-20 -12% (hs12) hit rate ---")
        print(piv_hs.to_string())


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(
        description="FMS Step 2.5: 0-preserving nonlinear candidates + 5-year robustness"
    )
    ap.add_argument("--panel", default=str(DEFAULT_PANEL_PATH))
    ap.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR))
    ap.add_argument(
        "--unlock-test",
        action="store_true",
        help="Explicitly unseal the 2023+ OOS Test fold (keep OFF until Step 3)",
    )
    ap.add_argument(
        "--formulas",
        default=None,
        help="Comma-separated subset of formula names to score (default: all 13). "
        "Use to limit OOS exposure to pre-confirmed candidates.",
    )
    args = ap.parse_args(argv)
    formulas = _validate_formulas(args.formulas.split(",")) if args.formulas else None

    t0 = time.perf_counter()
    panel_path = Path(args.panel)
    if not panel_path.exists():
        raise FileNotFoundError(
            f"Research panel not found at {panel_path}. Run `python -m research.fms_lab.build_panel` first."
        )

    import pyarrow.parquet as pq

    filters: List[tuple] = [("tradeable", "==", True)]
    if not args.unlock_test:
        filters.append(("asof", "<", pd.Timestamp(TEST_START)))

    avail = set(pq.read_schema(panel_path).names)
    want = [
        c
        for c in dict.fromkeys(
            ["asof", "ticker", "region", "tradeable", *REQUIRED_STEP25_COLUMNS, *TARGET_COLUMNS]
        )
        if c in avail
    ]
    panel = pd.read_parquet(panel_path, columns=want, filters=filters)

    results = run_step25(
        panel,
        unlock_test=bool(args.unlock_test),
        output_dir=Path(args.output_dir),
        formulas=formulas,
    )
    _print_report(results, time.perf_counter() - t0, unlocked=bool(args.unlock_test))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
