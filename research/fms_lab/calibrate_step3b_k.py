"""Step 3B: fix the single positive scale ``k`` per candidate (``scaled_fms = k * raw``).

Uses ONLY ``research_panel.parquet`` rows with ``tradeable == True`` and ``asof < 2023-01-01``
(the seal is applied at Parquet read time). ``k`` minimizes

    ln(pass_4.5(k) / prod_4.5)^2 + ln(pass_7.5(k) / prod_7.5)^2

where ``pass_c(k)`` is the share of rows with ``k * raw >= c`` and ``prod_c`` the production
``alive_pullback_v5`` share. The result is rounded to 3 decimals and frozen in
``src.logic.fms_lab.formulas_step25.STEP25_SCALE_K``.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from research.fms_lab import DEFAULT_OUTPUT_DIR, DEFAULT_PANEL_PATH, TEST_START
from research.fms_lab.step25_formulas import REQUIRED_STEP25_COLUMNS, score_step25_formulas

PROD_NAME = "prod_alive_pullback_v5"
CANDIDATES: Dict[str, str] = {
    "M4_r3m_r4m_bridge": "step25_m4_r3m_r4m_bridge",
    "S1_invariant_core": "step25_s1_invariant_core",
    "Q4_mid_support": "step25_q4_mid_support",
}
CUTS = (1.5, 4.5, 7.5)
ALIGN_CUTS = (4.5, 7.5)
K_DECIMALS = 3
OUTPUT_SUBDIR = "step3b_backtest"
CSV_NAME = "k_calibration.csv"
JSON_NAME = "k_calibration.json"


def load_insample_panel(panel_path: Path) -> pd.DataFrame:
    import pyarrow.parquet as pq

    avail = set(pq.read_schema(panel_path).names)
    cols = [c for c in dict.fromkeys(["asof", "ticker", "tradeable", *REQUIRED_STEP25_COLUMNS]) if c in avail]
    df = pd.read_parquet(
        panel_path,
        columns=cols,
        filters=[("tradeable", "==", True), ("asof", "<", pd.Timestamp(TEST_START))],
    )
    if len(df) and pd.Timestamp(df["asof"].max()) >= pd.Timestamp(TEST_START):
        raise RuntimeError("OOS seal violated: k calibration saw asof >= 2023-01-01")
    return df


def _share_ge(sorted_raw: np.ndarray, threshold: float) -> float:
    n = len(sorted_raw)
    return float(1.0 - np.searchsorted(sorted_raw, threshold, side="left") / n) if n else float("nan")


def fit_k(raw: np.ndarray, prod_share: Dict[float, float]) -> float:
    """Balanced log-error k, searched exhaustively on the frozen 3-decimal grid [0.5, 60].

    The loss is a step function of k (finite rows), so the search is done directly on the
    rounded grid; ties resolve to the smallest k.
    """
    sr = np.sort(raw[np.isfinite(raw)])
    n = len(sr)
    grid = np.round(np.arange(500, 60001) / 10**K_DECIMALS, K_DECIMALS)
    total = np.zeros(len(grid))
    for c in ALIGN_CUTS:
        share = 1.0 - np.searchsorted(sr, c / grid, side="left") / n
        with np.errstate(divide="ignore"):
            total += np.where(share > 0.0, np.log(share / prod_share[c]) ** 2, np.inf)
    return float(grid[int(np.argmin(total))])


def calibrate(df: pd.DataFrame) -> pd.DataFrame:
    names = [PROD_NAME, *CANDIDATES]
    scores = score_step25_formulas(df, names)
    prod = np.sort(scores[PROD_NAME].to_numpy(dtype=np.float64))
    prod_share = {c: _share_ge(prod, c) for c in CUTS}
    asof = df["asof"].to_numpy()

    def top20_share(vals: np.ndarray, cut: float) -> float:
        d = pd.DataFrame({"asof": asof, "s": vals})
        t20 = d.sort_values(["asof", "s"], ascending=[True, False]).groupby("asof").head(20)
        return float((t20["s"] >= cut).mean())

    rows: List[Dict[str, object]] = []
    prod_vals = scores[PROD_NAME].to_numpy(dtype=np.float64)
    rows.append(
        {
            "formula": PROD_NAME,
            "formula_id": "alive_pullback_v5",
            "k": 1.0,
            **{f"pass_ge_{c}": prod_share[c] for c in CUTS},
            "top20_share_ge_4.5": top20_share(prod_vals, 4.5),
            "top20_share_ge_7.5": top20_share(prod_vals, 7.5),
        }
    )
    for name, fid in CANDIDATES.items():
        raw = scores[name].to_numpy(dtype=np.float64)
        k = fit_k(raw, prod_share)
        sr = np.sort(raw)
        rows.append(
            {
                "formula": name,
                "formula_id": fid,
                "k": k,
                **{f"pass_ge_{c}": _share_ge(sr, c / k) for c in CUTS},
                "top20_share_ge_4.5": top20_share(k * raw, 4.5),
                "top20_share_ge_7.5": top20_share(k * raw, 7.5),
            }
        )
    out = pd.DataFrame(rows)
    out["n_rows"] = len(df)
    out["n_dates"] = int(df["asof"].nunique())
    out["asof_min"] = str(pd.Timestamp(df["asof"].min()).date())
    out["asof_max"] = str(pd.Timestamp(df["asof"].max()).date())
    return out


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Step 3B k calibration (2018-2022 only)")
    ap.add_argument("--panel", default=str(DEFAULT_PANEL_PATH))
    ap.add_argument("--output-dir", default=str(Path(DEFAULT_OUTPUT_DIR) / OUTPUT_SUBDIR))
    args = ap.parse_args(argv)

    df = load_insample_panel(Path(args.panel))
    table = calibrate(df)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    table.to_csv(out_dir / CSV_NAME, index=False)
    (out_dir / JSON_NAME).write_text(
        json.dumps({r["formula_id"]: r["k"] for r in table.to_dict("records")}, indent=2),
        encoding="utf-8",
    )
    with pd.option_context("display.width", 200, "display.max_columns", 20):
        show = table[["formula", "k", "pass_ge_1.5", "pass_ge_4.5", "pass_ge_7.5", "top20_share_ge_4.5", "top20_share_ge_7.5"]].copy()
        for c in show.columns[2:]:
            show[c] = (show[c] * 100).round(2)
        print(show.to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
