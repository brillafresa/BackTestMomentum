"""Aligned v5 baseline ranking on EQ T1 cache (no entry gate).

Writes logs/fms_lab/baseline_v5_aligned.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.logic.fms_fingerprint import fingerprint_metadata  # noqa: E402
from src.logic.fms_lab.metrics import (  # noqa: E402
    aggregate_metrics,
    summarize_day,
    top_k_hit_rate,
)
from src.logic.fms_lab.session import FOLD_SEAL, LAB_DIR  # noqa: E402


def top20_mean_y20(panel: pd.DataFrame) -> float | None:
    if "FMS" not in panel.columns or "y_20" not in panel.columns:
        return None
    a = panel["FMS"].astype(float)
    y = panel["y_20"].astype(float)
    mask = a.notna() & y.notna() & (a > -900)
    if mask.sum() < 25:
        return None
    top = a[mask].sort_values(ascending=False).head(20).index
    return float(y.loc[top].mean())


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--cache",
        type=Path,
        default=LAB_DIR / "eq_t1_align" / "cache_val_aligned.parquet",
    )
    ap.add_argument(
        "--out",
        type=Path,
        default=LAB_DIR / "baseline_v5_aligned.json",
    )
    args = ap.parse_args()
    if not args.cache.exists():
        print(f"Missing {args.cache}", file=sys.stderr)
        return 2

    df = pd.read_parquet(args.cache)
    day_rows = []
    top20_y = []
    top20_hit = []
    for asof, g in df.groupby("asof"):
        panel = g.set_index("ticker").copy()
        if "FMS_BASE" in panel.columns:
            panel["FMS"] = panel["FMS_BASE"]
        elif "FMS" not in panel.columns:
            continue
        row = summarize_day(panel)
        row["asof"] = str(pd.Timestamp(asof).date())
        day_rows.append(row)
        ty = top20_mean_y20(panel)
        if ty is not None:
            top20_y.append(ty)
        if "hit_m7_30d" in panel.columns:
            h = top_k_hit_rate(panel["FMS"], panel["hit_m7_30d"], 20)
            if h is not None:
                top20_hit.append(h)

    metrics = aggregate_metrics(day_rows)
    metrics["mean_top20_y20"] = (
        float(sum(top20_y) / len(top20_y)) if top20_y else None
    )
    payload = {
        "fold": "val",
        "fold_seal": FOLD_SEAL,
        "mode": "aligned_universe_sim",
        "cache": str(args.cache),
        "metrics": metrics,
        "day_rows": day_rows,
        **fingerprint_metadata(fms_session_id="eq_t1_align"),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(metrics, indent=2))
    print(f"Wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
