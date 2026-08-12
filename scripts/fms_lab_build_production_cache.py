"""Build labeled feature cache for L1 search (production val fold).

One panel build per session; trials only re-score.
Does not edit Momentum upstream.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Dict, List

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.fx_loader import load_fx_for_fms  # noqa: E402
from src.data.storage import StorageManager  # noqa: E402
from src.logic.fms_features import PRODUCTION_FMS_COLUMNS  # noqa: E402
from src.logic.fms_lab.formulas_l3 import L3_EXTRA_COLUMNS  # noqa: E402
from src.logic.fms_lab.fx_integrity import filter_asofs, usd_fx_stuck_at_one  # noqa: E402
from src.logic.fms_lab.panels import (  # noqa: E402
    attach_labels,
    build_asof_feature_rows,
    weekly_asofs,
)
from src.logic.fms_lab.session import FOLDS, LAB_DIR, LabSession  # noqa: E402


def _master(limit: int) -> List[str]:
    tickers: List[str] = []
    for name in (
        "screened_universe.csv",
        "korean_universe.csv",
        "hongkong_universe.csv",
    ):
        p = ROOT / "universe" / name
        if p.exists():
            tickers.extend(pd.read_csv(p).iloc[:, 0].astype(str).tolist())
    return list(dict.fromkeys(tickers))[:limit]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--session-id", default="l1_prod")
    ap.add_argument("--fold", default="val", choices=list(FOLDS.keys()))
    ap.add_argument("--ticker-limit", type=int, default=600)
    ap.add_argument("--max-asofs", type=int, default=52)
    args = ap.parse_args()

    session = LabSession(session_id=args.session_id)
    if (LAB_DIR / args.session_id / "session_state.json").exists():
        session = LabSession.load(args.session_id)
    else:
        session.save()

    try:
        session.record_panel_build()
    except Exception as exc:
        print(exc, file=sys.stderr)
        return 1

    storage = StorageManager(data_dir=str(ROOT / "data"))
    usd, jpy, hkd = load_fx_for_fms()
    start, end = FOLDS[args.fold]
    asofs = weekly_asofs(start, end)[: args.max_asofs]
    excluded = usd_fx_stuck_at_one(usd, start=start, end=end)
    asofs, n_drop = filter_asofs(asofs, excluded)
    print(f"fold={args.fold} asofs={len(asofs)} fx_dropped={n_drop}")

    master = _master(args.ticker_limit)
    data_map: Dict[str, pd.DataFrame] = {}
    for t in master:
        df = storage.load_data(t)
        if df is None or df.empty:
            continue
        df = df.copy()
        df.index = pd.to_datetime(df.index)
        data_map[t] = df
    print(f"loaded={len(data_map)}")

    rows = []
    for asof in asofs:
        fms_df = build_asof_feature_rows(
            data_map,
            asof,
            fx_usdkrw=usd,
            fx_jpykrw=jpy,
            fx_hkdkrw=hkd,
            eligible=list(data_map.keys()),
        )
        if fms_df.empty:
            continue
        labeled = attach_labels(fms_df, data_map, asof)
        feat_cols = list(
            dict.fromkeys(
                [
                    c
                    for c in (*PRODUCTION_FMS_COLUMNS, *L3_EXTRA_COLUMNS)
                    if c in fms_df.columns
                ]
            )
        )
        feats = fms_df.loc[:, feat_cols].copy()
        feats = feats.loc[:, ~feats.columns.duplicated()]
        feats["ticker"] = fms_df.index.astype(str)
        feats["FMS_BASE"] = fms_df["FMS"].astype(float).values
        merged = labeled.merge(feats, on="ticker", how="left")
        merged["asof"] = asof
        merged = merged.loc[:, ~merged.columns.duplicated()]
        rows.append(merged)
        print(f"  asof={asof.date()} rows={len(merged)}")

    if not rows:
        print("No rows", file=sys.stderr)
        return 2

    out_df = pd.concat(rows, ignore_index=True)
    out = LAB_DIR / args.session_id / f"cache_{args.fold}.parquet"
    out.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_parquet(out)
    print(f"Wrote {out} rows={len(out_df)}")
    session.save()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
