"""Build UniverseSimulator-aligned val feature cache (EQ T1).

One panel build per session. Eligible = as-of resolve_eligible, not master head.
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
from src.logic.fms_lab.eq_session import patch_session_budgets  # noqa: E402
from src.logic.fms_lab.formulas_l3 import L3_EXTRA_COLUMNS  # noqa: E402
from src.logic.fms_lab.fx_integrity import filter_asofs, usd_fx_stuck_at_one  # noqa: E402
from src.logic.fms_lab.panels import (  # noqa: E402
    attach_labels,
    build_asof_feature_rows,
    resolve_eligible,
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
    ap.add_argument("--session-id", default="eq_t1_align")
    ap.add_argument("--fold", default="val", choices=list(FOLDS.keys()))
    ap.add_argument("--ticker-limit", type=int, default=800)
    ap.add_argument("--max-asofs", type=int, default=20)
    args = ap.parse_args()

    sess_path = LAB_DIR / args.session_id / "session_state.json"
    if sess_path.exists():
        session = LabSession.load(args.session_id)
    else:
        session = LabSession(session_id=args.session_id)
        session.phase = "eq_t1"
        patch_session_budgets(session, "t1")
        session.set_gate("A", True, "EQ protocol + entry_gate harness")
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
        eligible = resolve_eligible(asof, list(data_map.keys()), storage)
        eligible = [t for t in eligible if t in data_map]
        if not eligible:
            print(f"  asof={asof.date()} eligible=0 skip")
            continue
        fms_df = build_asof_feature_rows(
            data_map,
            asof,
            fx_usdkrw=usd,
            fx_jpykrw=jpy,
            fx_hkdkrw=hkd,
            eligible=eligible,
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
        merged["n_eligible"] = len(eligible)
        merged = merged.loc[:, ~merged.columns.duplicated()]
        rows.append(merged)
        print(f"  asof={asof.date()} eligible={len(eligible)} rows={len(merged)}")

    if not rows:
        print("No rows", file=sys.stderr)
        return 2

    out_df = pd.concat(rows, ignore_index=True)
    out = LAB_DIR / args.session_id / f"cache_{args.fold}_aligned.parquet"
    out.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_parquet(out)
    print(f"Wrote {out} rows={len(out_df)}")
    session.phase = "eq_t1_cache_done"
    session.save()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
