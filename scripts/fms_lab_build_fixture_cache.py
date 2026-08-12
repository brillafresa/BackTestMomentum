"""Build a small labeled feature cache from harness fixtures for L1 smoke."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.logic.fms_lab.panels import (  # noqa: E402
    attach_labels,
    build_asof_feature_rows,
    weekly_asofs,
)
from src.logic.fms_lab.session import LAB_DIR  # noqa: E402
from tests.harness import mock_fx, mock_storage  # noqa: E402


def main() -> int:
    storage = mock_storage()
    usd, jpy, hkd = mock_fx()
    tickers = [p.stem for p in (ROOT / "tests" / "fixtures" / "ohlcv").glob("*.parquet")]
    data_map = {}
    for t in tickers:
        df = storage.load_data(t)
        if df is None:
            continue
        df = df.copy()
        df.index = pd.to_datetime(df.index)
        data_map[t] = df
    start = min(df.index.min() for df in data_map.values())
    end = max(df.index.max() for df in data_map.values())
    asofs = weekly_asofs(str(start.date()), str(end.date()))
    # Need ≥63 history bars before asof and room for +60d labels after.
    min_hist = start + pd.Timedelta(days=100)
    max_asof = end - pd.Timedelta(days=90)
    asofs = [a for a in asofs if min_hist <= a <= max_asof][:8]
    rows = []
    from src.logic.fms_features import PRODUCTION_FMS_COLUMNS

    for asof in asofs:
        fms_df = build_asof_feature_rows(
            data_map, asof, fx_usdkrw=usd, fx_jpykrw=jpy, fx_hkdkrw=hkd
        )
        if fms_df.empty:
            continue
        labeled = attach_labels(fms_df, data_map, asof)
        feat_cols = list(dict.fromkeys(
            [c for c in PRODUCTION_FMS_COLUMNS if c in fms_df.columns]
        ))
        feats = fms_df.loc[:, feat_cols].copy()
        feats["ticker"] = fms_df.index.astype(str)
        feats["FMS_BASE"] = fms_df["FMS"].astype(float).values
        # drop duplicate column names defensively
        feats = feats.loc[:, ~feats.columns.duplicated()]
        merged = labeled.merge(feats, on="ticker", how="left")
        merged["asof"] = asof
        merged = merged.loc[:, ~merged.columns.duplicated()]
        rows.append(merged)
    if not rows:
        print("No rows", file=sys.stderr)
        return 1
    out_df = pd.concat(rows, ignore_index=True)
    out = LAB_DIR / "fixture_cache.parquet"
    LAB_DIR.mkdir(parents=True, exist_ok=True)
    out_df.to_parquet(out)
    print(f"Wrote {out} rows={len(out_df)} asofs={len(asofs)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
