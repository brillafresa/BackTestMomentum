"""Build v5 baseline ranking metrics for Gate A (offline parquet / fixtures).

Writes logs/fms_lab/baseline_v5.json. Does not promote params or edit Momentum.

Usage:
  python scripts/fms_lab_baseline.py --fixtures
  python scripts/fms_lab_baseline.py --ticker-limit 600 --max-asofs 26
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.fx_loader import load_fx_for_fms  # noqa: E402
from src.data.storage import StorageManager  # noqa: E402
from src.logic.fms_fingerprint import fingerprint_metadata  # noqa: E402
from src.logic.fms_lab.fx_integrity import filter_asofs, usd_fx_stuck_at_one  # noqa: E402
from src.logic.fms_lab.metrics import aggregate_metrics, summarize_day  # noqa: E402
from src.logic.fms_lab.panels import (  # noqa: E402
    attach_labels,
    build_asof_feature_rows,
    weekly_asofs,
)
from src.logic.fms_lab.session import FOLD_SEAL, FOLDS, LAB_DIR  # noqa: E402


def _arg_int(flag: str, default: int) -> int:
    if flag in sys.argv:
        i = sys.argv.index(flag)
        if i + 1 < len(sys.argv):
            return int(sys.argv[i + 1])
    return default


def _master_tickers(limit: Optional[int]) -> List[str]:
    tickers: List[str] = []
    for name in (
        "screened_universe.csv",
        "korean_universe.csv",
        "hongkong_universe.csv",
    ):
        p = ROOT / "universe" / name
        if p.exists():
            tickers.extend(pd.read_csv(p).iloc[:, 0].astype(str).tolist())
    tickers = list(dict.fromkeys(tickers))
    if limit is not None:
        return tickers[:limit]
    return tickers


def main() -> int:
    use_fix = "--fixtures" in sys.argv
    max_asofs = _arg_int("--max-asofs", 26)
    ticker_limit = _arg_int("--ticker-limit", 600) if not use_fix else None

    if use_fix:
        data_dir = ROOT / "tests" / "fixtures" / "ohlcv"
        fx_dir = ROOT / "tests" / "fixtures" / "fx"
        storage = StorageManager(data_dir=str(data_dir))
        usd = jpy = hkd = None
        for fname, slot in (
            ("usdkrw.parquet", "usd"),
            ("jpykrw.parquet", "jpy"),
            ("hkdkrw.parquet", "hkd"),
        ):
            p = fx_dir / fname
            if not p.exists():
                continue
            s = pd.read_parquet(p).iloc[:, 0].astype(float)
            s.index = pd.to_datetime(s.index)
            if slot == "usd":
                usd = s
            elif slot == "jpy":
                jpy = s
            else:
                hkd = s
        master = [p.stem for p in data_dir.glob("*.parquet")]
        idx_sample = storage.load_data(master[0])
        start = str(idx_sample.index.min().date())
        end = str(idx_sample.index.max().date())
        fold_name = "fixture"
        raw = weekly_asofs(start, end)
        lo = pd.Timestamp(start) + pd.Timedelta(days=100)
        hi = pd.Timestamp(end) - pd.Timedelta(days=90)
        asofs = [a for a in raw if lo <= a <= hi][:max_asofs]
    else:
        storage = StorageManager(data_dir=str(ROOT / "data"))
        usd, jpy, hkd = load_fx_for_fms()
        master = _master_tickers(ticker_limit)
        fold_name = "val"
        start, end = FOLDS["val"]
        asofs = weekly_asofs(start, end)[:max_asofs]

    excluded = (
        usd_fx_stuck_at_one(usd, start=start, end=end) if usd is not None else []
    )
    asofs, n_drop = filter_asofs(asofs, excluded)

    t0 = time.perf_counter()
    day_rows = []
    # Preload once (shared across as-ofs)
    data_map: Dict[str, pd.DataFrame] = {}
    for t in master:
        df = storage.load_data(t)
        if df is None or df.empty:
            continue
        df = df.copy()
        df.index = pd.to_datetime(df.index)
        data_map[t] = df
    print(f"loaded_tickers={len(data_map)} asofs={len(asofs)}")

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
            print(f"  asof={asof.date()} EMPTY")
            continue
        labeled = attach_labels(fms_df, data_map, asof)
        if labeled.empty:
            continue
        stats = summarize_day(labeled.set_index("ticker"))
        stats["asof"] = str(asof.date())
        day_rows.append(stats)
        print(
            f"  asof={asof.date()} n={len(labeled)} "
            f"ic20={stats.get('rank_ic_20')} top20ex={stats.get('top20_excess_20')}"
        )

    elapsed = time.perf_counter() - t0
    report = {
        "fold": fold_name,
        "fold_seal": FOLD_SEAL,
        "mode": "fixtures" if use_fix else "production_data",
        "ticker_limit": ticker_limit,
        "n_tickers_loaded": len(data_map),
        "n_asofs_considered": len(asofs),
        "n_asofs_fx_dropped": n_drop,
        "fx_excluded_spans": excluded,
        "panel_build_seconds": elapsed,
        "metrics": aggregate_metrics(day_rows),
        "day_rows": day_rows,
        **fingerprint_metadata(),
    }
    LAB_DIR.mkdir(parents=True, exist_ok=True)
    out = LAB_DIR / "baseline_v5.json"
    out.write_text(
        json.dumps(report, indent=2, ensure_ascii=False, default=str),
        encoding="utf-8",
    )
    print(f"Wrote {out} days={len(day_rows)} elapsed_s={elapsed:.1f}")
    return 0 if day_rows else 2


if __name__ == "__main__":
    raise SystemExit(main())
