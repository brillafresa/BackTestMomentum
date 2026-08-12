"""Production fold coverage + FX integrity report for Gate A (P3)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.fx_loader import load_fx_for_fms  # noqa: E402
from src.data.storage import StorageManager  # noqa: E402
from src.logic.fms_lab.fx_integrity import usd_fx_stuck_at_one  # noqa: E402
from src.logic.fms_lab.session import FOLD_SEAL, FOLDS, LAB_DIR  # noqa: E402


def _master_tickers() -> list:
    tickers = []
    for name in (
        "screened_universe.csv",
        "korean_universe.csv",
        "hongkong_universe.csv",
    ):
        p = ROOT / "universe" / name
        if p.exists():
            tickers.extend(pd.read_csv(p).iloc[:, 0].astype(str).tolist())
    # unique preserve order
    return list(dict.fromkeys(tickers))


def main() -> int:
    usd, jpy, hkd = load_fx_for_fms()
    storage = StorageManager(data_dir=str(ROOT / "data"))
    master = _master_tickers()
    # sample coverage on master (full scan can be slow; check every Nth + all seeds)
    seeds = {"VOO", "QQQ", "IAU", "102110.KS"}
    sample = [t for i, t in enumerate(master) if i % 20 == 0 or t in seeds]
    present = 0
    missing = []
    span_ok = 0
    fold_start = pd.Timestamp(FOLDS["train"][0])
    fold_end = pd.Timestamp(FOLDS["holdout"][1])
    for t in sample:
        df = storage.load_data(t)
        if df is None or df.empty:
            missing.append(t)
            continue
        present += 1
        idx = pd.to_datetime(df.index)
        if idx.min() <= fold_start + pd.Timedelta(days=120) and idx.max() >= fold_end - pd.Timedelta(days=30):
            span_ok += 1

    excluded = {}
    for fold, (a, b) in FOLDS.items():
        excluded[fold] = usd_fx_stuck_at_one(usd, start=a, end=b)

    fx_ok = usd is not None and not usd.empty and float(usd.dropna().iloc[-1]) > 10
    report = {
        "fold_seal": FOLD_SEAL,
        "fx": {
            "usd_ok": fx_ok,
            "usd_range": [str(usd.index.min().date()), str(usd.index.max().date())]
            if usd is not None and not usd.empty
            else None,
            "usd_last": float(usd.dropna().iloc[-1]) if fx_ok else None,
            "jpy_ok": jpy is not None and not jpy.empty,
            "hkd_ok": hkd is not None and not hkd.empty,
            "excluded_by_fold": excluded,
        },
        "universe": {
            "master_n": len(master),
            "sample_n": len(sample),
            "sample_present": present,
            "sample_missing_n": len(missing),
            "sample_missing_head": missing[:20],
            "sample_span_covers_folds": span_ok,
        },
        "gate_a_p3": {
            "fx_usable": fx_ok,
            "no_usd_eq1_in_sealed_folds": all(
                len(excluded[f]) == 0 for f in ("train", "val", "holdout", "stress")
            ),
            "data_dir_populated": present > 50,
        },
    }
    LAB_DIR.mkdir(parents=True, exist_ok=True)
    out = LAB_DIR / "coverage_fx_report.json"
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(report["gate_a_p3"], indent=2))
    print(f"Wrote {out}")
    ok = all(report["gate_a_p3"].values())
    return 0 if ok else 2


if __name__ == "__main__":
    raise SystemExit(main())
