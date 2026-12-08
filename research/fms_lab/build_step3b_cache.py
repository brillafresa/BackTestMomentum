"""Step 3B: build the daily universe + FMS cache for all four formulas (resumable).

End date = latest common VOO / 102110.KS bar (``get_data_bounds``).

    python -m research.fms_lab.build_step3b_cache --workers 4
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import pandas as pd

from src.data.fx_loader import load_fx_for_fms
from src.data.storage import StorageManager
from src.engine.fms_cache import build_fms_cache
from src.logic.run_period import get_data_bounds
from research.fms_lab.profile_step3b import ALL_FORMULAS, load_master_list

CACHE_DIR = Path("logs/fms_lab/step3b_backtest/cache")
DEFAULT_LOG_FILE = Path("logs/fms_lab/step3b_backtest/cache_build.log")
FULL_START = pd.Timestamp("2018-01-01")


def resolve_end(storage: StorageManager) -> pd.Timestamp:
    bounds = get_data_bounds(storage)
    if bounds is None:
        raise SystemExit("no VOO / 102110.KS data")
    return pd.Timestamp(bounds.last)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--chunk-days", type=int, default=10)
    ap.add_argument("--start", default=str(FULL_START.date()))
    ap.add_argument("--end", default=None)
    ap.add_argument("--out", default=str(CACHE_DIR))
    ap.add_argument("--log-file", default=str(DEFAULT_LOG_FILE))
    args = ap.parse_args(argv)
    handlers = [logging.StreamHandler()]
    if args.log_file:
        lp = Path(args.log_file)
        lp.parent.mkdir(parents=True, exist_ok=True)
        handlers.append(logging.FileHandler(lp, mode="a", encoding="utf-8"))
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
        handlers=handlers,
        force=True,
    )
    logging.getLogger(__name__).info("=== build_step3b_cache invoked (workers=%d) ===", args.workers)

    storage = StorageManager("data")
    master = load_master_list(storage)
    end = pd.Timestamp(args.end) if args.end else resolve_end(storage)
    fx = load_fx_for_fms()
    manifest = build_fms_cache(
        data_dir="data",
        master_list=master,
        start=pd.Timestamp(args.start),
        end=end,
        formula_ids=ALL_FORMULAS,
        out_dir=Path(args.out),
        fx_usdkrw=fx[0],
        fx_jpykrw=fx[1],
        fx_hkdkrw=fx[2],
        n_workers=args.workers,
        chunk_days=args.chunk_days,
    )
    print(json.dumps(manifest, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
