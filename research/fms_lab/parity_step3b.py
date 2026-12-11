"""Step 3B: real-data replay-vs-live parity for the FMS cache (production formula).

Builds a small cache for ``--start..--end`` and runs the v1.20.0 Backtester twice on real
local data — live (default path) and ``fms_provider=CachedFmsProvider`` — then requires
identical history, fills and status events.

    python -m research.fms_lab.parity_step3b --start 2020-02-24 --end 2020-03-13
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import List, Optional, Tuple

import pandas as pd

from src.data.fx_loader import load_fx_for_fms
from src.data.storage import StorageManager
from src.engine.backtester import Backtester
from src.engine.fms_cache import CachedFmsProvider, build_fms_cache
from src.logic.fms_features import PRODUCTION_FORMULA_ID
from research.fms_lab.profile_step3b import load_master_list

DEFAULT_OUT = Path("logs/fms_lab/step3b_backtest/parity")


def history_view(bt: Backtester) -> List[Tuple]:
    return [
        (
            pd.Timestamp(r["date"]),
            r["cash"],
            r["equity"],
            r["positions"],
            tuple((h["ticker"], h["shares"], h["avg_price"], h["status"]) for h in r["holdings"]),
        )
        for r in bt.history
    ]


def run_bt(start, end, storage, master, fx, log_dir: Path, provider=None) -> Backtester:
    bt = Backtester(
        pd.Timestamp(start),
        pd.Timestamp(end),
        storage=storage,
        benchmark_data=storage.load_data("VOO"),
        fx_usdkrw=fx[0],
        fx_jpykrw=fx[1],
        fx_hkdkrw=fx[2],
        fms_provider=provider,
        write_snapshots=False,
        write_state=False,
        log_dir=str(log_dir),
        strategy_preset="legacy_v125",
    )
    bt.set_master_list(master)
    bt.run()
    return bt


def first_diff(a: List, b: List) -> Optional[Tuple[int, object, object]]:
    for i, (x, y) in enumerate(zip(a, b)):
        if x != y:
            return i, x, y
    if len(a) != len(b):
        return min(len(a), len(b)), len(a), len(b)
    return None


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--start", default="2020-02-24")
    ap.add_argument("--end", default="2020-03-13")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", default=str(DEFAULT_OUT))
    args = ap.parse_args(argv)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    storage = StorageManager("data")
    master = load_master_list(storage)
    fx = load_fx_for_fms()

    t0 = time.perf_counter()
    manifest = build_fms_cache(
        data_dir="data",
        master_list=master,
        start=pd.Timestamp(args.start),
        end=pd.Timestamp(args.end),
        formula_ids=(PRODUCTION_FORMULA_ID,),
        out_dir=out / "cache",
        fx_usdkrw=fx[0],
        fx_jpykrw=fx[1],
        fx_hkdkrw=fx[2],
        n_workers=args.workers,
        chunk_days=4,
    )
    t_cache = time.perf_counter() - t0

    t0 = time.perf_counter()
    live = run_bt(args.start, args.end, storage, master, fx, out / "live_logs")
    t_live = time.perf_counter() - t0

    provider = CachedFmsProvider(
        out / "cache",
        PRODUCTION_FORMULA_ID,
        start=pd.Timestamp(args.start),
        end=pd.Timestamp(args.end),
        data_dir="data",
        master_list=master,
        fx_usdkrw=fx[0],
        fx_jpykrw=fx[1],
        fx_hkdkrw=fx[2],
        n_workers=args.workers,
    )
    t0 = time.perf_counter()
    replay = run_bt(args.start, args.end, storage, master, fx, out / "replay_logs", provider=provider)
    t_replay = time.perf_counter() - t0

    checks = {
        "history": first_diff(history_view(live), history_view(replay)),
        "fills": first_diff(live.fills, replay.fills),
        "status_events": first_diff(live.status_events, replay.status_events),
    }
    sells = [f for f in live.fills if f["side"] == "SELL"]
    report = {
        "start": args.start,
        "end": args.end,
        "n_days": len(live.history),
        "n_fills": len(live.fills),
        "n_buys": len(live.fills) - len(sells),
        "n_sells": len(sells),
        "sell_reasons": sorted({f["reason"] or f["liquidation_reason"] or "" for f in sells}),
        "n_status_events": len(live.status_events),
        "fallback_calls": provider.fallback_calls,
        "final_equity_live": live.history[-1]["equity"],
        "final_equity_replay": replay.history[-1]["equity"],
        "cache_build_sec": round(t_cache, 1),
        "cache_manifest": manifest,
        "live_sec": round(t_live, 1),
        "replay_sec": round(t_replay, 1),
        "identical": all(v is None for v in checks.values()),
        "first_diffs": {k: (None if v is None else repr(v)[:2000]) for k, v in checks.items()},
    }
    (out / "parity_report.json").write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    print(json.dumps(report, indent=2, default=str))
    return 0 if report["identical"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
