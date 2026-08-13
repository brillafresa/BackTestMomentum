"""
Run fixed-window backtests for Strategy Reset (S0 = gate_none).

Reads logs/analysis/reset_fixed_windows.json (or --windows).
No random MC. Writes logs/analysis/reset_stress_<tag>.json

Example:
  python scripts/run_reset_fixed_windows.py --tag S0_rank20 --entry-rank 20
  python scripts/run_reset_fixed_windows.py --tag R1_rank10 --entry-rank 10
  python scripts/run_reset_fixed_windows.py --tag R2_bottom0 --bottom-bucket 0
  python scripts/run_reset_fixed_windows.py --tag R3_cd3 --cooldown-days 3
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Any, Dict, List

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.storage import StorageManager  # noqa: E402
from src.data.fx_loader import load_fx_for_fms  # noqa: E402
from src.engine.backtester import Backtester  # noqa: E402
from src.logic.entry_gate import EntryGateConfig, GATE_NONE  # noqa: E402


def load_master() -> List[str]:
    tickers: List[str] = []
    for name in (
        "screened_universe.csv",
        "korean_universe.csv",
        "hongkong_universe.csv",
    ):
        path = ROOT / "universe" / name
        if not path.exists():
            continue
        df = pd.read_csv(path)
        col = "Ticker" if "Ticker" in df.columns else df.columns[0]
        tickers.extend(df[col].astype(str).tolist())
    seen = set()
    out = []
    for t in tickers:
        if t not in seen:
            seen.add(t)
            out.append(t)
    return out


def metrics_from_history(history: List[Dict[str, Any]], voo: pd.DataFrame) -> Dict[str, Any]:
    if not history:
        return {"error": "empty_history"}
    df = pd.DataFrame(history)
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values("date")
    initial = float(df["equity"].iloc[0])
    final = float(df["equity"].iloc[-1])
    total_return = final / initial - 1.0 if initial else 0.0
    roll_max = df["equity"].cummax()
    mdd = float(((df["equity"] - roll_max) / roll_max).min())
    voo_return = 0.0
    if voo is not None and not voo.empty:
        col = "Adj Close" if "Adj Close" in voo.columns else "Close"
        sl = voo.loc[df["date"].iloc[0] : df["date"].iloc[-1]]
        if not sl.empty and float(sl[col].iloc[0]) > 0:
            voo_return = float(sl[col].iloc[-1] / sl[col].iloc[0] - 1.0)
    return {
        "start": str(df["date"].iloc[0].date()),
        "end": str(df["date"].iloc[-1].date()),
        "final_equity": final,
        "total_return": total_return,
        "voo_return": voo_return,
        "excess": total_return - voo_return,
        "mdd": mdd,
        "n_days": len(df),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--windows", default=str(ROOT / "logs" / "analysis" / "reset_fixed_windows.json"))
    ap.add_argument("--tag", required=True)
    ap.add_argument("--entry-rank", type=int, default=20)
    ap.add_argument("--bottom-bucket", type=float, default=100_000.0)
    ap.add_argument("--cooldown-days", type=int, default=0)
    ap.add_argument("--only", action="append", default=[], help="window_id filter")
    ap.add_argument("--simulation-id", default=None)
    ap.add_argument("--max-days", type=int, default=None)
    ap.add_argument(
        "--write-snapshots",
        action="store_true",
        help="Write daily snapshots (slow). Default off for stress.",
    )
    ap.add_argument("--quiet", action="store_true", help="WARNING logs only")
    args = ap.parse_args()

    logging.basicConfig(
        level=logging.WARNING if args.quiet else logging.INFO,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    )

    win_path = Path(args.windows)
    if not win_path.exists():
        print(f"Missing {win_path}; run reset_build_review.py first")
        return 1
    payload = json.loads(win_path.read_text(encoding="utf-8"))
    windows = payload.get("windows") or []
    if args.only:
        windows = [w for w in windows if w["window_id"] in args.only]
    if not windows:
        print("No windows to run")
        return 1

    storage = StorageManager(data_dir=str(ROOT / "data"))
    fx_usd, fx_jpy, fx_hkd = load_fx_for_fms()
    master = load_master()
    voo = storage.load_data("VOO")
    if voo is not None:
        voo = voo.copy()
        voo.index = pd.to_datetime(voo.index)

    sim_id = args.simulation_id or f"reset_{args.tag}"
    gate = EntryGateConfig(gate_id=GATE_NONE)
    results: List[Dict[str, Any]] = []

    for i, w in enumerate(windows, start=1):
        start = pd.Timestamp(w["start"])
        end = pd.Timestamp(w["end"])
        if args.max_days is not None and args.max_days > 0:
            capped = start + pd.Timedelta(days=int(args.max_days))
            if capped < end:
                end = capped
        print(
            f"=== {w['window_id']} {start.date()}→{end.date()} "
            f"rank={args.entry_rank} bottom={args.bottom_bucket} "
            f"cd={args.cooldown_days} gate=none ===",
            flush=True,
        )
        bt = Backtester(
            start,
            end,
            initial_capital=300_000_000,
            storage=storage,
            benchmark_data=voo,
            simulation_id=sim_id,
            run_id=i,
            fx_usdkrw=fx_usd,
            fx_jpykrw=fx_jpy,
            fx_hkdkrw=fx_hkd,
            entry_gate=gate,
            new_entry_rank_limit=args.entry_rank,
            bottom_bucket_krw=args.bottom_bucket,
            entry_cooldown_days=args.cooldown_days,
            write_snapshots=bool(args.write_snapshots),
        )
        bt.set_master_list(master)
        bt.run()
        m = metrics_from_history(bt.history, voo)
        m["window_id"] = w["window_id"]
        m["entry_rank"] = args.entry_rank
        m["bottom_bucket_krw"] = args.bottom_bucket
        m["entry_cooldown_days"] = args.cooldown_days
        m["entry_gate"] = GATE_NONE
        results.append(m)
        print(
            f"  excess={m.get('excess')} mdd={m.get('mdd')} ret={m.get('total_return')}",
            flush=True,
        )

    out_dir = ROOT / "logs" / "analysis"
    out_dir.mkdir(parents=True, exist_ok=True)
    out = {
        "tag": args.tag,
        "baseline": "S0_gate_none",
        "entry_rank": args.entry_rank,
        "bottom_bucket_krw": args.bottom_bucket,
        "entry_cooldown_days": args.cooldown_days,
        "simulation_id": sim_id,
        "max_days": args.max_days,
        "write_snapshots": bool(args.write_snapshots),
        "results": results,
    }
    out_path = out_dir / f"reset_stress_{args.tag}.json"
    out_path.write_text(
        json.dumps(out, indent=2, ensure_ascii=False, default=str), encoding="utf-8"
    )
    print(f"Wrote {out_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
