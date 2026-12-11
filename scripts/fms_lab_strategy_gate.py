"""Frozen-strategy gate BT helper (budget ≤8 / session).

Injects candidate FMS params into Backtester. Does not edit Momentum upstream.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, Optional

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.storage import StorageManager  # noqa: E402
from src.engine.backtester import Backtester  # noqa: E402
from src.logic.entry_gate import (  # noqa: E402
    EntryGateConfig,
    resolve_gate_params,
)
from src.logic.fms_lab.session import BudgetExceeded, LAB_DIR, LabSession  # noqa: E402


def _resolve_params(
    params: Optional[Dict[str, float]], formula_id: Optional[str]
) -> Optional[Dict[str, float]]:
    if formula_id and formula_id.startswith("alive_pullback_l3_"):
        from src.logic.fms_lab.formulas_l3 import l3_params

        return l3_params(params)
    return params


def _load_params(path: Path) -> Dict[str, float]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if "params" in data:
        return {k: float(v) for k, v in data["params"].items()}
    return {k: float(v) for k, v in data.items()}


def _master_list(*, aligned: bool, ticker_limit: int, fixtures: bool) -> list:
    if fixtures:
        data_dir = ROOT / "tests" / "fixtures" / "ohlcv"
        return [p.stem for p in data_dir.glob("*.parquet")]
    tickers: list = []
    for name in (
        "screened_universe.csv",
        "korean_universe.csv",
        "hongkong_universe.csv",
    ):
        p = ROOT / "universe" / name
        if p.exists():
            tickers.extend(pd.read_csv(p).iloc[:, 0].astype(str).tolist())
    tickers = list(dict.fromkeys(tickers))
    # Always keep production seed names in the gate universe when present.
    seeds = ["VOO", "QQQ", "IAU", "102110.KS"]
    head = [t for t in seeds if t in tickers]
    rest = [t for t in tickers if t not in head]
    if not aligned:
        # Legacy FMS-lab head truncation (after seeds)
        return (head + rest)[: min(150, ticker_limit)]
    return (head + rest)[:ticker_limit]


def run_gate_bt(
    *,
    session: LabSession,
    start: str,
    end: str,
    params: Optional[Dict[str, float]],
    simulation_id: str,
    run_id: int,
    fixtures: bool,
    formula_id: Optional[str] = None,
    entry_gate_id: Optional[str] = None,
    entry_gate_params: Optional[Dict[str, float]] = None,
    aligned: bool = False,
    ticker_limit: int = 400,
) -> Dict:
    session.record_bt()
    if fixtures:
        data_dir = ROOT / "tests" / "fixtures" / "ohlcv"
        storage = StorageManager(data_dir=str(data_dir))
        log_dir = ROOT / "tests" / "fixtures" / "logs" / "fms_gate"
    else:
        data_dir = ROOT / "data"
        storage = StorageManager(data_dir=str(data_dir))
        log_dir = LAB_DIR / session.session_id / "gate_bt"

    master = _master_list(
        aligned=aligned or bool(entry_gate_id),
        ticker_limit=ticker_limit,
        fixtures=fixtures,
    )
    if entry_gate_id is None:
        gate = EntryGateConfig.production()
    else:
        gate = EntryGateConfig(
            gate_id=entry_gate_id,
            params=resolve_gate_params(entry_gate_id, entry_gate_params),
        )

    log_dir.mkdir(parents=True, exist_ok=True)
    use_params = _resolve_params(params, formula_id)
    bt = Backtester(
        start_date=pd.Timestamp(start),
        end_date=pd.Timestamp(end),
        storage=storage,
        simulation_id=simulation_id,
        run_id=run_id,
        fms_params=use_params,
        fms_session_id=session.session_id,
        fms_formula_id=formula_id,
        entry_gate=gate,
        seed_symbols=["VOO", "QQQ", "IAU", "102110.KS"],
        write_snapshots=False,
        strategy_preset="legacy_v125",
    )
    bt.log_dir = str(log_dir)
    bt.snapshot_dir = str(Path(bt.log_dir) / "snapshots")
    bt.state_file = str(Path(bt.log_dir) / "simulation_state.json")
    Path(bt.snapshot_dir).mkdir(parents=True, exist_ok=True)
    bt.set_master_list(master)
    bt.run()
    if not bt.history:
        return {"ok": False, "reason": "empty_history"}
    eq0 = float(bt.history[0]["equity"])
    eq1 = float(bt.history[-1]["equity"])
    n_hard = sum(len((h.get("events") or {}).get("hard_stops") or []) for h in bt.history)
    n_buys = sum(len((h.get("events") or {}).get("new_buys") or []) for h in bt.history)
    return {
        "ok": True,
        "start": start,
        "end": end,
        "total_return": eq1 / eq0 - 1.0 if eq0 else None,
        "n_hard": n_hard,
        "n_buys": n_buys,
        "hard_rate": (n_hard / n_buys) if n_buys else None,
        "scorer_fingerprint": bt._fms_meta.get("scorer_fingerprint"),
        "production_fingerprint": bt._fms_meta.get("production_fingerprint"),
        "entry_gate_id": bt._fms_meta.get("entry_gate_id"),
        "entry_gate_fingerprint": bt._fms_meta.get("entry_gate_fingerprint"),
        "aligned_master": aligned or bool(entry_gate_id),
        "ticker_limit": ticker_limit,
        "log_dir": str(log_dir),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--session-id", required=True)
    ap.add_argument("--start", required=True)
    ap.add_argument("--end", required=True)
    ap.add_argument("--params-json", type=Path, default=None)
    ap.add_argument("--simulation-id", default="fms_gate")
    ap.add_argument("--run-id", type=int, default=1)
    ap.add_argument("--fixtures", action="store_true")
    ap.add_argument(
        "--require-gate-b",
        action="store_true",
        help="Refuse unless Gate B is GO",
    )
    ap.add_argument(
        "--formula-id",
        default=None,
        help="Optional L2/L3 formula_id (production default)",
    )
    ap.add_argument("--entry-gate-id", default=None)
    ap.add_argument("--entry-gate-json", type=Path, default=None)
    ap.add_argument("--aligned", action="store_true")
    ap.add_argument("--ticker-limit", type=int, default=400)
    args = ap.parse_args()

    session = LabSession.load(args.session_id)
    if args.require_gate_b and not session.gate_go.get("B"):
        print("Gate B not GO", file=sys.stderr)
        return 2

    params = _load_params(args.params_json) if args.params_json else None
    gate_params = (
        _load_params(args.entry_gate_json) if args.entry_gate_json else None
    )
    try:
        result = run_gate_bt(
            session=session,
            start=args.start,
            end=args.end,
            params=params,
            simulation_id=args.simulation_id,
            run_id=args.run_id,
            fixtures=args.fixtures,
            formula_id=args.formula_id,
            entry_gate_id=args.entry_gate_id,
            entry_gate_params=gate_params,
            aligned=args.aligned,
            ticker_limit=args.ticker_limit,
        )
    except BudgetExceeded as exc:
        print(exc, file=sys.stderr)
        return 1

    out = LAB_DIR / args.session_id / f"gate_bt_run{args.run_id}.json"
    out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))
    return 0 if result.get("ok") else 3


if __name__ == "__main__":
    raise SystemExit(main())
