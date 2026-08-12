"""EQ T3 dual-score admit hypotheses (≤3). Runs only after T2 Gate B/C fail."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.logic.entry_gate import apply_gate_mask, linear_risk_score  # noqa: E402
from src.logic.fms_lab.eq_session import gate_b_prime, patch_session_budgets  # noqa: E402
from src.logic.fms_lab.session import BudgetExceeded, LAB_DIR, LabSession  # noqa: E402

T3_IDS = (
    "dual_lexicographic_m15",
    "dual_blend_rank",
    "dual_survival_primary",
)


def _panel_metrics(panel: pd.DataFrame, selected: List[str]) -> Dict[str, Optional[float]]:
    if not selected:
        return {"hit_m7": None, "y20": None, "n": 0}
    hit = None
    y20 = None
    if "hit_m7_30d" in panel.columns:
        h = panel.loc[selected, "hit_m7_30d"].astype(float).dropna()
        hit = float(h.mean()) if len(h) else None
    if "y_20" in panel.columns:
        y = panel.loc[selected, "y_20"].astype(float).dropna()
        y20 = float(y.mean()) if len(y) else None
    return {"hit_m7": hit, "y20": y20, "n": len(selected)}


def select_tickers(panel: pd.DataFrame, dual_id: str, lam: float = 1.0) -> List[str]:
    a = panel["FMS"].astype(float)
    mask = a.notna() & (a > -900)
    ranked = a[mask].sort_values(ascending=False)
    top20 = list(ranked.head(20).index)
    risk = pd.Series(
        {i: linear_risk_score(panel.loc[i].to_dict()) for i in panel.index},
        dtype=float,
    )
    if dual_id == "dual_lexicographic_m15":
        # re-rank Top20 by ascending risk; take 15
        sub = risk.reindex(top20).dropna().sort_values()
        return list(sub.head(15).index)
    if dual_id == "dual_blend_rank":
        # FMS' = FMS - λ * risk; Top20 by blend
        blend = a[mask] - lam * risk.reindex(a[mask].index).fillna(0.0)
        return list(blend.sort_values(ascending=False).head(20).index)
    if dual_id == "dual_survival_primary":
        # risk filter then FMS Top20
        ok = risk <= risk.median()
        pool = a[mask & ok.reindex(a.index).fillna(False)]
        return list(pool.sort_values(ascending=False).head(20).index)
    raise KeyError(dual_id)


def eval_dual(cache: Path, dual_id: str, lam: float = 1.0) -> Dict:
    df = pd.read_parquet(cache)
    base_h, base_y, cand_h, cand_y = [], [], [], []
    for _asof, g in df.groupby("asof"):
        panel = g.set_index("ticker").copy()
        if "FMS_BASE" in panel.columns:
            panel["FMS"] = panel["FMS_BASE"]
        base = select_tickers(panel, "dual_lexicographic_m15")  # placeholder
        # ungated top20 baseline
        a = panel["FMS"].astype(float)
        top20 = list(a[a.notna() & (a > -900)].sort_values(ascending=False).head(20).index)
        bm = _panel_metrics(panel, top20)
        cm = _panel_metrics(panel, select_tickers(panel, dual_id, lam=lam))
        if bm["hit_m7"] is not None:
            base_h.append(bm["hit_m7"])
        if bm["y20"] is not None:
            base_y.append(bm["y20"])
        if cm["hit_m7"] is not None:
            cand_h.append(cm["hit_m7"])
        if cm["y20"] is not None:
            cand_y.append(cm["y20"])
    return {
        "base_hit_m7": float(np.mean(base_h)) if base_h else None,
        "cand_hit_m7": float(np.mean(cand_h)) if cand_h else None,
        "base_top20_y20": float(np.mean(base_y)) if base_y else None,
        "cand_top20_y20": float(np.mean(cand_y)) if cand_y else None,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--session-id", default="eq_t3_dual")
    ap.add_argument(
        "--cache",
        type=Path,
        default=LAB_DIR / "eq_t1_align" / "cache_val_aligned.parquet",
    )
    ap.add_argument("--init-session", action="store_true")
    args = ap.parse_args()

    if args.init_session or not (LAB_DIR / args.session_id / "session_state.json").exists():
        session = LabSession(session_id=args.session_id)
        session.phase = "eq_t3"
        patch_session_budgets(session, "t3")
        session.set_gate("A", True, "EQ T3 after T2 fail")
        session.save()
        if args.init_session:
            print(f"Initialized {session.path}")
            return 0
    else:
        session = LabSession.load(args.session_id)

    session.require_gate_a()
    shortlist = []
    results = []
    cand_dir = LAB_DIR / args.session_id / "candidates"
    cand_dir.mkdir(parents=True, exist_ok=True)

    for dual_id in T3_IDS:
        lams = [1.0] if dual_id != "dual_blend_rank" else [0.5, 1.0, 2.0, 4.0]
        best = None
        for lam in lams:
            try:
                session.record_trial(val_improved=False)
            except BudgetExceeded as exc:
                print(exc)
                break
            metrics = eval_dual(args.cache, dual_id, lam=lam)
            ok = False
            if None not in (
                metrics["base_hit_m7"],
                metrics["cand_hit_m7"],
                metrics["base_top20_y20"],
                metrics["cand_top20_y20"],
            ):
                ok = gate_b_prime(
                    base_hit_m7=metrics["base_hit_m7"],
                    cand_hit_m7=metrics["cand_hit_m7"],
                    base_top20_y20=metrics["base_top20_y20"],
                    cand_top20_y20=metrics["cand_top20_y20"],
                )
            rec = {
                "dual_id": dual_id,
                "lam": lam,
                "metrics": metrics,
                "beats_b_prime": ok,
            }
            if best is None or (ok and not best["beats_b_prime"]):
                best = rec
            elif ok and (metrics["cand_hit_m7"] or 1) < (best["metrics"]["cand_hit_m7"] or 1):
                best = rec
        if best is None:
            continue
        fp = f"{dual_id}_{best['lam']}"
        (cand_dir / f"{fp}.json").write_text(json.dumps(best, indent=2), encoding="utf-8")
        results.append(best)
        print(
            f"{'SHORTLIST' if best['beats_b_prime'] else 'reject'} {dual_id} "
            f"lam={best['lam']} hit {best['metrics']}"
        )
        if best["beats_b_prime"]:
            shortlist.append(fp)

    session.shortlist = shortlist
    session.set_gate("B", bool(shortlist), f"t3 n={len(shortlist)}")
    session.phase = "eq_t3_done"
    session.save()
    out = LAB_DIR / args.session_id / "eq_t3_rank_report.json"
    out.write_text(json.dumps({"shortlist": shortlist, "results": results}, indent=2), encoding="utf-8")
    print(f"Wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
