"""EQ T2: evaluate ≤8 entry-gate hypotheses on aligned val cache."""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.logic.entry_gate import (  # noqa: E402
    EntryGateConfig,
    GATE_CHOP,
    GATE_EXTENSION,
    GATE_TAIL,
    GATE_VOL_CAP,
    T2_GATE_ORDER,
    apply_gate_mask,
    resolve_gate_params,
)
from src.logic.fms_lab.eq_session import gate_b_prime, patch_session_budgets  # noqa: E402
from src.logic.fms_lab.session import BudgetExceeded, LAB_DIR, LabSession  # noqa: E402


def _top20_stats(
    panel: pd.DataFrame, mask: Optional[pd.Series] = None
) -> Tuple[Optional[float], Optional[float], int]:
    a = panel["FMS"].astype(float)
    score_mask = a.notna() & (a > -900)
    ranked = a[score_mask].sort_values(ascending=False).head(20)
    if ranked.empty:
        return None, None, 0
    idx = list(ranked.index)
    if mask is not None:
        idx = [i for i in idx if bool(mask.reindex([i]).fillna(False).iloc[0])]
    if not idx:
        return None, None, 0
    hit = None
    y20 = None
    if "hit_m7_30d" in panel.columns:
        h = panel.loc[idx, "hit_m7_30d"].astype(float).dropna()
        hit = float(h.mean()) if len(h) else None
    if "y_20" in panel.columns:
        y = panel.loc[idx, "y_20"].astype(float).dropna()
        y20 = float(y.mean()) if len(y) else None
    return hit, y20, len(idx)


def eval_gate_on_cache(
    cache: Path, gate_id: str, params: Dict[str, float]
) -> Dict:
    df = pd.read_parquet(cache)
    base_hits: List[float] = []
    base_y: List[float] = []
    cand_hits: List[float] = []
    cand_y: List[float] = []
    n_pass: List[float] = []
    for _asof, g in df.groupby("asof"):
        panel = g.set_index("ticker").copy()
        if "FMS_BASE" in panel.columns:
            panel["FMS"] = panel["FMS_BASE"]
        bh, by, _ = _top20_stats(panel, mask=None)
        if bh is not None:
            base_hits.append(bh)
        if by is not None:
            base_y.append(by)
        gmask = apply_gate_mask(panel, gate_id, params)
        ch, cy, npas = _top20_stats(panel, mask=gmask)
        n_pass.append(float(npas))
        if ch is not None:
            cand_hits.append(ch)
        if cy is not None:
            cand_y.append(cy)

    def mean(xs: List[float]) -> Optional[float]:
        return float(np.mean(xs)) if xs else None

    return {
        "base_hit_m7": mean(base_hits),
        "cand_hit_m7": mean(cand_hits),
        "base_top20_y20": mean(base_y),
        "cand_top20_y20": mean(cand_y),
        "mean_top20_pass_n": mean(n_pass),
    }


def param_candidates(gate_id: str) -> List[Dict[str, float]]:
    if gate_id in ("gate_soft_score", "gate_hit_proxy"):
        # Wider τ so pass_n can stay ≥5 while still trimming tails
        return [{"max_risk": float(t)} for t in np.linspace(1.0, 8.0, 15)]
    if gate_id == GATE_CHOP:
        return [{"max_chop": float(t)} for t in (1.2, 1.5, 2.0, 2.5, 3.5)]
    if gate_id == GATE_VOL_CAP:
        return [{"max_vol20": float(t)} for t in (0.45, 0.55, 0.65, 0.75, 0.85)]
    if gate_id == GATE_EXTENSION:
        return [
            {"max_ext_high": e, "max_neg_frac": n}
            for e, n in (
                (0.06, 0.55),
                (0.08, 0.60),
                (0.10, 0.65),
                (0.12, 0.70),
            )
        ]
    if gate_id == GATE_TAIL:
        return [
            {"max_downside_rms": d, "max_worst_log_loss": w}
            for d, w in (
                (0.015, 0.04),
                (0.020, 0.05),
                (0.025, 0.06),
                (0.035, 0.08),
            )
        ]
    return [resolve_gate_params(gate_id)]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--session-id", default="eq_t2_gate")
    ap.add_argument(
        "--cache",
        type=Path,
        default=LAB_DIR / "eq_t1_align" / "cache_val_aligned.parquet",
    )
    ap.add_argument("--init-session", action="store_true")
    args = ap.parse_args()

    sess_path = LAB_DIR / args.session_id / "session_state.json"
    if args.init_session or not sess_path.exists():
        session = LabSession(session_id=args.session_id)
        session.phase = "eq_t2"
        patch_session_budgets(session, "t2")
        session.set_gate("A", True, "EQ T2 inherits T1 aligned cache")
        hyp = LAB_DIR / "eq_t2_hypotheses.md"
        if hyp.exists():
            shutil.copy2(hyp, LAB_DIR / args.session_id / "eq_t2_hypotheses.md")
        session.save()
        print(f"Initialized {session.path}")
        if args.init_session and not args.cache.exists():
            return 0
    else:
        session = LabSession.load(args.session_id)

    session.require_gate_a()
    if not args.cache.exists():
        print(f"Missing {args.cache}", file=sys.stderr)
        return 2

    candidates_dir = LAB_DIR / args.session_id / "candidates"
    candidates_dir.mkdir(parents=True, exist_ok=True)
    shortlist: List[str] = []
    results: List[Dict] = []

    for gate_id in T2_GATE_ORDER:
        best_rec: Optional[Dict] = None
        for params in param_candidates(gate_id):
            metrics = eval_gate_on_cache(args.cache, gate_id, params)
            ok = False
            if None not in (
                metrics["base_hit_m7"],
                metrics["cand_hit_m7"],
                metrics["base_top20_y20"],
                metrics["cand_top20_y20"],
            ):
                ok = gate_b_prime(
                    base_hit_m7=float(metrics["base_hit_m7"]),
                    cand_hit_m7=float(metrics["cand_hit_m7"]),
                    base_top20_y20=float(metrics["base_top20_y20"]),
                    cand_top20_y20=float(metrics["cand_top20_y20"]),
                    mean_top20_pass_n=float(metrics.get("mean_top20_pass_n") or 0.0),
                )
            try:
                session.record_trial(val_improved=ok)
            except BudgetExceeded as exc:
                print(f"Stop: {exc}")
                session.shortlist = shortlist[:5]
                session.set_gate("B", bool(shortlist), str(exc))
                session.save()
                return 1

            cfg = EntryGateConfig(gate_id=gate_id, params=params)
            rec = {
                "gate_id": gate_id,
                "params": params,
                "metrics": metrics,
                "beats_b_prime": ok,
                **cfg.to_meta(),
            }
            if best_rec is None:
                best_rec = rec
            elif ok and not best_rec["beats_b_prime"]:
                best_rec = rec
            elif ok and best_rec["beats_b_prime"]:
                if (metrics["cand_hit_m7"] or 1.0) < (
                    best_rec["metrics"]["cand_hit_m7"] or 1.0
                ):
                    best_rec = rec
            elif not ok and not best_rec["beats_b_prime"]:
                if (metrics["cand_hit_m7"] or 1.0) < (
                    best_rec["metrics"].get("cand_hit_m7") or 1.0
                ):
                    best_rec = rec

        if best_rec is None:
            continue
        fp = best_rec["entry_gate_fingerprint"]
        with open(candidates_dir / f"{fp}.json", "w", encoding="utf-8") as fh:
            json.dump(best_rec, fh, indent=2)
        results.append(best_rec)
        status = "SHORTLIST" if best_rec["beats_b_prime"] else "reject"
        m = best_rec["metrics"]
        print(
            f"{status} {gate_id} fp={fp} "
            f"hit {m.get('base_hit_m7')}->{m.get('cand_hit_m7')} "
            f"y20 {m.get('base_top20_y20')}->{m.get('cand_top20_y20')} "
            f"pass_n={m.get('mean_top20_pass_n')}"
        )
        if best_rec["beats_b_prime"]:
            shortlist.append(fp)

    session.shortlist = shortlist[:5]
    session.set_gate(
        "B",
        bool(session.shortlist),
        f"eq t2 n_shortlist={len(session.shortlist)}",
    )
    session.phase = "eq_t2_rank_done"
    session.save()
    out = LAB_DIR / args.session_id / "eq_t2_rank_report.json"
    out.write_text(
        json.dumps(
            {"shortlist": shortlist, "results": results, "gate_b": bool(shortlist)},
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"Wrote {out} shortlist={shortlist}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
