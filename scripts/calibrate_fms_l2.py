"""L2 formula hypotheses: evaluate ≤3 structural scorers on sealed val cache.

New session budget (no L1 trial carry-over). Does not edit PRODUCTION params
or Momentum upstream. Reuses L1 feature cache (no panel rebuild).
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path
from typing import Dict

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.logic.fms_features import PRODUCTION_ALIVE_PULLBACK_PARAMS  # noqa: E402
from src.logic.fms_fingerprint import fingerprint_metadata, scorer_fingerprint  # noqa: E402
from src.logic.fms_lab.formulas_l2 import L2_FORMULA_IDS  # noqa: E402
from src.logic.fms_lab.metrics import (  # noqa: E402
    aggregate_metrics,
    beats_baseline,
    summarize_day,
)
from src.logic.fms_lab.panels import score_feature_cache  # noqa: E402
from src.logic.fms_lab.session import (  # noqa: E402
    BudgetExceeded,
    LAB_DIR,
    LabSession,
    MARGINS,
)


def eval_formula_on_cache(cache_path: Path, formula_id: str) -> Dict:
    df = pd.read_parquet(cache_path)
    params = PRODUCTION_ALIVE_PULLBACK_PARAMS
    day_rows = []
    for _asof, g in df.groupby("asof"):
        feats = g.set_index("ticker")
        scores = score_feature_cache(feats, params, formula_id=formula_id)
        panel = feats.copy()
        panel["FMS"] = scores.reindex(panel.index)
        if "FMS_BASE" in panel.columns:
            dq = panel["FMS_BASE"] <= -900
            if "Tradeable" not in panel.columns:
                panel["Tradeable"] = True
            panel.loc[dq, "Tradeable"] = False
        day_rows.append(summarize_day(panel))
    return aggregate_metrics(day_rows)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--session-id", default="l2_prod")
    ap.add_argument(
        "--cache",
        type=Path,
        default=LAB_DIR / "l1_prod" / "cache_val.parquet",
        help="Reuse sealed val feature cache (no panel rebuild)",
    )
    ap.add_argument("--baseline", type=Path, default=LAB_DIR / "baseline_v5.json")
    ap.add_argument("--init-session", action="store_true")
    ap.add_argument("--mark-gate-a", action="store_true")
    args = ap.parse_args()

    sess_path = LAB_DIR / args.session_id / "session_state.json"
    if args.init_session or not sess_path.exists():
        session = LabSession(session_id=args.session_id)
        session.phase = "l2_dev"
        session.notes.append(
            "L2 formula session; hypotheses in logs/fms_lab/l2_hypotheses.md"
        )
        session.save()
        hyp_src = LAB_DIR / "l2_hypotheses.md"
        hyp_dst = LAB_DIR / args.session_id / "l2_hypotheses.md"
        if hyp_src.exists():
            shutil.copy2(hyp_src, hyp_dst)
        print(f"Initialized {session.path}")
    else:
        session = LabSession.load(args.session_id)

    if args.mark_gate_a:
        session.set_gate(
            "A",
            True,
            "inherited epic Gate A (protocol/cache/baseline); fresh L2 budget",
        )
        print("Gate A marked GO")
        if args.init_session and not args.cache.exists():
            return 0

    if args.init_session and not (args.cache and args.cache.exists()):
        return 0

    session.require_gate_a()
    if not args.cache.exists():
        print(f"Missing cache {args.cache}", file=sys.stderr)
        return 2
    if not args.baseline.exists():
        print(f"Missing baseline {args.baseline}", file=sys.stderr)
        return 2

    baseline = json.loads(args.baseline.read_text(encoding="utf-8"))
    base_m = baseline.get("metrics") or {}

    candidates_dir = LAB_DIR / args.session_id / "candidates"
    candidates_dir.mkdir(parents=True, exist_ok=True)
    results = []
    shortlist = []
    best_ic = base_m.get("mean_rank_ic_20")

    if len(L2_FORMULA_IDS) > 3:
        print("Protocol violation: >3 L2 hypotheses", file=sys.stderr)
        return 2

    for formula_id in L2_FORMULA_IDS:
        try:
            metrics = eval_formula_on_cache(args.cache, formula_id)
        except Exception as exc:
            print(f"{formula_id} failed: {exc}", file=sys.stderr)
            continue

        improved = False
        ic = metrics.get("mean_rank_ic_20")
        if best_ic is not None and ic is not None and ic > best_ic + 1e-6:
            best_ic = ic
            improved = True
        try:
            session.record_trial(val_improved=improved)
        except BudgetExceeded as exc:
            print(f"Stop: {exc}")
            break

        ok = beats_baseline(
            metrics,
            base_m,
            min_ic_delta=MARGINS["min_rank_ic_20_delta"],
            min_excess_delta=MARGINS["min_top20_excess_20_delta"],
            max_hit_worsen=MARGINS["max_hit_m7_worsen"],
        )
        params = dict(PRODUCTION_ALIVE_PULLBACK_PARAMS)
        fp = scorer_fingerprint(params, formula_id=formula_id)
        rec = {
            "formula_id": formula_id,
            "params": params,
            "metrics": metrics,
            "beats_baseline": ok,
            "deltas": {
                "rank_ic_20": (
                    None
                    if ic is None or base_m.get("mean_rank_ic_20") is None
                    else ic - base_m["mean_rank_ic_20"]
                ),
                "top20_excess_20": (
                    None
                    if metrics.get("mean_top20_excess_20") is None
                    or base_m.get("mean_top20_excess_20") is None
                    else metrics["mean_top20_excess_20"]
                    - base_m["mean_top20_excess_20"]
                ),
                "hit_m7": (
                    None
                    if metrics.get("mean_top20_hit_m7_30d") is None
                    or base_m.get("mean_top20_hit_m7_30d") is None
                    else metrics["mean_top20_hit_m7_30d"]
                    - base_m["mean_top20_hit_m7_30d"]
                ),
            },
            **fingerprint_metadata(
                params, fms_session_id=args.session_id, formula_id=formula_id
            ),
        }
        with open(candidates_dir / f"{fp}.json", "w", encoding="utf-8") as fh:
            json.dump(rec, fh, indent=2, ensure_ascii=False)
        results.append(rec)
        status = "SHORTLIST" if ok else "reject"
        print(
            f"{status} {formula_id} fp={fp} "
            f"ic20={ic} d_ic={rec['deltas']['rank_ic_20']} "
            f"d_ex={rec['deltas']['top20_excess_20']} "
            f"d_hit={rec['deltas']['hit_m7']}"
        )
        if ok:
            shortlist.append(fp)

    session.shortlist = shortlist[:5]
    session.set_gate(
        "B",
        bool(session.shortlist),
        f"l2 n_shortlist={len(session.shortlist)} / {len(L2_FORMULA_IDS)} hyps",
    )
    session.phase = "l2_rank_done"
    session.save()

    summary = {
        "session_id": args.session_id,
        "baseline_metrics": base_m,
        "hypotheses": results,
        "shortlist": session.shortlist,
        "gate_b": bool(session.shortlist),
    }
    out = LAB_DIR / args.session_id / "l2_rank_report.json"
    out.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Wrote {out} shortlist={session.shortlist}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
