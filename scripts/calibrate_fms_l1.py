"""L1 alive_pullback weight search with hard budget caps.

Requires Gate A GO on the lab session. Does not edit PRODUCTION in place.
Does not modify Momentum upstream.
"""

from __future__ import annotations

import argparse
import copy
import json
import sys
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.logic.fms_features import PRODUCTION_ALIVE_PULLBACK_PARAMS  # noqa: E402
from src.logic.fms_fingerprint import fingerprint_metadata, scorer_fingerprint  # noqa: E402
from src.logic.fms_lab.metrics import (  # noqa: E402
    aggregate_metrics,
    beats_baseline,
    summarize_day,
)
from src.logic.fms_lab.panels import score_feature_cache  # noqa: E402
from src.logic.fms_lab.session import (  # noqa: E402
    BUDGETS,
    MARGINS,
    BudgetExceeded,
    LabSession,
    LAB_DIR,
)


PARAM_KEYS = list(PRODUCTION_ALIVE_PULLBACK_PARAMS.keys())


def sample_params(
    rng: np.random.Generator,
    *,
    soft_priors: Optional[Dict[str, str]] = None,
) -> Dict[str, float]:
    """Log-scale multipliers around PRODUCTION (bounded).

    soft_priors maps weight key → note containing UP/DOWN (from entry autopsy).
    DOWN prefers multipliers in [0.25, 1]; UP prefers [1, 4].
    """
    base = PRODUCTION_ALIVE_PULLBACK_PARAMS
    out: Dict[str, float] = {}
    for k, v in base.items():
        lean = ""
        if soft_priors and k in soft_priors:
            lean = str(soft_priors[k]).upper()
        if k == "pow_recent":
            if "DOWN" in lean:
                out[k] = float(np.clip(rng.uniform(0.5, 0.9), 0.5, 1.2))
            elif "UP" in lean:
                out[k] = float(np.clip(rng.uniform(0.8, 1.2), 0.5, 1.2))
            else:
                out[k] = float(np.clip(rng.uniform(0.5, 1.2), 0.5, 1.2))
        elif k == "floor":
            if "DOWN" in lean:
                out[k] = float(v * float(rng.uniform(0.5, 1.0)))
            elif "UP" in lean:
                out[k] = float(v * float(rng.uniform(1.0, 1.5)))
            else:
                out[k] = float(v * float(rng.uniform(0.5, 1.5)))
        else:
            if "DOWN" in lean:
                mult = float(np.exp(rng.uniform(np.log(0.25), np.log(1.0))))
            elif "UP" in lean:
                mult = float(np.exp(rng.uniform(np.log(1.0), np.log(4.0))))
            else:
                mult = float(np.exp(rng.uniform(np.log(0.25), np.log(4.0))))
            out[k] = float(v * mult)
    return out


def eval_params_on_cache(
    cache_path: Path, params: Dict[str, float]
) -> Dict:
    """Evaluate params on a labeled cache parquet with feature columns + y_*."""
    df = pd.read_parquet(cache_path)
    day_rows = []
    for asof, g in df.groupby("asof"):
        feats = g.set_index("ticker")
        scores = score_feature_cache(feats, params)
        panel = feats.copy()
        panel["FMS"] = scores.reindex(panel.index)
        # restore DQ as Tradeable=False (Momentum v5.1.0; keep pure FMS)
        if "FMS_BASE" in panel.columns:
            dq = panel["FMS_BASE"] <= -900
            if "Tradeable" not in panel.columns:
                panel["Tradeable"] = True
            panel.loc[dq, "Tradeable"] = False
        day_rows.append(summarize_day(panel))
    return aggregate_metrics(day_rows)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--session-id", required=True)
    ap.add_argument("--cache", type=Path, help="Labeled feature cache parquet")
    ap.add_argument("--baseline", type=Path, default=LAB_DIR / "baseline_v5.json")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument(
        "--soft-priors-json",
        type=Path,
        default=None,
        help="Optional entry_autopsy_*.json; uses soft_priors to bias sampling",
    )
    ap.add_argument(
        "--init-session",
        action="store_true",
        help="Create session state without searching",
    )
    ap.add_argument(
        "--mark-gate-a",
        action="store_true",
        help="Mark Gate A GO (only after checklist is true)",
    )
    args = ap.parse_args()

    sess_path = LAB_DIR / args.session_id / "session_state.json"
    if args.init_session or not sess_path.exists():
        session = LabSession(session_id=args.session_id)
        session.phase = "dev"
        session.save()
        print(f"Initialized {session.path}")
    else:
        session = LabSession.load(args.session_id)

    if args.mark_gate_a:
        session.set_gate("A", True, "manual mark — ensure P0–P7 complete")
        print("Gate A marked GO")
        return 0

    if args.init_session and args.cache is None:
        return 0

    session.require_gate_a()
    if args.cache is None or not args.cache.exists():
        print("Need --cache labeled parquet for search", file=sys.stderr)
        return 2
    if not args.baseline.exists():
        print(f"Missing baseline {args.baseline}", file=sys.stderr)
        return 2

    baseline = json.loads(args.baseline.read_text(encoding="utf-8"))
    base_m = baseline.get("metrics") or {}

    rng = np.random.default_rng(args.seed)
    soft_priors: Dict[str, str] = {}
    if args.soft_priors_json and args.soft_priors_json.exists():
        soft_priors = dict(
            json.loads(args.soft_priors_json.read_text(encoding="utf-8")).get(
                "soft_priors"
            )
            or {}
        )
        print(f"soft_priors keys={list(soft_priors.keys())}", flush=True)
    candidates_dir = LAB_DIR / args.session_id / "candidates"
    candidates_dir.mkdir(parents=True, exist_ok=True)
    shortlist = []

    # Trial 0 = production baseline on cache
    try:
        session.record_trial(val_improved=False)
    except BudgetExceeded as exc:
        print(exc)
        return 1

    best_val = base_m.get("mean_rank_ic_20")
    for i in range(1, BUDGETS["max_ranking_trials"]):
        params = sample_params(rng, soft_priors=soft_priors or None)
        try:
            metrics = eval_params_on_cache(args.cache, params)
        except Exception as exc:
            print(f"trial {i} failed: {exc}")
            continue
        improved = False
        if best_val is not None and metrics.get("mean_rank_ic_20") is not None:
            if metrics["mean_rank_ic_20"] > best_val + 1e-6:
                best_val = metrics["mean_rank_ic_20"]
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
        rec = {
            "trial": session.trial_count,
            "params": params,
            "metrics": metrics,
            "beats_baseline": ok,
            **fingerprint_metadata(params, fms_session_id=args.session_id),
        }
        fp = scorer_fingerprint(params)
        with open(candidates_dir / f"{fp}.json", "w", encoding="utf-8") as fh:
            json.dump(rec, fh, indent=2, ensure_ascii=False)
        if ok:
            shortlist.append(fp)
            print(f"shortlist+ {fp} ic20={metrics.get('mean_rank_ic_20')}")

    session.shortlist = shortlist[:5]
    session.set_gate("B", bool(session.shortlist), f"n_shortlist={len(session.shortlist)}")
    session.phase = "l1_done"
    session.save()
    print(
        f"Done trials={session.trial_count} shortlist={session.shortlist}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
