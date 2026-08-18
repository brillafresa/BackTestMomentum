"""Entry-day feature autopsy: dyn buys hard≤30d vs survivors.

Uses snapshot new_buys / hard_stops and rebuilds PRODUCTION FMS features
as-of the buy date from local parquet (no network).

Usage:
  python scripts/fms_entry_autopsy.py --sim-id 20260812_224919
  python scripts/fms_entry_autopsy.py --sim-id 20260812_224919 --max-buys 400
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.analyze_backtest_logs import (  # noqa: E402
    PriceCache,
    SEED,
    build_events,
    configure,
    discover_run_names,
    load_run_snapshots,
)
from src.logic.fms_features import PRODUCTION_FMS_COLUMNS  # noqa: E402
from src.logic.fms_lab.panels import build_asof_feature_rows  # noqa: E402
from src.logic.fms_lab.session import LAB_DIR  # noqa: E402

AUTOPSY_FEATS: Tuple[str, ...] = tuple(PRODUCTION_FMS_COLUMNS) + (
    "Vol20_Ann",
    "R_5D",
    "R_10D",
    "SEG_RET_0_3",
    "SEG_VOL_0_5",
)

# Soft L1 priors: if hard_soon mean > survive mean by this margin → lean down weight.
WEIGHT_HINTS: Dict[str, str] = {
    "SEG_RET_0_5": "w_recent",
    "RECENT_JUMP_SHARE_5D": "w_jump_share",
    "RECENT_UP_DAYS_5D": "w_breadth",
    "STALE_AFTER_RUN": "w_stale_run",
    "MID_DIP_RECOVERY": "w_mid_pos",
    "PRIOR_SUPPORT_SIGN": "w_prior",
    "R_3M": "w_abs",
    "R2_3M": "w_grind",
    "TREND_EFFICIENCY_REWARD_15D": "w_eff",
    "Vol20_Ann": "w_jump_share",
}


def dyn_buy_sample(events: pd.DataFrame) -> pd.DataFrame:
    """Unique dyn (date,ticker) buys with hard_within_30d flag."""
    buys = events[events["event"] == "new_buy"].copy()
    if buys.empty:
        return buys
    g = buys.groupby(["date", "ticker"], as_index=False).agg(
        seed=("seed", "first"),
        ret_20=("ret_20", "first"),
    )
    hs = (
        events[events["event"] == "hard_stop"][["date", "ticker"]]
        .rename(columns={"date": "stop_date"})
        .copy()
    )
    merged = g.merge(hs, on="ticker", how="left")
    merged["hard_within_30d"] = (
        merged["stop_date"].notna()
        & (merged["stop_date"] >= merged["date"])
        & (merged["stop_date"] <= merged["date"] + pd.Timedelta(days=30))
    )
    sample = merged.groupby(["date", "ticker"], as_index=False).agg(
        seed=("seed", "first"),
        ret_20=("ret_20", "first"),
        hard_within_30d=("hard_within_30d", "max"),
    )
    return sample[sample["seed"] == False].copy()  # noqa: E712


def compare_feature_means(
    frame: pd.DataFrame, feature_cols: Sequence[str]
) -> pd.DataFrame:
    """Return mean(hard_soon) - mean(survive) per feature."""
    rows = []
    hard = frame[frame["hard_within_30d"] == True]  # noqa: E712
    surv = frame[frame["hard_within_30d"] == False]  # noqa: E712
    for col in feature_cols:
        if col not in frame.columns:
            continue
        h = pd.to_numeric(hard[col], errors="coerce")
        s = pd.to_numeric(surv[col], errors="coerce")
        if h.notna().sum() < 5 or s.notna().sum() < 5:
            continue
        hm, sm = float(h.mean()), float(s.mean())
        rows.append(
            {
                "feature": col,
                "mean_hard_soon": hm,
                "mean_survive": sm,
                "delta_hard_minus_surv": hm - sm,
                "n_hard": int(h.notna().sum()),
                "n_surv": int(s.notna().sum()),
                "weight_hint": WEIGHT_HINTS.get(col, ""),
            }
        )
    out = pd.DataFrame(rows)
    if out.empty:
        return out
    return out.sort_values("delta_hard_minus_surv", key=lambda s: s.abs(), ascending=False)


def soft_priors_from_delta(delta_df: pd.DataFrame) -> Dict[str, str]:
    """Map large deltas to L1 soft prior notes (not hard caps)."""
    notes: Dict[str, str] = {}
    if delta_df.empty:
        return notes
    for _, r in delta_df.head(12).iterrows():
        w = str(r.get("weight_hint") or "")
        if not w:
            continue
        d = float(r["delta_hard_minus_surv"])
        feat = str(r["feature"])
        if d > 0:
            notes[w] = (
                f"lean DOWN (hard_soon higher on {feat}; Δ={d:.4f})"
            )
        else:
            notes[w] = (
                f"lean UP (survive higher on {feat}; Δ={d:.4f})"
            )
    return notes


def attach_features(
    sample: pd.DataFrame,
    prices: PriceCache,
    *,
    max_buys: int,
    rng: np.random.Generator,
) -> pd.DataFrame:
    if sample.empty:
        return sample
    work = sample
    if len(work) > max_buys:
        work = work.sample(max_buys, random_state=int(rng.integers(0, 1_000_000)))
    # Group by date for one FMS panel call per day
    records: List[Dict[str, Any]] = []
    for buy_date, g in work.groupby("date"):
        tickers = [str(t) for t in g["ticker"].tolist()]
        data_map: Dict[str, pd.DataFrame] = {}
        for t in tickers:
            df = prices.ohlcv(t)
            if df is None or df.empty:
                continue
            sub = df[df.index <= buy_date]
            if len(sub) < 63:
                continue
            data_map[t] = sub
        if not data_map:
            continue
        try:
            feats = build_asof_feature_rows(
                data_map,
                pd.Timestamp(buy_date),
                fx_usdkrw=prices._fx_usd,
                fx_jpykrw=prices._fx_jpy,
                fx_hkdkrw=prices._fx_hkd,
                eligible=list(data_map.keys()),
            )
        except Exception:
            continue
        if feats is None or feats.empty:
            continue
        for _, row in g.iterrows():
            t = str(row["ticker"])
            if t not in feats.index:
                continue
            rec: Dict[str, Any] = {
                "date": pd.Timestamp(buy_date),
                "ticker": t,
                "hard_within_30d": bool(row["hard_within_30d"]),
                "ret_20": row.get("ret_20"),
            }
            for c in AUTOPSY_FEATS:
                if c in feats.columns:
                    val = feats.loc[t, c]
                    rec[c] = float(val) if pd.notna(val) else np.nan
            records.append(rec)
    return pd.DataFrame(records)


def write_report(
    *,
    sim_id: str,
    run_stats: List[Dict[str, Any]],
    delta_df: pd.DataFrame,
    priors: Dict[str, str],
    out_md: Path,
    out_json: Path,
) -> None:
    LAB_DIR.mkdir(parents=True, exist_ok=True)
    payload = {
        "sim_id": sim_id,
        "runs": run_stats,
        "feature_deltas": delta_df.to_dict(orient="records"),
        "soft_priors": priors,
    }
    out_json.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")

    lines = [
        f"# FMS entry autopsy — `{sim_id}`",
        "",
        "Dyn buys (non-seed) split by hard-stop within 30 calendar days. "
        "Features rebuilt as-of buy date via production `alive_pullback` panel.",
        "",
        "## Run summary",
        "",
        "| run | n_feat | pct_hard≤30d | mean_ret20 hard | mean_ret20 surv |",
        "|-----|--------|--------------|-----------------|-----------------|",
    ]
    for r in run_stats:
        lines.append(
            f"| {r['run']} | {r['n_with_features']} | "
            f"{r.get('pct_hard_30d', float('nan')):.1%} | "
            f"{r.get('mean_ret20_hard', float('nan')):.4f} | "
            f"{r.get('mean_ret20_surv', float('nan')):.4f} |"
        )
    lines.extend(["", "## Feature deltas (hard_soon − survive)", ""])
    if delta_df.empty:
        lines.append("_No comparable features._")
    else:
        lines.append(
            "| feature | mean_hard | mean_surv | Δ | weight_hint |"
        )
        lines.append("|---------|-----------|-----------|---|-------------|")
        for _, r in delta_df.head(20).iterrows():
            lines.append(
                f"| {r['feature']} | {r['mean_hard_soon']:.4f} | "
                f"{r['mean_survive']:.4f} | {r['delta_hard_minus_surv']:.4f} | "
                f"{r['weight_hint']} |"
            )
    lines.extend(["", "## Soft L1 priors (band hints only)", ""])
    if not priors:
        lines.append("_None derived._")
    else:
        for w, note in priors.items():
            lines.append(f"- `{w}`: {note}")
    lines.extend(
        [
            "",
            "## Next",
            "",
            "Use soft priors only to interpret L1 search; do not freeze strategy rules. "
            "Run `calibrate_fms_l1.py` after Gate A (baseline + labeled cache).",
            "",
        ]
    )
    out_md.write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--sim-id", default="20260812_224919")
    ap.add_argument("--max-buys", type=int, default=500)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument(
        "--runs",
        nargs="*",
        default=None,
        help="Optional run_ ids (default: all under sim)",
    )
    args = ap.parse_args()

    configure(args.sim_id)
    snap_root = ROOT / "logs" / "snapshots" / args.sim_id
    if not snap_root.exists():
        print(f"Missing snapshots {snap_root}", file=sys.stderr)
        return 1

    prices = PriceCache(ROOT / "data")
    rng = np.random.default_rng(args.seed)
    run_names = args.runs or discover_run_names()
    # Prefer VALID-like runs from pathology (skip known INVALID if present)
    skip = {"run_2", "run_6"}
    run_names = [r for r in run_names if r not in skip]

    all_feat_rows: List[pd.DataFrame] = []
    run_stats: List[Dict[str, Any]] = []

    for run in run_names:
        rows = load_run_snapshots(run)
        if not rows:
            continue
        events = build_events(rows, prices)
        sample = dyn_buy_sample(events)
        feat = attach_features(sample, prices, max_buys=args.max_buys, rng=rng)
        if feat.empty:
            run_stats.append(
                {
                    "run": run,
                    "n_dyn_buys": int(len(sample)),
                    "n_with_features": 0,
                    "pct_hard_30d": float("nan"),
                }
            )
            continue
        hard = feat["hard_within_30d"] == True  # noqa: E712
        run_stats.append(
            {
                "run": run,
                "n_dyn_buys": int(len(sample)),
                "n_with_features": int(len(feat)),
                "pct_hard_30d": float(hard.mean()),
                "mean_ret20_hard": float(
                    pd.to_numeric(feat.loc[hard, "ret_20"], errors="coerce")
                    .dropna()
                    .mean()
                )
                if hard.any()
                else float("nan"),
                "mean_ret20_surv": float(
                    pd.to_numeric(feat.loc[~hard, "ret_20"], errors="coerce")
                    .dropna()
                    .mean()
                )
                if (~hard).any()
                else float("nan"),
            }
        )
        feat["run"] = run
        all_feat_rows.append(feat)
        print(
            f"{run}: dyn={len(sample)} feat={len(feat)} "
            f"hard30={hard.mean():.1%}",
            flush=True,
        )

    if not all_feat_rows:
        print("No feature rows produced", file=sys.stderr)
        return 2

    pooled = pd.concat(all_feat_rows, ignore_index=True)
    delta = compare_feature_means(pooled, AUTOPSY_FEATS)
    priors = soft_priors_from_delta(delta)

    out_md = LAB_DIR / f"entry_autopsy_{args.sim_id}.md"
    out_json = LAB_DIR / f"entry_autopsy_{args.sim_id}.json"
    write_report(
        sim_id=args.sim_id,
        run_stats=run_stats,
        delta_df=delta,
        priors=priors,
        out_md=out_md,
        out_json=out_json,
    )
    print(f"Wrote {out_md}", flush=True)
    print(f"Wrote {out_json}", flush=True)
    for w, note in priors.items():
        print(f"  prior {w}: {note}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
