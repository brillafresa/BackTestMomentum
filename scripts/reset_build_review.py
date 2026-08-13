"""
Build Strategy Reset deliverables from alpha_analysis JSON + CSV.

Writes:
  logs/analysis/reset_scorecard_<sim>.json|.md
  logs/analysis/reset_pathology_<sim>.md
  logs/analysis/reset_lever_map_<sim>.md
  logs/analysis/reset_shortlist_<sim>.md
  logs/analysis/reset_fixed_windows.json

Usage:
  python scripts/reset_build_review.py --sim-id 20260812_224919
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Optional

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "logs" / "analysis"


def load_analysis(sim_id: str, path: Optional[Path]) -> Dict[str, Any]:
    p = path or (OUT / f"alpha_analysis_{sim_id}.json")
    with open(p, encoding="utf-8") as fh:
        return json.load(fh)


def _f(x: Any, default: float = 0.0) -> float:
    try:
        if x is None:
            return default
        return float(x)
    except (TypeError, ValueError):
        return default


def build_scorecard(report: Dict[str, Any]) -> Dict[str, Any]:
    rows: List[Dict[str, Any]] = []
    for name, run in sorted((report.get("runs") or {}).items()):
        csv = run.get("csv") or {}
        integ = run.get("integrity") or {}
        bq = run.get("buy_quality") or {}
        hs = (run.get("buckets") or {}).get("hard_stop") or {}
        tr = _f(csv.get("total_return"))
        vr = _f(csv.get("voo_return"))
        rows.append(
            {
                "run": name,
                "partial": bool(run.get("partial")),
                "verdict": integ.get("verdict"),
                "alpha_usable": bool(run.get("alpha_usable")),
                "start": csv.get("start_date") or run.get("date_start"),
                "end": csv.get("end_date") or run.get("date_end"),
                "total_return": tr,
                "voo_return": vr,
                "excess": tr - vr,
                "mdd": _f(csv.get("mdd")),
                "cagr": _f(csv.get("cagr")),
                "n_hard": hs.get("n"),
                "pct_dyn_hard_30d": bq.get("pct_dyn_hard_within_30d"),
                "mean_ret20_survive": bq.get("mean_ret20_if_survive"),
                "mean_ret20_hard_soon": bq.get("mean_ret20_if_hard_soon"),
                "integrity_reason": integ.get("reason"),
            }
        )

    valid = [r for r in rows if r["alpha_usable"] and not r["partial"]]
    invalid = [r for r in rows if not r["alpha_usable"]]
    excluded = [r for r in rows if r["partial"]]

    def _median(vals: List[float]) -> Optional[float]:
        if not vals:
            return None
        s = sorted(vals)
        mid = len(s) // 2
        return s[mid] if len(s) % 2 else 0.5 * (s[mid - 1] + s[mid])

    summary = {
        "n_valid": len(valid),
        "n_invalid": len(invalid),
        "n_excluded_partial": len(excluded),
        "median_excess_valid": _median([r["excess"] for r in valid]),
        "median_mdd_valid": _median([r["mdd"] for r in valid]),
        "median_total_return_valid": _median([r["total_return"] for r in valid]),
        "share_underperform_voo": (
            sum(1 for r in valid if r["excess"] < 0) / len(valid) if valid else None
        ),
        "share_severe_under_voo_10pp": (
            sum(1 for r in valid if r["excess"] < -0.10) / len(valid) if valid else None
        ),
    }
    return {
        "framing": {
            "baseline": "S0_pre_gate_vol_cap",
            "batch_role": "observational_gated_not_S0_baseline",
            "simulation_id": report.get("simulation_id"),
            "strategy_version_context": report.get("strategy_version_context"),
            "primary_alpha_run": report.get("primary_alpha_run"),
        },
        "summary": summary,
        "runs": rows,
    }


def write_scorecard_md(sc: Dict[str, Any], path: Path) -> None:
    s = sc["summary"]
    lines = [
        "# Reset scorecard (observational batch)",
        "",
        f"- Simulation: `{sc['framing']['simulation_id']}`",
        f"- Framing: **not** S0 baseline — `{sc['framing']['batch_role']}`",
        f"- Primary pathology run: `{sc['framing']['primary_alpha_run']}`",
        "",
        "## VALID summary",
        "",
        f"- n_valid={s['n_valid']} invalid={s['n_invalid']} partial_excl={s['n_excluded_partial']}",
        f"- median excess vs VOO: {s['median_excess_valid']}",
        f"- median MDD: {s['median_mdd_valid']}",
        f"- share excess<0: {s['share_underperform_voo']}",
        f"- share excess<-10pp: {s['share_severe_under_voo_10pp']}",
        "",
        "## Per run",
        "",
        "| run | verdict | excess | total | VOO | MDD | dyn_hard_30d |",
        "|-----|---------|--------|-------|-----|-----|--------------|",
    ]
    for r in sc["runs"]:
        lines.append(
            f"| {r['run']} | {r['verdict']} | {r['excess']:.4f} | {r['total_return']:.4f} | "
            f"{r['voo_return']:.4f} | {r['mdd']:.4f} | {r.get('pct_dyn_hard_30d')} |"
        )
    lines.extend(
        [
            "",
            "Interpretation rule: do **not** attribute scores to `gate_vol_cap`.",
            "Use only for pathology / integrity. Improvement A/B uses S0 (`gate_none`).",
            "",
        ]
    )
    path.write_text("\n".join(lines), encoding="utf-8")


def write_pathology(report: Dict[str, Any], sc: Dict[str, Any], path: Path) -> None:
    primary = report.get("primary_alpha_run")
    lines = [
        "# Reset pathology (P2)",
        "",
        "Evidence from VALID observational runs only. Gate skips are memo-level if present.",
        "",
    ]
    for r in sc["runs"]:
        if not r["alpha_usable"] or r["partial"]:
            continue
        name = r["run"]
        run = (report.get("runs") or {}).get(name) or {}
        hs = (run.get("buckets") or {}).get("hard_stop") or {}
        liq = (run.get("buckets") or {}).get("new_liquidating") or {}
        bq = run.get("buy_quality") or {}
        cf = (run.get("counterfactuals") or {}).get("hard_stop") or {}
        regimes = run.get("regimes") or {}
        worst = regimes.get("worst_excess_weeks") or []
        labels = [w.get("label") for w in worst[:5] if isinstance(w, dict)]
        mark = " **(primary)**" if name == primary else ""
        lines.extend(
            [
                f"## {name}{mark}",
                "",
                f"- Window: {r['start']} → {r['end']}",
                f"- Excess vs VOO: {r['excess']:.2%} (total {r['total_return']:.2%}, VOO {r['voo_return']:.2%})",
                f"- MDD: {r['mdd']:.2%}",
                f"- Hard stops n={hs.get('n')}; recover_exit_20d={hs.get('pct_recovered_exit_20d')}; "
                f"mean_ret_20={hs.get('mean_ret_20')}",
                f"- Dyn buys hard≤30d: {bq.get('pct_dyn_hard_within_30d')}; "
                f"ret20 survive={bq.get('mean_ret20_if_survive')} vs hard_soon={bq.get('mean_ret20_if_hard_soon')}",
                f"- new_liquidating n={liq.get('n')}; mean_ret_20={liq.get('mean_ret_20')}",
                f"- CF widen 7→10 (diagnostic only): {cf.get('widen_stop_7_to_10_est_pp')}",
                f"- Worst-week labels (sample): {labels}",
                f"- Cum excess end: {regimes.get('cum_excess_end')}",
                "",
            ]
        )
        for h in run.get("hypotheses") or []:
            lines.append(f"- Draft [{h.get('impact')}]: `{h.get('id')}` — {h.get('statement')}")
        lines.append("")

    # Cross-run themes without gate attribution
    valid = [r for r in sc["runs"] if r["alpha_usable"] and not r["partial"]]
    hard_rates = [r.get("pct_dyn_hard_30d") for r in valid if r.get("pct_dyn_hard_30d") is not None]
    lines.extend(
        [
            "## Cross-run themes (no gate attribution)",
            "",
            f"- VALID n={len(valid)}; median excess={sc['summary']['median_excess_valid']}",
            f"- Dyn hard-within-30d rates: {hard_rates}",
            "- Severe VOO miss concentrated where bull benchmark + flat/weak strategy (see run_1 / run_5).",
            "- INVALID equity blow-up is an **accounting/FX bug track**, not a strategy lever.",
            "",
        ]
    )
    path.write_text("\n".join(lines), encoding="utf-8")


def write_lever_map(report: Dict[str, Any], sc: Dict[str, Any], path: Path) -> None:
    """Rescore levers from S0 + observational evidence (equal-weight gate)."""
    valid = [r for r in sc["runs"] if r["alpha_usable"] and not r["partial"]]
    hard_rates = [
        float(r["pct_dyn_hard_30d"])
        for r in valid
        if r.get("pct_dyn_hard_30d") is not None
    ]
    avg_hard = sum(hard_rates) / len(hard_rates) if hard_rates else None
    under = sc["summary"].get("share_underperform_voo")
    severe = sc["summary"].get("share_severe_under_voo_10pp")

    # Evidence-driven scores (not EQ epic narrative)
    levers = [
        {
            "lever": "FX_accounting",
            "status": "bug_track",
            "impact": "critical",
            "evidence": "INVALID run(s) with equity blow-up / possible FX=1 stickiness",
            "note": "Fix before trusting any huge-return window; not a strategy hypothesis",
        },
        {
            "lever": "new_entry_Top20",
            "status": "experiment_candidate" if (avg_hard is not None and avg_hard >= 0.15) else "diagnose_only",
            "impact": "high",
            "evidence": f"avg pct_dyn_hard_within_30d={avg_hard}",
            "note": "S0 already uses Top20; candidates = stricter admit / churn cut — not FMS rewrite",
        },
        {
            "lever": "daily_sizing_buckets",
            "status": "experiment_candidate" if (under is not None and under >= 0.5) else "diagnose_only",
            "impact": "high",
            "evidence": f"share excess<0 = {under}; severe<-10pp = {severe}",
            "note": "Bull windows underperform VOO → capital may over-allocate to weak mid/low FMS",
        },
        {
            "lever": "hard_stop_-7pct",
            "status": "do_not_touch",
            "impact": "high",
            "evidence": "widen CF is look-ahead; prior principle: do not global-widen",
            "note": "Diagnostic only",
        },
        {
            "lever": "priority2_trend_exit",
            "status": "diagnose_only",
            "impact": "medium",
            "evidence": "See per-run new_liquidating mean_ret_20 in pathology",
            "note": "Promote only if early-bounce rate high on VALID sample",
        },
        {
            "lever": "trailing_stop",
            "status": "do_not_touch",
            "impact": "medium",
            "evidence": "Secondary vs hard-stop / entry churn in observational sample",
            "note": "Freeze unless pathology shows trail-dominated loss",
        },
        {
            "lever": "FMS_alive_pullback_weights",
            "status": "do_not_touch",
            "impact": "high",
            "evidence": "Prior RankIC work ≠ portfolio feel; out of scope unless ranking clearly broken",
            "note": "Default leave S0 FMS unchanged",
        },
        {
            "lever": "FMS_penalty_-999",
            "status": "diagnose_only",
            "impact": "medium",
            "evidence": "Needs holdings with -999 still accumulating min size",
            "note": "Only if pathology shows persistent penalty names eating budget",
        },
        {
            "lever": "universe_screens",
            "status": "do_not_touch",
            "impact": "medium",
            "evidence": "No screen-break signal in this batch summary",
            "note": "Freeze first cycle",
        },
        {
            "lever": "entry_Vol20_cap_gate_vol_cap",
            "status": "do_not_touch",
            "impact": "medium",
            "evidence": "No privileged re-test; no independent S0 A/B in this observational batch",
            "note": "Equal-weight only if later evidence; else ignore / keep gate_none for experiments",
        },
        {
            "lever": "slot100_force_liq_rescue",
            "status": "diagnose_only",
            "impact": "medium",
            "evidence": "Cash/slot pressure not quantified in scorecard yet",
            "note": "Inspect force-liq frequency if sizing experiments proceed",
        },
    ]

    lines = [
        "# Lever map from S0 (P3)",
        "",
        "Baseline for scoring = **S0 (gate_none)**. Observational gated batch informs pathology only.",
        "",
        "| lever | status | impact | evidence |",
        "|-------|--------|--------|----------|",
    ]
    for L in levers:
        lines.append(
            f"| `{L['lever']}` | {L['status']} | {L['impact']} | {L['evidence']} |"
        )
    lines.extend(["", "## Notes", ""])
    for L in levers:
        lines.append(f"- **{L['lever']}**: {L['note']}")
    lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")
    return levers  # type: ignore[return-value]


def write_shortlist(
    levers: List[Dict[str, Any]],
    sc: Dict[str, Any],
    report: Dict[str, Any],
    path: Path,
    windows_path: Path,
) -> List[Dict[str, Any]]:
    valid = [r for r in sc["runs"] if r["alpha_usable"] and not r["partial"]]
    windows = [
        {
            "window_id": r["run"],
            "start": str(r["start"])[:10],
            "end": str(r["end"])[:10],
            "source": "observational_csv_valid",
            "role": "fixed_ab_window",
        }
        for r in valid
    ]
    windows_path.write_text(
        json.dumps(
            {
                "baseline": "S0_gate_none",
                "note": "Use these start/end for A/B; do not re-randomize MC for conclusions",
                "windows": windows,
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    candidates = [L for L in levers if L["status"] == "experiment_candidate"]
    # Force ≤3 concrete hypotheses from evidence
    hyps: List[Dict[str, Any]] = []

    hard_rates = [
        float(r["pct_dyn_hard_30d"])
        for r in valid
        if r.get("pct_dyn_hard_30d") is not None
    ]
    avg_hard = sum(hard_rates) / len(hard_rates) if hard_rates else 0.0

    hyps.append(
        {
            "id": "R1_stricter_new_entry_rank",
            "claim": "Tightening new-entry rank (e.g. Top20→Top10 or Top15) on S0 reduces early hard-stops without cutting median excess vs VOO.",
            "lever_family": "new_entry_Top20",
            "freeze": [
                "FMS formula",
                "hard -7%",
                "trailing",
                "Priority-2",
                "sizing buckets",
                "gate_vol_cap ignored (gate_none)",
            ],
            "harness": "tests: admit set shrinks; existing ACCUM sizing unchanged",
            "stress_windows": [w["window_id"] for w in windows],
            "go_nogo": {
                "GO": "median hard-stop rate or dyn_hard_30d down; median excess not worse vs S0 on fixed windows",
                "NO_GO": "excess median worse >1pp or MDD median worse",
            },
            "priority": 1 if avg_hard >= 0.12 else 2,
        }
    )
    hyps.append(
        {
            "id": "R2_cut_low_fms_daily_budget",
            "claim": "Reducing or pausing the bottom-median ACCUM daily budget (100k→0 or 50k) improves excess in VOO-bull windows by freeing cash for top ranks.",
            "lever_family": "daily_sizing_buckets",
            "freeze": [
                "Top20 admit",
                "FMS",
                "stops",
                "Priority-2",
                "gate_none",
            ],
            "harness": "budget allocation unit test: bottom bucket KRW/day",
            "stress_windows": [w["window_id"] for w in windows],
            "go_nogo": {
                "GO": "median excess vs VOO up or severe-underperform share down; MDD not worse",
                "NO_GO": "hard-stop rate up >2pp or MDD median worse",
            },
            "priority": 1 if (sc["summary"].get("share_underperform_voo") or 0) >= 0.5 else 2,
        }
    )
    hyps.append(
        {
            "id": "R3_min_hold_before_hard_path_diag",
            "claim": "Entry churn (dyn hard≤30d) dominates avoidable loss; a cool-down / confirm-day before first size-up beats changing stop width.",
            "lever_family": "new_entry_Top20",
            "freeze": [
                "stop widths",
                "FMS",
                "gate_none",
                "Priority-2 thresholds",
            ],
            "harness": "new admits get delayed pyramid day-1 vs day-3",
            "stress_windows": [w["window_id"] for w in windows],
            "go_nogo": {
                "GO": "dyn_hard_30d down; excess not worse",
                "NO_GO": "lag kills excess median >1pp",
            },
            "priority": 2,
        }
    )
    hyps = sorted(hyps, key=lambda h: h["priority"])[:3]

    lines = [
        "# Reset shortlist ≤3 (P4) — confirm before strategy mutation",
        "",
        "## Control",
        "",
        "- **S0** = `EntryGateConfig(gate_id='gate_none')` + current Top20/FMS/stops/sizing.",
        "- Fixed windows file: `logs/analysis/reset_fixed_windows.json`.",
        "- `gate_vol_cap` **not** on shortlist (no independent evidence required/used).",
        "",
        "## Hypotheses",
        "",
    ]
    for h in hyps:
        lines.extend(
            [
                f"### {h['id']} (priority {h['priority']})",
                "",
                f"- **Claim:** {h['claim']}",
                f"- **Lever:** `{h['lever_family']}`",
                f"- **Freeze:** {', '.join(h['freeze'])}",
                f"- **Harness:** {h['harness']}",
                f"- **Windows:** {', '.join(h['stress_windows'])}",
                f"- **GO:** {h['go_nogo']['GO']}",
                f"- **NO-GO:** {h['go_nogo']['NO_GO']}",
                "",
            ]
        )
    lines.extend(
        [
            "## Explicitly not shortlisted",
            "",
            "- `gate_vol_cap` / Vol20 entry cap (ignore unless new evidence appears).",
            "- Global hard-stop widen.",
            "- FMS weight / formula search.",
            "",
            "## Next",
            "",
            "P5 executes **R1 first** on S0 with harness → fixed-window stress → holdout spirit on a reserved window if added later.",
            "",
        ]
    )
    path.write_text("\n".join(lines), encoding="utf-8")
    path.with_suffix(".json").write_text(
        json.dumps({"hypotheses": hyps, "windows": windows}, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return hyps


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sim-id", default="20260812_224919")
    ap.add_argument("--analysis", default=None)
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    report = load_analysis(args.sim_id, Path(args.analysis) if args.analysis else None)
    sc = build_scorecard(report)
    sc_path = OUT / f"reset_scorecard_{args.sim_id}.json"
    sc_path.write_text(json.dumps(sc, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    write_scorecard_md(sc, OUT / f"reset_scorecard_{args.sim_id}.md")
    write_pathology(report, sc, OUT / f"reset_pathology_{args.sim_id}.md")
    levers = write_lever_map(report, sc, OUT / f"reset_lever_map_{args.sim_id}.md")
    write_shortlist(
        levers,
        sc,
        report,
        OUT / f"reset_shortlist_{args.sim_id}.md",
        OUT / "reset_fixed_windows.json",
    )
    print(f"Wrote scorecard/pathology/lever/shortlist under {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
