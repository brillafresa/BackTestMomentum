"""
Compare S0 vs R1/R2/R3 full-year stress JSON → Gate C style report.

  python scripts/reset_compare_all.py
"""

from __future__ import annotations

import json
from pathlib import Path
from statistics import median
from typing import Any, Dict, List, Optional

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "logs" / "analysis"

CONTROL = "reset_stress_S0_rank20.json"
TREATMENTS = {
    "R1_rank10": "reset_stress_R1_rank10.json",
    "R2_bottom0": "reset_stress_R2_bottom0.json",
    "R3_cd3": "reset_stress_R3_cd3.json",
}


def _load(name: str) -> Optional[Dict[str, Any]]:
    p = OUT / name
    if not p.exists():
        return None
    return json.loads(p.read_text(encoding="utf-8"))


def _by_window(payload: Dict[str, Any]) -> Dict[str, Dict[str, Any]]:
    return {r["window_id"]: r for r in payload.get("results") or []}


def compare(control: Dict[str, Any], treat: Dict[str, Any], hyp: str) -> Dict[str, Any]:
    c = _by_window(control)
    t = _by_window(treat)
    rows: List[Dict[str, Any]] = []
    for wid in sorted(set(c) & set(t)):
        a, b = c[wid], t[wid]
        rows.append(
            {
                "window": wid,
                "s0_excess": a["excess"],
                "tx_excess": b["excess"],
                "d_excess": b["excess"] - a["excess"],
                "s0_mdd": a["mdd"],
                "tx_mdd": b["mdd"],
                "d_mdd": b["mdd"] - a["mdd"],
                "s0_ret": a["total_return"],
                "tx_ret": b["total_return"],
            }
        )
    if not rows:
        return {"hypothesis": hyp, "verdict": "MISSING_WINDOWS", "windows": []}
    med_s0_ex = median([r["s0_excess"] for r in rows])
    med_tx_ex = median([r["tx_excess"] for r in rows])
    med_s0_mdd = median([r["s0_mdd"] for r in rows])
    med_tx_mdd = median([r["tx_mdd"] for r in rows])
    excess_ok = med_tx_ex >= med_s0_ex - 0.01
    mdd_ok = med_tx_mdd >= med_s0_mdd - 1e-12
    improved = med_tx_ex > med_s0_ex or med_tx_mdd > med_s0_mdd
    if excess_ok and mdd_ok and improved:
        verdict = "GO"
    elif excess_ok and mdd_ok:
        verdict = "GO_WEAK"
    else:
        verdict = "NO_GO"
    return {
        "hypothesis": hyp,
        "verdict": verdict,
        "excess_ok": excess_ok,
        "mdd_ok": mdd_ok,
        "median_s0_excess": med_s0_ex,
        "median_tx_excess": med_tx_ex,
        "median_d_excess": med_tx_ex - med_s0_ex,
        "median_s0_mdd": med_s0_mdd,
        "median_tx_mdd": med_tx_mdd,
        "windows": rows,
    }


def main() -> int:
    control = _load(CONTROL)
    if control is None:
        print(f"Missing control {CONTROL}")
        return 1
    reports = []
    missing = []
    for hyp, fname in TREATMENTS.items():
        treat = _load(fname)
        if treat is None:
            missing.append(fname)
            reports.append({"hypothesis": hyp, "verdict": "PENDING", "file": fname})
            continue
        reports.append(compare(control, treat, hyp))

    out = {
        "control": CONTROL,
        "missing": missing,
        "reports": reports,
        "ranking": sorted(
            [r for r in reports if r.get("verdict") not in ("PENDING", "MISSING_WINDOWS")],
            key=lambda r: (
                0 if r["verdict"] == "GO" else 1 if r["verdict"] == "GO_WEAK" else 2,
                -(r.get("median_d_excess") or -999),
            ),
        ),
    }
    (OUT / "reset_compare_all.json").write_text(
        json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    lines = [
        "# Reset full-window compare (S0 vs R1/R2/R3)",
        "",
        f"- Control: `{CONTROL}`",
        "",
    ]
    if missing:
        lines.append(f"- Still pending: {', '.join(missing)}")
        lines.append("")
    for r in reports:
        lines.append(f"## {r['hypothesis']}: **{r.get('verdict')}**")
        lines.append("")
        if r.get("verdict") in ("PENDING", "MISSING_WINDOWS"):
            lines.append(f"- {r.get('file', 'n/a')}")
            lines.append("")
            continue
        lines.append(
            f"- median excess S0→tx: {r['median_s0_excess']:.4f} → {r['median_tx_excess']:.4f} "
            f"(Δ {r['median_d_excess']:.4f})"
        )
        lines.append(
            f"- median MDD S0→tx: {r['median_s0_mdd']:.4f} → {r['median_tx_mdd']:.4f}"
        )
        lines.append("")
        lines.append("| window | s0_excess | tx_excess | d_excess | s0_mdd | tx_mdd |")
        lines.append("|--------|-----------|-----------|----------|--------|--------|")
        for w in r["windows"]:
            lines.append(
                f"| {w['window']} | {w['s0_excess']:.4f} | {w['tx_excess']:.4f} | "
                f"{w['d_excess']:.4f} | {w['s0_mdd']:.4f} | {w['tx_mdd']:.4f} |"
            )
        lines.append("")
    if out["ranking"]:
        lines.append("## Ranking")
        lines.append("")
        for i, r in enumerate(out["ranking"], 1):
            lines.append(
                f"{i}. `{r['hypothesis']}` — {r['verdict']} "
                f"(Δexcess {r.get('median_d_excess', 0):.4f})"
            )
        lines.append("")
    (OUT / "reset_compare_all.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"Wrote {OUT / 'reset_compare_all.md'}")
    for r in reports:
        print(f"  {r['hypothesis']}: {r.get('verdict')}")
    return 0 if not missing else 2


if __name__ == "__main__":
    raise SystemExit(main())
