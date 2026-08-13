"""Compare S0 vs R1 fixed-window stress JSON → reset_r1_gate_c.json"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "logs" / "analysis"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--s0", default="reset_stress_S0_rank20.json")
    ap.add_argument("--r1", default="reset_stress_R1_rank10.json")
    ap.add_argument("--scope", default="full_fixed_windows")
    args = ap.parse_args()

    s0 = json.loads((OUT / args.s0).read_text(encoding="utf-8"))
    r1 = json.loads((OUT / args.r1).read_text(encoding="utf-8"))
    by0 = {x["window_id"]: x for x in s0["results"]}
    by1 = {x["window_id"]: x for x in r1["results"]}
    rows = []
    for wid in sorted(by0):
        if wid not in by1:
            continue
        a, b = by0[wid], by1[wid]
        rows.append(
            {
                "window": wid,
                "s0_excess": a["excess"],
                "r1_excess": b["excess"],
                "d_excess": b["excess"] - a["excess"],
                "s0_mdd": a["mdd"],
                "r1_mdd": b["mdd"],
                "d_mdd": b["mdd"] - a["mdd"],
                "s0_ret": a["total_return"],
                "r1_ret": b["total_return"],
            }
        )
    if not rows:
        print("No overlapping windows")
        return 1
    report = {
        "hypothesis": "R1_stricter_new_entry_rank",
        "scope": args.scope,
        "control": "S0_gate_none_rank20",
        "treatment": "gate_none_rank10",
        "windows": rows,
        "median_d_excess": median([r["d_excess"] for r in rows]),
        "median_s0_excess": median([r["s0_excess"] for r in rows]),
        "median_r1_excess": median([r["r1_excess"] for r in rows]),
        "median_s0_mdd": median([r["s0_mdd"] for r in rows]),
        "median_r1_mdd": median([r["r1_mdd"] for r in rows]),
    }
    excess_ok = report["median_r1_excess"] >= report["median_s0_excess"] - 0.01
    mdd_ok = report["median_r1_mdd"] >= report["median_s0_mdd"] - 1e-12
    report["excess_ok"] = excess_ok
    report["mdd_ok"] = mdd_ok
    report["verdict"] = "GO_CANDIDATE" if (excess_ok and mdd_ok) else "NO_GO"
    out = OUT / "reset_r1_gate_c.json"
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    md = [
        "# R1 Gate C (fixed windows vs S0)",
        "",
        f"- Verdict: **{report['verdict']}**",
        f"- Scope: `{args.scope}`",
        (
            f"- median excess S0→R1: {report['median_s0_excess']:.4f} → "
            f"{report['median_r1_excess']:.4f} (Δ {report['median_d_excess']:.4f})"
        ),
        (
            f"- median MDD S0→R1: {report['median_s0_mdd']:.4f} → "
            f"{report['median_r1_mdd']:.4f}"
        ),
        "",
        "| window | s0_excess | r1_excess | d_excess | s0_mdd | r1_mdd |",
        "|--------|-----------|-----------|----------|--------|--------|",
    ]
    for r in rows:
        md.append(
            f"| {r['window']} | {r['s0_excess']:.4f} | {r['r1_excess']:.4f} | "
            f"{r['d_excess']:.4f} | {r['s0_mdd']:.4f} | {r['r1_mdd']:.4f} |"
        )
    md.append("")
    (OUT / "reset_r1_gate_c.md").write_text("\n".join(md), encoding="utf-8")
    print(f"Wrote {out} verdict={report['verdict']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
