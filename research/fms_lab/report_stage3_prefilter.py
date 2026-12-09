"""Stage 3: aggregate metrics, rebound sub-windows, daily universe load, and Stage-Gate verdict.

Writes ``summary.md``, ``summary.csv``, and ``summary.json`` under
``logs/fms_lab/stage3_prefilter/``.

    python -m research.fms_lab.report_stage3_prefilter
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from research.fms_lab.build_stage3_prefilter_cache import STAGE3_OUT_DIR
from research.fms_lab.report_step3b import YEARS, equity_metrics, yearly_returns
from research.fms_lab.run_stage3_prefilter import (
    CORE4_EXPERIMENTS,
    CORE4_OUT_DIR,
    EXPERIMENTS,
)

REBOUND_WINDOWS: Dict[str, Tuple[str, str]] = {
    "2020_rebound": ("2020-03-01", "2020-06-30"),
    "2026_rebound": ("2026-03-01", "2026-05-31"),
}

US_LOAD_MAX_ACCEPTABLE = 3500.0


def _pct(x: Any, nd: int = 2) -> str:
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "-"
    return f"{float(x) * 100:.{nd}f}%"


def _num(x: Any, nd: int = 2) -> str:
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "-"
    return f"{float(x):.{nd}f}"


def _subwindow_metrics(
    hist: pd.DataFrame,
    fills: pd.DataFrame,
    events: pd.DataFrame,
    start_s: str,
    end_s: str,
) -> Dict[str, Any]:
    s0, s1 = pd.Timestamp(start_s), pd.Timestamp(end_s)
    if hist.empty or hist.index[0] > s0 or hist.index[-1] < s1:
        return {
            "ret": float("nan"),
            "mdd": float("nan"),
            "new_buys": None,
            "readmits": None,
        }
    pre = hist.loc[hist.index < s0, "equity"]
    sub = hist.loc[(hist.index >= s0) & (hist.index <= s1), "equity"]
    if sub.empty:
        return {
            "ret": float("nan"),
            "mdd": float("nan"),
            "new_buys": None,
            "readmits": None,
        }
    base_eq = float(pre.iloc[-1]) if len(pre) else float(sub.iloc[0])
    ret = float(sub.iloc[-1] / base_eq - 1.0)
    path = pd.concat([pd.Series([base_eq]), sub.reset_index(drop=True)])
    mdd = float((path / path.cummax() - 1.0).min())

    sub_hist = hist.loc[(hist.index >= s0) & (hist.index <= s1)]
    new_buys = int(sub_hist["n_new_buys"].sum()) if "n_new_buys" in sub_hist.columns else 0
    if not events.empty and "date" in events.columns:
        ev_sub = events.loc[(events["date"] >= s0) & (events["date"] <= s1)]
        readmits = int((ev_sub["event"] == "readmit").sum())
    else:
        readmits = 0
    return {
        "ret": ret,
        "mdd": mdd,
        "new_buys": new_buys,
        "readmits": readmits,
    }


def _load_run(rd: Path) -> Tuple[Dict[str, Any], pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    man = json.loads((rd / "run_manifest.json").read_text(encoding="utf-8"))
    hist = pd.read_csv(rd / "history.csv", parse_dates=["date"]).set_index("date")
    fills_path = rd / "fills.csv"
    fills = (
        pd.read_csv(fills_path, parse_dates=["date"])
        if fills_path.exists() and fills_path.stat().st_size > 2
        else pd.DataFrame(columns=["date", "ticker", "side", "amount_krw", "reason"])
    )
    ev_path = rd / "status_events.csv"
    events = (
        pd.read_csv(ev_path, parse_dates=["date"])
        if ev_path.exists() and ev_path.stat().st_size > 2
        else pd.DataFrame(columns=["date", "ticker", "event", "reason"])
    )
    return man, hist, fills, events


def summarize_run(period: str, exp_id: str, rd: Path) -> Dict[str, Any]:
    man, hist, fills, events = _load_run(rd)
    initial = float(man["initial_capital"])
    em = equity_metrics(hist["equity"], initial)
    yrs = yearly_returns(hist["equity"], initial)

    cash_pct = float((hist["cash"] / hist["equity"]).mean() * 100.0)
    avg_accum = float(hist["n_accum"].mean()) if "n_accum" in hist.columns else float("nan")
    avg_liq = float(hist["n_liq"].mean()) if "n_liq" in hist.columns else float("nan")
    avg_eq = float(hist["equity"].mean())

    n_buys = int((fills["side"] == "BUY").sum()) if len(fills) else 0
    n_sells = int((fills["side"] == "SELL").sum()) if len(fills) else 0
    notional_krw = float(fills["amount_krw"].sum()) if len(fills) else 0.0
    years = em["years"] if em["years"] and em["years"] > 0 else float("nan")
    ann_turnover = (
        notional_krw / (2.0 * avg_eq * years)
        if avg_eq > 0 and years and years > 0
        else float("nan")
    )

    reason_s = fills["reason"].fillna("").astype(str) if len(fills) else pd.Series(dtype=str)
    n_hs = int(((fills["side"] == "SELL") & reason_s.str.contains("HARD_STOP")).sum()) if len(fills) else 0
    n_hs_guard = (
        int(((fills["side"] == "SELL") & reason_s.str.contains("HARD_STOP_GUARD")).sum())
        if len(fills)
        else 0
    )
    n_trail = int(((fills["side"] == "SELL") & reason_s.str.contains("TRAILING")).sum()) if len(fills) else 0
    n_readmit = int((events["event"] == "readmit").sum()) if len(events) else 0
    n_rescue = int((events["event"] == "rescue").sum()) if len(events) else 0

    uni = man.get("universe_stats") or {}
    reb20 = _subwindow_metrics(hist, fills, events, *REBOUND_WINDOWS["2020_rebound"])
    reb26 = _subwindow_metrics(hist, fills, events, *REBOUND_WINDOWS["2026_rebound"])

    return {
        "period": period,
        "exp_id": exp_id,
        "start": man["start"],
        "end": man["end"],
        "total_return": em["total_return"],
        "cagr": em["cagr"],
        "mdd": em["mdd"],
        "calmar": em["calmar"],
        "ann_vol": em["ann_vol"],
        "sharpe": em["sharpe"],
        "sortino": em["sortino"],
        "cash_pct": cash_pct,
        "avg_accum": avg_accum,
        "avg_liq": avg_liq,
        "ann_turnover": ann_turnover,
        "notional_bn_krw": notional_krw / 1e9,
        "n_buys": n_buys,
        "n_sells": n_sells,
        "n_hs": n_hs,
        "n_hs_guard": n_hs_guard,
        "n_trail": n_trail,
        "n_readmit": n_readmit,
        "n_rescue": n_rescue,
        "avg_uni_total": uni.get("avg_total", float("nan")),
        "avg_uni_us": uni.get("avg_us", float("nan")),
        "med_uni_us": uni.get("med_us", float("nan")),
        "max_uni_us": uni.get("max_us", float("nan")),
        "min_uni_us": uni.get("min_us", float("nan")),
        "reb2020_ret": reb20["ret"],
        "reb2020_mdd": reb20["mdd"],
        "reb2020_new_buys": reb20["new_buys"],
        "reb2020_readmits": reb20["readmits"],
        "reb2026_ret": reb26["ret"],
        "reb2026_mdd": reb26["mdd"],
        "reb2026_new_buys": reb26["new_buys"],
        "reb2026_readmits": reb26["readmits"],
        "fallback_calls": int(man.get("fallback_calls", 0)),
        "wall_sec": float(man.get("wall_sec", 0.0)),
        **yrs,
    }


def evaluate_stage_gate(
    full_rows: Dict[str, Dict[str, Any]],
    ytd_rows: Dict[str, Dict[str, Any]],
    *,
    baseline_id: str = "Base_v124",
    exp_list: Optional[List[Dict[str, Any]]] = None,
) -> List[Dict[str, Any]]:
    exps = exp_list if exp_list is not None else EXPERIMENTS
    base_f = full_rows.get(baseline_id)
    base_y = ytd_rows.get(baseline_id)
    verdicts: List[Dict[str, Any]] = []
    if not base_f:
        return verdicts

    base_us = float(base_f.get("avg_uni_us") or 0.0)
    for exp in exps:
        eid = exp["id"]
        rf = full_rows.get(eid)
        ry = ytd_rows.get(eid)
        if not rf:
            continue
        if eid == baseline_id:
            verdicts.append(
                {
                    "exp_id": eid,
                    "verdict": "BASELINE",
                    "calmar_diff": 0.0,
                    "mdd_diff_pp": 0.0,
                    "reb2020_diff_pp": 0.0,
                    "reb2026_diff_pp": 0.0,
                    "ytd_diff_pp": 0.0,
                    "us_load_mult": 1.0,
                    "reason": f"Reference v1.24.0 production baseline ({baseline_id})",
                }
            )
            continue

        calmar_diff = rf["calmar"] - base_f["calmar"]
        # MDD is negative (e.g. -0.20 vs -0.22 -> +2.0pp improvement; -0.24 vs -0.22 -> -2.0pp worse)
        mdd_diff_pp = (rf["mdd"] - base_f["mdd"]) * 100.0
        reb20_diff_pp = (rf["reb2020_ret"] - base_f["reb2020_ret"]) * 100.0
        reb26_diff_pp = (rf["reb2026_ret"] - base_f["reb2026_ret"]) * 100.0
        ytd_diff_pp = (
            (ry["total_return"] - base_y["total_return"]) * 100.0
            if (ry and base_y)
            else float("nan")
        )
        avg_us = float(rf.get("avg_uni_us") or 0.0)
        us_mult = avg_us / base_us if base_us > 0 else float("nan")

        if eid == "Legacy_v123":
            verdicts.append(
                {
                    "exp_id": eid,
                    "verdict": "LEGACY_REF",
                    "calmar_diff": round(calmar_diff, 4),
                    "mdd_diff_pp": round(mdd_diff_pp, 2),
                    "reb2020_diff_pp": round(reb20_diff_pp, 2),
                    "reb2026_diff_pp": round(reb26_diff_pp, 2),
                    "ytd_diff_pp": round(ytd_diff_pp, 2) if not math.isnan(ytd_diff_pp) else None,
                    "us_load_mult": round(us_mult, 2) if not math.isnan(us_mult) else None,
                    "reason": (
                        f"v1.23 legacy (Rescue={rf.get('n_rescue', 0)}) vs {baseline_id} "
                        f"(CAGR {(rf['cagr'] - base_f['cagr'])*100:+.2f}pp)"
                    ),
                }
            )
            continue

        pass_full = (calmar_diff >= -0.02) and (mdd_diff_pp >= -2.0)
        pass_reb = (
            (not math.isnan(reb20_diff_pp) and reb20_diff_pp >= 1.0)
            or (not math.isnan(reb26_diff_pp) and reb26_diff_pp >= 1.0)
        )
        pass_ytd = math.isnan(ytd_diff_pp) or (ytd_diff_pp >= -1.0)
        pass_load = avg_us <= US_LOAD_MAX_ACCEPTABLE

        reasons: List[str] = []
        if pass_full and pass_reb and pass_ytd and pass_load:
            verdict = "GO"
            reasons.append("Full Calmar/MDD OK + rebound improved + YTD OK + US load acceptable")
        elif pass_full and pass_reb and not pass_load:
            verdict = "CONDITIONAL_HOLD"
            reasons.append(f"Perf improved but avg US universe {avg_us:.0f} > {US_LOAD_MAX_ACCEPTABLE:.0f}")
        elif (pass_full or pass_reb) and (not pass_full or not pass_ytd):
            verdict = "CONDITIONAL_HOLD"
            if not pass_full:
                reasons.append(f"Full Calmar {calmar_diff:+.3f} / MDD {mdd_diff_pp:+.2f}pp")
            if not pass_ytd:
                reasons.append(f"YTD2026 {ytd_diff_pp:+.2f}pp")
            if not pass_reb:
                reasons.append("Rebound gain < +1.0pp")
        else:
            verdict = "NO_GO"
            if not pass_full:
                reasons.append(f"Full Calmar {calmar_diff:+.3f} / MDD {mdd_diff_pp:+.2f}pp")
            if not pass_reb:
                reasons.append(
                    f"Rebound delta 2020={reb20_diff_pp:+.2f}pp, 2026={reb26_diff_pp:+.2f}pp"
                )

        verdicts.append(
            {
                "exp_id": eid,
                "verdict": verdict,
                "calmar_diff": round(calmar_diff, 4),
                "mdd_diff_pp": round(mdd_diff_pp, 2),
                "reb2020_diff_pp": round(reb20_diff_pp, 2),
                "reb2026_diff_pp": round(reb26_diff_pp, 2),
                "ytd_diff_pp": round(ytd_diff_pp, 2) if not math.isnan(ytd_diff_pp) else None,
                "us_load_mult": round(us_mult, 2) if not math.isnan(us_mult) else None,
                "reason": "; ".join(reasons),
            }
        )
    return verdicts


def _md_table(headers: List[str], rows: List[List[str]]) -> str:
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for r in rows:
        lines.append("| " + " | ".join(r) + " |")
    return "\n".join(lines)


def build_report(out_dir: Path, *, profile: str = "stage3") -> Dict[str, Any]:
    exps = CORE4_EXPERIMENTS if profile == "core4" else EXPERIMENTS
    baseline_id = "Prod_v124" if profile == "core4" else "Base_v124"
    exp_ids = [e["id"] for e in exps]
    all_rows: List[Dict[str, Any]] = []
    by_period: Dict[str, Dict[str, Dict[str, Any]]] = {"full": {}, "ytd2026": {}}

    for period in ("full", "ytd2026"):
        for eid in exp_ids:
            rd = out_dir / period / eid
            if not (rd / "run_manifest.json").exists():
                continue
            row = summarize_run(period, eid, rd)
            all_rows.append(row)
            by_period[period][eid] = row

    verdicts = evaluate_stage_gate(
        by_period["full"],
        by_period["ytd2026"],
        baseline_id=baseline_id,
        exp_list=exps,
    )

    # Compute US load multiplier relative to baseline within each period
    for period in ("full", "ytd2026"):
        base_us = by_period[period].get(baseline_id, {}).get("avg_uni_us", float("nan"))
        for r in by_period[period].values():
            r["us_load_mult"] = (
                r["avg_uni_us"] / base_us
                if base_us and not math.isnan(base_us) and base_us > 0
                else float("nan")
            )

    df_all = pd.DataFrame(all_rows)
    df_all.to_csv(out_dir / "summary.csv", index=False)

    payload = {
        "profile": profile,
        "baseline_id": baseline_id,
        "rows": all_rows,
        "stage_gate": verdicts,
    }
    (out_dir / "summary.json").write_text(
        json.dumps(payload, indent=2, default=str), encoding="utf-8"
    )

    title = (
        "# Clean Data Re-Verification: Core-4 Matrix (Legacy_v123 vs Prod_v124 vs NoPrefilter)"
        if profile == "core4"
        else "# Stage 3: US 1st-Stage Prefilter Experiment Summary (v1.24.0 Baseline)"
    )
    md_parts: List[str] = [title, ""]

    for period in ("full", "ytd2026"):
        pr = by_period[period]
        if not pr:
            continue
        sample = next(iter(pr.values()))
        md_parts.append(f"## {period}: {sample['start']} .. {sample['end']}")
        md_parts.append("")
        headers = [
            "exp_id", "TotalRet", "CAGR", "MDD", "Calmar", "Sharpe", "Sortino",
            "Cash%", "Turn/yr", "Buys", "HS", "HS_G", "Trail", "Readmit", "Rescue",
        ]
        trows = []
        for eid in exp_ids:
            if eid not in pr:
                continue
            r = pr[eid]
            trows.append([
                eid,
                _pct(r["total_return"]),
                _pct(r["cagr"]),
                _pct(r["mdd"]),
                _num(r["calmar"]),
                _num(r["sharpe"]),
                _num(r["sortino"]),
                _num(r["cash_pct"], 1),
                _num(r["ann_turnover"], 2),
                str(r["n_buys"]),
                str(r["n_hs"]),
                str(r["n_hs_guard"]),
                str(r["n_trail"]),
                str(r["n_readmit"]),
                str(r["n_rescue"]),
            ])
        md_parts.append(_md_table(headers, trows))
        md_parts.append("")

        # Universe load table
        md_parts.append(f"### Daily 1st-Stage Universe Load ({period})")
        md_parts.append("")
        u_headers = ["exp_id", "Avg_Total", "Avg_US", "Med_US", "Min_US", "Max_US", "US_xBase"]
        u_rows = []
        for eid in exp_ids:
            if eid not in pr:
                continue
            r = pr[eid]
            u_rows.append([
                eid,
                _num(r["avg_uni_total"], 1),
                _num(r["avg_uni_us"], 1),
                _num(r["med_uni_us"], 1),
                _num(r["min_uni_us"], 0),
                _num(r["max_uni_us"], 0),
                _num(r["us_load_mult"], 2) + "x",
            ])
        md_parts.append(_md_table(u_headers, u_rows))
        md_parts.append("")

        # Rebound sub-windows table
        md_parts.append(f"### Crash-Rebound Sub-Windows ({period})")
        md_parts.append("")
        rb_headers = [
            "exp_id",
            "2020_Mar-Jun_Ret", "2020_MDD", "2020_NewBuy", "2020_Readmit",
            "2026_Mar-May_Ret", "2026_MDD", "2026_NewBuy", "2026_Readmit",
        ]
        rb_rows = []
        for eid in exp_ids:
            if eid not in pr:
                continue
            r = pr[eid]
            rb_rows.append([
                eid,
                _pct(r["reb2020_ret"]),
                _pct(r["reb2020_mdd"]),
                "-" if r["reb2020_new_buys"] is None else str(r["reb2020_new_buys"]),
                "-" if r["reb2020_readmits"] is None else str(r["reb2020_readmits"]),
                _pct(r["reb2026_ret"]),
                _pct(r["reb2026_mdd"]),
                "-" if r["reb2026_new_buys"] is None else str(r["reb2026_new_buys"]),
                "-" if r["reb2026_readmits"] is None else str(r["reb2026_readmits"]),
            ])
        md_parts.append(_md_table(rb_headers, rb_rows))
        md_parts.append("")

        if period == "full":
            md_parts.append("### Yearly Returns (full)")
            md_parts.append("")
            y_headers = ["exp_id"] + [str(y) for y in YEARS]
            y_rows = []
            for eid in exp_ids:
                if eid not in pr:
                    continue
                r = pr[eid]
                y_rows.append([eid] + [_pct(r.get(f"y{y}"), 1) for y in YEARS])
            md_parts.append(_md_table(y_headers, y_rows))
            md_parts.append("")

    if verdicts:
        md_parts.append(f"## Stage-Gate Verdict (vs {baseline_id})")
        md_parts.append("")
        v_headers = [
            "exp_id", "Verdict", "dCalmar", "dMDD(pp)", "d2020Reb(pp)",
            "d2026Reb(pp)", "dYTD2026(pp)", "US_xBase", "Reason",
        ]
        v_rows = []
        for v in verdicts:
            v_rows.append([
                v["exp_id"],
                v["verdict"],
                f"{v['calmar_diff']:+.3f}",
                f"{v['mdd_diff_pp']:+.2f}",
                f"{v['reb2020_diff_pp']:+.2f}",
                f"{v['reb2026_diff_pp']:+.2f}",
                "-" if v["ytd_diff_pp"] is None else f"{v['ytd_diff_pp']:+.2f}",
                "-" if v["us_load_mult"] is None else f"{v['us_load_mult']:.2f}x",
                v["reason"],
            ])
        md_parts.append(_md_table(v_headers, v_rows))
        md_parts.append("")

    md_text = "\n".join(md_parts)
    (out_dir / "summary.md").write_text(md_text, encoding="utf-8")
    return payload


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--profile", choices=["stage3", "core4"], default="stage3")
    ap.add_argument("--out", default=None)
    args = ap.parse_args(argv)
    out_dir = Path(args.out) if args.out else (CORE4_OUT_DIR if args.profile == "core4" else STAGE3_OUT_DIR)
    build_report(out_dir, profile=args.profile)
    print((out_dir / "summary.md").read_text(encoding="utf-8"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
