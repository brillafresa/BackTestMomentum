"""Permanent Scorecard generator for Phase 2 tuning waves.

Usage:
    python -m research.phase2_tuning.report_wave --wave wave1

Reads ``v125_prod`` baseline from ``logs/final_gate_v113_vs_v125/runs/`` (or
wave runs fallback) and wave candidate runs from
``logs/phase2_tuning/{wave}/runs/``, then writes:
  - ``logs/phase2_tuning/{wave}/reports/summary.md``
  - ``logs/phase2_tuning/{wave}/reports/summary.csv``
  - ``logs/phase2_tuning/{wave}/reports/summary.json``
"""

from __future__ import annotations

import argparse
from collections import deque
import json
from pathlib import Path
from typing import Any, Deque, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from research.final_gate.report_final_gate import (
    _apply_cost_drag,
    _curve_metrics,
    _fifo_roundtrip_stats,
    _fmt,
    _invested_only_curve,
    _load_benchmarks,
    _voo_cash_blend_curve,
)
from research.phase2_tuning.run_wave import (
    DEFAULT_BASELINE_RUNS_DIR,
    DEFAULT_PHASE2_ROOT,
    TEST_ORDER,
    WAVE35_AUDIT_RUNS,
    WAVE55_FINAL_AUDIT_RUNS,
    WAVES,
    _baseline_run_complete,
)
from src.data.fx_loader import load_fx_for_fms
from src.data.storage import StorageManager
from src.logic.currency import fx_rate_to_krw
from src.logic.initial_snapshot import load_snapshot_file

NET_COST_RATE = 0.002  # 0.20% one-way

REGIMES: Tuple[Tuple[str, str, str], ...] = (
    ("2019 Bull", "2019-01-01", "2019-12-31"),
    ("2020 COVID Crash", "2020-02-19", "2020-03-23"),
    ("2020 V-Rebound", "2020-03-23", "2020-08-31"),
    ("2022 Bear", "2021-11-09", "2022-12-30"),
    ("2023-2024 Bull", "2023-01-01", "2024-12-31"),
    ("2026 H1", "2026-01-01", "2026-06-04"),
    ("2026 H2 Slope", "2026-06-04", "2026-12-07"),
)


def _stop_pnl_stats(
    fills_df: pd.DataFrame,
    *,
    initial_snapshot_path: Optional[str] = None,
    fx_usd: Optional[pd.Series] = None,
    fx_jpy: Optional[pd.Series] = None,
    fx_hkd: Optional[pd.Series] = None,
) -> Dict[str, Any]:
    """Compute FIFO realized PnL for HARD_STOP and TRAILING_STOP sells (in KRW)."""
    lots: Dict[str, Deque[List[float]]] = {}

    if initial_snapshot_path:
        snap = load_snapshot_file(initial_snapshot_path)
        for h in snap.holdings:
            fx = fx_rate_to_krw(h.ticker, snap.asof, fx_usd, fx_jpy, fx_hkd)
            lots.setdefault(h.ticker, deque()).append(
                [float(h.shares), float(h.avg_price) * float(fx)]
            )

    hs_count = 0
    hs_pnl = 0.0
    ts_count = 0
    ts_pnl = 0.0

    if not fills_df.empty:
        for row in fills_df.itertuples(index=False):
            t = str(row.ticker)
            side = str(row.side).upper()
            qty = float(row.quantity)
            amt = float(row.amount_krw)
            reason = str(getattr(row, "reason", "") or "")
            if qty <= 0:
                continue
            unit_krw = amt / qty
            q = lots.setdefault(t, deque())
            if side == "BUY":
                q.append([qty, unit_krw])
            elif side == "SELL":
                rem = qty
                cost = 0.0
                while rem > 1e-9 and q:
                    lot = q[0]
                    take = min(rem, lot[0])
                    cost += take * lot[1]
                    lot[0] -= take
                    rem -= take
                    if lot[0] <= 1e-9:
                        q.popleft()
                pnl = amt - cost
                if "HARD_STOP" in reason:
                    hs_count += 1
                    hs_pnl += pnl
                elif "TRAILING_STOP" in reason:
                    ts_count += 1
                    ts_pnl += pnl

    return {
        "hard_stop_count": hs_count,
        "hard_stop_pnl_100m": hs_pnl / 1e8,
        "trailing_stop_count": ts_count,
        "trailing_stop_pnl_100m": ts_pnl / 1e8,
    }


def _regime_return_pct(eq: pd.Series, start: str, end: str) -> Optional[float]:
    sub = eq.loc[pd.Timestamp(start) : pd.Timestamp(end)]
    if len(sub) < 2:
        return None
    v0 = float(sub.iloc[0])
    v1 = float(sub.iloc[-1])
    if v0 <= 0:
        return None
    return ((v1 / v0) - 1.0) * 100.0


def _resolve_run_dir(
    wave_runs_dir: Path,
    baseline_runs_dir: Path,
    test_id: str,
    strategy_id: str,
) -> Path:
    if strategy_id == "v125_prod":
        base_dir = baseline_runs_dir / f"{test_id}__v125_prod"
        if _baseline_run_complete(base_dir):
            return base_dir
    if strategy_id == "W1B_Cap900":
        w1_dir = DEFAULT_PHASE2_ROOT / "wave1" / "runs" / f"{test_id}__W1B_Cap900"
        if _baseline_run_complete(w1_dir):
            return w1_dir
    if strategy_id == "W2B_RegimeBreadth":
        w2_dir = DEFAULT_PHASE2_ROOT / "wave2" / "runs" / f"{test_id}__W2B_RegimeBreadth"
        if _baseline_run_complete(w2_dir):
            return w2_dir
    if strategy_id in ("W25C_HybridGate", "W25D_Hybrid_EqScale"):
        w25_dir = DEFAULT_PHASE2_ROOT / "wave25" / "runs" / f"{test_id}__{strategy_id}"
        if _baseline_run_complete(w25_dir):
            return w25_dir
    if strategy_id == "W4B_LetWinnersRun":
        w4_dir = DEFAULT_PHASE2_ROOT / "wave4" / "runs" / f"{test_id}__W4B_LetWinnersRun"
        if _baseline_run_complete(w4_dir):
            return w4_dir
    if strategy_id == "W45D_P4_TrailMid":
        w45_dir = DEFAULT_PHASE2_ROOT / "wave45" / "runs" / f"{test_id}__W45D_P4_TrailMid"
        if _baseline_run_complete(w45_dir):
            return w45_dir
    return wave_runs_dir / f"{test_id}__{strategy_id}"


def generate_wave_report(
    wave: str,
    *,
    out_root: Path,
    baseline_runs_dir: Path = DEFAULT_BASELINE_RUNS_DIR,
    data_dir: Path = Path("data"),
) -> Dict[str, Any]:
    if wave not in WAVES:
        raise ValueError(f"Unknown wave '{wave}'")

    if wave == "wave2":
        strategy_order = ("v125_prod", "W1B_Cap900") + tuple(WAVES[wave].keys())
    elif wave == "wave25":
        strategy_order = (
            "v125_prod",
            "W1B_Cap900",
            "W2B_RegimeBreadth",
        ) + tuple(WAVES[wave].keys())
    elif wave == "wave3":
        strategy_order = (
            "v125_prod",
            "W25C_HybridGate",
            "W25D_Hybrid_EqScale",
        ) + tuple(WAVES[wave].keys())
    elif wave == "wave4":
        strategy_order = (
            "v125_prod",
            "W25D_Hybrid_EqScale",
        ) + tuple(WAVES[wave].keys())
    elif wave == "wave45":
        strategy_order = (
            "v125_prod",
            "W25D_Hybrid_EqScale",
            "W4B_LetWinnersRun",
        ) + tuple(WAVES[wave].keys())
    elif wave == "wave5":
        strategy_order = (
            "v125_prod",
            "W25D_Hybrid_EqScale",
            "W45D_P4_TrailMid",
        ) + tuple(WAVES[wave].keys())
    else:
        strategy_order = ("v125_prod",) + tuple(WAVES[wave].keys())
    wave_runs_dir = out_root / "runs"
    reports_dir = out_root / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)

    fx_usd, fx_jpy, fx_hkd = load_fx_for_fms()

    rows: List[Dict[str, Any]] = []
    regimes_out: Dict[str, Dict[str, Dict[str, Optional[float]]]] = {}
    benchmarks_out: Dict[str, Dict[str, Dict[str, float]]] = {}

    for test_id in TEST_ORDER:
        regimes_out[test_id] = {}
        benchmarks_out[test_id] = {}

        # Load benchmarks once per test using baseline dates
        base_dir = _resolve_run_dir(wave_runs_dir, baseline_runs_dir, test_id, "v125_prod")
        base_eq_df = pd.read_parquet(base_dir / "equity_curve.parquet")
        base_dates = pd.DatetimeIndex(pd.to_datetime(base_eq_df["date"]).dt.normalize())
        base_meta = json.loads((base_dir / "run_meta.json").read_text(encoding="utf-8"))
        base_init_cap = float(base_meta["initial_capital"])

        bms = _load_benchmarks(base_dates, data_dir, fx_usd)
        for bm_name in ("VOO_KRW", "QQQ_KRW"):
            bm_curve = (bms[bm_name] / float(bms[bm_name].iloc[0])) * base_init_cap
            bm_m = _curve_metrics(bm_curve, base_init_cap)
            benchmarks_out[test_id][bm_name] = {
                "total_return_pct": bm_m["total_return_pct"],
                "cagr_pct": bm_m["cagr_pct"],
                "mdd_pct": bm_m["mdd_pct"],
                "sharpe": bm_m["sharpe"],
            }

        for strat_id in strategy_order:
            rdir = _resolve_run_dir(wave_runs_dir, baseline_runs_dir, test_id, strat_id)
            meta = json.loads((rdir / "run_meta.json").read_text(encoding="utf-8"))
            eq_df = pd.read_parquet(rdir / "equity_curve.parquet")
            fills_df = pd.read_parquet(rdir / "fills.parquet")

            eq_df["date"] = pd.to_datetime(eq_df["date"]).dt.normalize()
            if not fills_df.empty:
                fills_df["date"] = pd.to_datetime(fills_df["date"]).dt.normalize()

            init_cap = float(meta["initial_capital"])
            eq_gross = pd.Series(
                eq_df["equity"].to_numpy(dtype=float),
                index=pd.DatetimeIndex(eq_df["date"]),
            )
            gross_m = _curve_metrics(eq_gross, init_cap)

            eq_net, total_cost_krw = _apply_cost_drag(
                eq_gross, init_cap, fills_df, NET_COST_RATE
            )
            net_m = _curve_metrics(eq_net, init_cap)

            eq_net30, _ = _apply_cost_drag(eq_gross, init_cap, fills_df, 0.003)
            net30_m = _curve_metrics(eq_net30, init_cap)

            avg_cash_pct = float(eq_df["cash_pct"].mean()) * 100.0 if len(eq_df) else 0.0
            inv_m = _invested_only_curve(eq_df, init_cap)

            # Annualized 1-way turnover = (sum(buy+sell)/2) / avg_equity / years
            avg_eq = float(eq_gross.mean()) if len(eq_gross) else init_cap
            total_notional = float(fills_df["amount_krw"].sum()) if not fills_df.empty else 0.0
            ann_turnover = (
                (0.5 * total_notional) / avg_eq / max(gross_m["years"], 1e-6)
                if avg_eq > 0
                else 0.0
            )

            n_buys = int((fills_df["side"] == "BUY").sum()) if not fills_df.empty else 0
            n_sells = int((fills_df["side"] == "SELL").sum()) if not fills_df.empty else 0

            snap_path = meta.get("initial_snapshot_path")
            rt = _fifo_roundtrip_stats(
                fills_df,
                snap_path,
                fx_usd,
                fx_jpy,
                fx_hkd,
            )
            stops = _stop_pnl_stats(
                fills_df,
                initial_snapshot_path=snap_path,
                fx_usd=fx_usd,
                fx_jpy=fx_jpy,
                fx_hkd=fx_hkd,
            )

            # VOO+Cash blend matching this strategy's average cash weight
            voo_cash_curve = _voo_cash_blend_curve(
                bms["VOO_KRW"], avg_cash_pct / 100.0, init_cap
            )
            voo_cash_cagr = _curve_metrics(voo_cash_curve, init_cap)["cagr_pct"]

            voo_cagr = benchmarks_out[test_id]["VOO_KRW"]["cagr_pct"]
            qqq_cagr = benchmarks_out[test_id]["QQQ_KRW"]["cagr_pct"]

            ex_voo = net_m["cagr_pct"] - voo_cagr
            ex_voo_cash = net_m["cagr_pct"] - voo_cash_cagr
            ex_qqq = net_m["cagr_pct"] - qqq_cagr

            # PASS if Net CAGR beats VOO_KRW and VOO+Cash
            verdict = "PASS" if (ex_voo > 0.0 and ex_voo_cash > 0.0) else "FAIL"

            ex30_voo = net30_m["cagr_pct"] - voo_cagr
            verdict_30bp = "PASS" if ex30_voo > 0.0 else "FAIL"

            rows.append(
                {
                    "test_id": test_id,
                    "strategy_id": strat_id,
                    "gross_total_ret_pct": gross_m["total_return_pct"],
                    "gross_cagr_pct": gross_m["cagr_pct"],
                    "gross_mdd_pct": gross_m["mdd_pct"],
                    "gross_sharpe": gross_m["sharpe"],
                    "net_total_ret_pct": net_m["total_return_pct"],
                    "net_cagr_pct": net_m["cagr_pct"],
                    "net_mdd_pct": net_m["mdd_pct"],
                    "net_sharpe": net_m["sharpe"],
                    "net_calmar": net_m["calmar"],
                    "cost_drag_100m": total_cost_krw / 1e8,
                    "avg_cash_pct": avg_cash_pct,
                    "invested_cagr_pct": inv_m["invested_cagr_pct"],
                    "ann_turnover_1way": ann_turnover,
                    "n_buys": n_buys,
                    "n_sells": n_sells,
                    "hard_stop_count": stops["hard_stop_count"],
                    "hard_stop_pnl_100m": stops["hard_stop_pnl_100m"],
                    "trailing_stop_count": stops["trailing_stop_count"],
                    "trailing_stop_pnl_100m": stops["trailing_stop_pnl_100m"],
                    "rt_win_rate_pct": rt["roundtrip_win_rate_pct"],
                    "rt_profit_factor": rt["roundtrip_profit_factor"],
                    "voo_krw_cagr_pct": voo_cagr,
                    "voo_cash_cagr_pct": voo_cash_cagr,
                    "qqq_krw_cagr_pct": qqq_cagr,
                    "excess_vs_voo_cagr_pct": ex_voo,
                    "excess_vs_voo_cash_cagr_pct": ex_voo_cash,
                    "excess_vs_qqq_cagr_pct": ex_qqq,
                    "verdict": verdict,
                    "net_30bp_cagr_pct": net30_m["cagr_pct"],
                    "excess_30bp_vs_voo_cagr_pct": ex30_voo,
                    "verdict_30bp": verdict_30bp,
                }
            )

            # Regimes on net equity curve
            regimes_out[test_id][strat_id] = {
                name: _regime_return_pct(eq_net, s_dt, e_dt)
                for name, s_dt, e_dt in REGIMES
            }

    df_summary = pd.DataFrame(rows)
    df_summary.to_csv(reports_dir / "summary.csv", index=False)

    payload = {
        "wave": wave,
        "net_cost_rate_oneway": NET_COST_RATE,
        "summary": rows,
        "regimes": regimes_out,
        "benchmarks": benchmarks_out,
    }
    (reports_dir / "summary.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False, default=str),
        encoding="utf-8",
    )

    md = _render_markdown(payload, strategy_order)
    (reports_dir / "summary.md").write_text(md, encoding="utf-8")
    return payload


def _render_markdown(payload: Dict[str, Any], strategy_order: Tuple[str, ...]) -> str:
    wave = payload["wave"]
    rows = payload["summary"]
    regimes = payload["regimes"]
    bms = payload["benchmarks"]

    lines: List[str] = [
        f"# Phase 2 Permanent Scorecard — `{wave}`",
        "",
        f"- Baseline: `v125_prod` (immutable from Final Gate)",
        f"- Transaction Cost Assumption: **0.20% one-way** (`Net` columns)",
        "",
    ]

    for test_id in TEST_ORDER:
        t_rows = [r for r in rows if r["test_id"] == test_id]
        lines.append(f"## Test: `{test_id}`")
        lines.append("")
        lines.append(
            "| Strategy | Gross Ret | Net Ret | Net CAGR | Net MDD | Net Sharpe | Calmar | Avg Cash | Inv CAGR | Turn/yr | Buys/Sells | HS (cnt / 100M) | TS (cnt / 100M) | RT Win% | RT PF | vs VOO | vs VOO+Cash | vs QQQ | Verdict | Net30 CAGR | 30bp vs VOO |"
        )
        lines.append(
            "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | ---: | :---: |"
        )
        for r in t_rows:
            lines.append(
                f"| `{r['strategy_id']}` | "
                f"{_fmt(r['gross_total_ret_pct'], '+.1f', '%')} | "
                f"{_fmt(r['net_total_ret_pct'], '+.1f', '%')} | "
                f"{_fmt(r['net_cagr_pct'], '+.2f', '%')} | "
                f"{_fmt(r['net_mdd_pct'], '.2f', '%')} | "
                f"{_fmt(r['net_sharpe'], '.2f')} | "
                f"{_fmt(r['net_calmar'], '.2f')} | "
                f"{_fmt(r['avg_cash_pct'], '.1f', '%')} | "
                f"{_fmt(r['invested_cagr_pct'], '+.2f', '%')} | "
                f"{_fmt(r['ann_turnover_1way'], '.2f')}x | "
                f"{r['n_buys']}/{r['n_sells']} | "
                f"{r['hard_stop_count']} ({r['hard_stop_pnl_100m']:+.2f}) | "
                f"{r['trailing_stop_count']} ({r['trailing_stop_pnl_100m']:+.2f}) | "
                f"{_fmt(r['rt_win_rate_pct'], '.1f', '%')} | "
                f"{_fmt(r['rt_profit_factor'], '.2f')} | "
                f"{_fmt(r['excess_vs_voo_cagr_pct'], '+.2f', '%')} | "
                f"{_fmt(r['excess_vs_voo_cash_cagr_pct'], '+.2f', '%')} | "
                f"{_fmt(r['excess_vs_qqq_cagr_pct'], '+.2f', '%')} | "
                f"**{r['verdict']}** | "
                f"{_fmt(r['net_30bp_cagr_pct'], '+.2f', '%')} | "
                f"**{r['verdict_30bp']}** ({_fmt(r['excess_30bp_vs_voo_cagr_pct'], '+.2f', '%')}) |"
            )
        lines.append("")
        voo = bms[test_id]["VOO_KRW"]
        qqq = bms[test_id]["QQQ_KRW"]
        lines.append(
            f"> Benchmarks (`{test_id}`): `VOO KRW` CAGR {voo['cagr_pct']:+.2f}% (MDD {voo['mdd_pct']:.2f}%), "
            f"`QQQ KRW` CAGR {qqq['cagr_pct']:+.2f}% (MDD {qqq['mdd_pct']:.2f}%)"
        )
        lines.append("")

    # Regime tables for full and ytd2026_snapshot
    for test_id in ("full", "ytd2026_snapshot"):
        lines.append(f"## Market Regimes (`{test_id}`, Net 0.20%)")
        lines.append("")
        active_regimes = [
            name
            for name, _, _ in REGIMES
            if any(regimes[test_id][s].get(name) is not None for s in strategy_order)
        ]
        header = "| Strategy | " + " | ".join(active_regimes) + " |"
        sep = "| :--- | " + " | ".join("---:" for _ in active_regimes) + " |"
        lines.append(header)
        lines.append(sep)
        for s in strategy_order:
            vals = [
                _fmt(regimes[test_id][s].get(name), "+.1f", "%")
                if regimes[test_id][s].get(name) is not None
                else "-"
                for name in active_regimes
            ]
            lines.append(f"| `{s}` | " + " | ".join(vals) + " |")
        lines.append("")

    return "\n".join(lines) + "\n"


def _eval_audit_run(
    rdir: Path,
    *,
    run_id: str,
    axis: str,
    data_dir: Path,
    fx_usd: pd.Series,
) -> Dict[str, Any]:
    meta = json.loads((rdir / "run_meta.json").read_text(encoding="utf-8"))
    eq_df = pd.read_parquet(rdir / "equity_curve.parquet")
    fills_df = pd.read_parquet(rdir / "fills.parquet")

    eq_df["date"] = pd.to_datetime(eq_df["date"]).dt.normalize()
    if not fills_df.empty:
        fills_df["date"] = pd.to_datetime(fills_df["date"]).dt.normalize()

    init_cap = float(meta["initial_capital"])
    dates = pd.DatetimeIndex(eq_df["date"])
    eq_gross = pd.Series(eq_df["equity"].to_numpy(dtype=float), index=dates)
    gross_m = _curve_metrics(eq_gross, init_cap)

    eq_net20, _ = _apply_cost_drag(eq_gross, init_cap, fills_df, 0.002)
    net20_m = _curve_metrics(eq_net20, init_cap)

    eq_net30, _ = _apply_cost_drag(eq_gross, init_cap, fills_df, 0.003)
    net30_m = _curve_metrics(eq_net30, init_cap)

    avg_cash_pct = float(eq_df["cash_pct"].mean()) * 100.0 if len(eq_df) else 0.0
    ret_2026 = _regime_return_pct(eq_net20, "2026-01-01", "2026-12-07")

    bms = _load_benchmarks(dates, data_dir, fx_usd)
    voo_curve = (bms["VOO_KRW"] / float(bms["VOO_KRW"].iloc[0])) * init_cap
    qqq_curve = (bms["QQQ_KRW"] / float(bms["QQQ_KRW"].iloc[0])) * init_cap
    voo_m = _curve_metrics(voo_curve, init_cap)
    qqq_m = _curve_metrics(qqq_curve, init_cap)

    return {
        "axis": axis,
        "run_id": run_id,
        "start": str(meta.get("start", str(dates[0].date()))),
        "end": str(meta.get("end", str(dates[-1].date()))),
        "gross_cagr_pct": gross_m["cagr_pct"],
        "net20_cagr_pct": net20_m["cagr_pct"],
        "net30_cagr_pct": net30_m["cagr_pct"],
        "net20_mdd_pct": net20_m["mdd_pct"],
        "net20_sharpe": net20_m["sharpe"],
        "net20_calmar": net20_m["calmar"],
        "avg_cash_pct": avg_cash_pct,
        "ret_2026_pct": ret_2026,
        "voo_cagr_pct": voo_m["cagr_pct"],
        "voo_mdd_pct": voo_m["mdd_pct"],
        "qqq_cagr_pct": qqq_m["cagr_pct"],
        "qqq_mdd_pct": qqq_m["mdd_pct"],
        "excess_vs_voo_cagr_pct": net20_m["cagr_pct"] - voo_m["cagr_pct"],
        "excess30_vs_voo_cagr_pct": net30_m["cagr_pct"] - voo_m["cagr_pct"],
        "excess_vs_qqq_cagr_pct": net20_m["cagr_pct"] - qqq_m["cagr_pct"],
    }


def generate_audit_report(
    wave: str,
    *,
    out_root: Path,
    champion_run_dir: Optional[Path] = None,
    data_dir: Path = Path("data"),
) -> Dict[str, Any]:
    if wave == "wave35_audit":
        champ_id = "W25D_Hybrid_EqScale"
        champ_src = "wave25"
        default_champ_dir = DEFAULT_PHASE2_ROOT / "wave25" / "runs" / "full__W25D_Hybrid_EqScale"
        audit_spec = WAVE35_AUDIT_RUNS
        title = "# Phase 2 Wave 3.5 — Anti-Overfitting Audit Summary"
        plateau_desc = "`Net20 CAGR >= 14.5%`, `Sharpe >= 0.85`, `MDD >= -25.0%` across all 4"
        dual_start_gate = False
    elif wave == "wave55_final_audit":
        champ_id = "W45D_P4_TrailMid"
        champ_src = "wave45"
        default_champ_dir = DEFAULT_PHASE2_ROOT / "wave45" / "runs" / "full__W45D_P4_TrailMid"
        audit_spec = WAVE55_FINAL_AUDIT_RUNS
        title = "# Phase 2 Wave 5.5 — Final Anti-Overfitting Audit Summary"
        plateau_desc = "`Net20 CAGR >= 17.0%`, `Net30 CAGR >= 15.5%`, `Sharpe >= 0.85` across all 4"
        dual_start_gate = True
    else:
        raise ValueError(f"Unsupported audit wave: {wave!r}")

    cdir = champion_run_dir if champion_run_dir is not None else default_champ_dir
    runs_dir = out_root / "runs"
    reports_dir = out_root / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)

    fx_usd, _fx_jpy, _fx_hkd = load_fx_for_fms()

    champ = _eval_audit_run(
        cdir,
        run_id=champ_id,
        axis="CHAMPION",
        data_dir=data_dir,
        fx_usd=fx_usd,
    )

    rows: List[Dict[str, Any]] = [champ]
    for axis, run_id, _s, _e, _cfg in audit_spec:
        rdir = runs_dir / run_id
        if not (rdir / "equity_curve.parquet").exists():
            raise FileNotFoundError(f"Missing {wave} audit run: {rdir}")
        rows.append(
            _eval_audit_run(
                rdir,
                run_id=run_id,
                axis=axis,
                data_dir=data_dir,
                fx_usd=fx_usd,
            )
        )

    loo_rows: List[Dict[str, Any]] = []
    plateau_rows: List[Dict[str, Any]] = []
    start_rows: List[Dict[str, Any]] = []

    for r in rows:
        r["delta_net20_cagr_pct"] = r["net20_cagr_pct"] - champ["net20_cagr_pct"]
        r["delta_net30_cagr_pct"] = r["net30_cagr_pct"] - champ["net30_cagr_pct"]
        r["delta_mdd_pct"] = r["net20_mdd_pct"] - champ["net20_mdd_pct"]
        r["delta_sharpe"] = r["net20_sharpe"] - champ["net20_sharpe"]
        r["delta_calmar"] = r["net20_calmar"] - champ["net20_calmar"]
        if r["ret_2026_pct"] is not None and champ["ret_2026_pct"] is not None:
            r["delta_2026_pct"] = r["ret_2026_pct"] - champ["ret_2026_pct"]
        else:
            r["delta_2026_pct"] = None

        if r["axis"] == "LOO":
            hurts_cagr = r["delta_net20_cagr_pct"] < -0.30
            hurts_mdd = r["delta_mdd_pct"] < -1.00
            hurts_sharpe = r["delta_sharpe"] < -0.03
            r["verdict"] = "KEEP" if (hurts_cagr or hurts_mdd or hurts_sharpe) else "PRUNE"
            loo_rows.append(r)
        elif r["axis"] == "PLATEAU":
            if wave == "wave55_final_audit":
                ok = (
                    r["net20_cagr_pct"] >= 17.0
                    and r["net30_cagr_pct"] >= 15.5
                    and r["net20_sharpe"] >= 0.85
                )
            else:
                ok = (
                    r["net20_cagr_pct"] >= 14.5
                    and r["net20_sharpe"] >= 0.85
                    and r["net20_mdd_pct"] >= -25.0
                )
            r["verdict"] = "PASS" if ok else "FAIL"
            plateau_rows.append(r)
        elif r["axis"] == "START":
            r["verdict_20bp"] = "PASS" if r["excess_vs_voo_cagr_pct"] > 0.0 else "FAIL"
            r["verdict_30bp"] = "PASS" if r["excess30_vs_voo_cagr_pct"] > 0.0 else "FAIL"
            if dual_start_gate:
                r["verdict"] = (
                    "PASS"
                    if (r["verdict_20bp"] == "PASS" and r["verdict_30bp"] == "PASS")
                    else "FAIL"
                )
            else:
                r["verdict"] = r["verdict_20bp"]
            start_rows.append(r)
        else:
            r["verdict"] = "REF"

    plateau_all_pass = all(r["verdict"] == "PASS" for r in plateau_rows)
    start_beat_voo_20_count = sum(1 for r in start_rows if r["verdict_20bp"] == "PASS")
    start_beat_voo_30_count = sum(1 for r in start_rows if r["verdict_30bp"] == "PASS")
    start_beat_voo_count = sum(1 for r in start_rows if r["verdict"] == "PASS")

    pd.DataFrame(rows).to_csv(reports_dir / "audit_summary.csv", index=False)

    payload = {
        "wave": wave,
        "champion": champ,
        "loo": loo_rows,
        "plateau": plateau_rows,
        "start_date": start_rows,
        "summary_verdicts": {
            "loo_keep_count": sum(1 for r in loo_rows if r["verdict"] == "KEEP"),
            "loo_total": len(loo_rows),
            "plateau_all_pass": plateau_all_pass,
            "start_beat_voo_count": start_beat_voo_count,
            "start_beat_voo_20bp_count": start_beat_voo_20_count,
            "start_beat_voo_30bp_count": start_beat_voo_30_count,
            "start_total": len(start_rows),
        },
    }
    (reports_dir / "audit_summary.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False, default=str),
        encoding="utf-8",
    )

    lines: List[str] = [
        title,
        "",
        f"- Champion Reference: `{champ_id}` (`{champ['start']}..{champ['end']}`, reused from `{champ_src}`)",
        f"- Champion Net20 CAGR: **{champ['net20_cagr_pct']:+.2f}%** | Net30 CAGR: **{champ['net30_cagr_pct']:+.2f}%** | MDD: **{champ['net20_mdd_pct']:.2f}%** | Sharpe: **{champ['net20_sharpe']:.2f}** | Calmar: **{champ['net20_calmar']:.2f}** | 2026 Ret: **{_fmt(champ['ret_2026_pct'], '+.2f', '%')}**",
        "",
        "## Table 1 — Axis 1: Leave-One-Out (LOO) Pruning Verdict (`2018-01-01..2026-12-07`)",
        "",
        "| Run | Net20 CAGR (Δ) | Net30 CAGR (Δ) | Net20 MDD (Δ) | Sharpe (Δ) | Calmar (Δ) | 2026 Ret (Δ) | Avg Cash | Verdict |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |",
        f"| `{champ_id}` (Ref) | {champ['net20_cagr_pct']:+.2f}% | {champ['net30_cagr_pct']:+.2f}% | {champ['net20_mdd_pct']:.2f}% | {champ['net20_sharpe']:.2f} | {champ['net20_calmar']:.2f} | {_fmt(champ['ret_2026_pct'], '+.2f', '%')} | {champ['avg_cash_pct']:.1f}% | **REF** |",
    ]
    for r in loo_rows:
        lines.append(
            f"| `{r['run_id']}` | "
            f"{r['net20_cagr_pct']:+.2f}% ({r['delta_net20_cagr_pct']:+.2f}pp) | "
            f"{r['net30_cagr_pct']:+.2f}% ({r['delta_net30_cagr_pct']:+.2f}pp) | "
            f"{r['net20_mdd_pct']:.2f}% ({r['delta_mdd_pct']:+.2f}pp) | "
            f"{r['net20_sharpe']:.2f} ({r['delta_sharpe']:+.2f}) | "
            f"{r['net20_calmar']:.2f} ({r['delta_calmar']:+.2f}) | "
            f"{_fmt(r['ret_2026_pct'], '+.2f', '%')} ({_fmt(r['delta_2026_pct'], '+.2f', 'pp')}) | "
            f"{r['avg_cash_pct']:.1f}% | **{r['verdict']}** |"
        )
    lines.extend([
        "",
        "> LOO Rule: `KEEP` if removing the component degrades Net20 CAGR by >0.30pp, MDD by >1.00pp, or Sharpe by >0.03; otherwise `PRUNE`.",
        "",
        "## Table 2 — Axis 2: Parameter Plateau Sensitivity (`2018-01-01..2026-12-07`)",
        "",
        f"- Plateau Gate ({plateau_desc}): **{'ALL PASS' if plateau_all_pass else 'FAIL'}**",
        "",
        "| Run | Net20 CAGR (Δ) | Net30 CAGR (Δ) | Net20 MDD (Δ) | Sharpe (Δ) | Calmar | 2026 Ret | Avg Cash | Verdict |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |",
        f"| `{champ_id}` (Ref) | {champ['net20_cagr_pct']:+.2f}% | {champ['net30_cagr_pct']:+.2f}% | {champ['net20_mdd_pct']:.2f}% | {champ['net20_sharpe']:.2f} | {champ['net20_calmar']:.2f} | {_fmt(champ['ret_2026_pct'], '+.2f', '%')} | {champ['avg_cash_pct']:.1f}% | **REF** |",
    ])
    for r in plateau_rows:
        lines.append(
            f"| `{r['run_id']}` | "
            f"{r['net20_cagr_pct']:+.2f}% ({r['delta_net20_cagr_pct']:+.2f}pp) | "
            f"{r['net30_cagr_pct']:+.2f}% ({r['delta_net30_cagr_pct']:+.2f}pp) | "
            f"{r['net20_mdd_pct']:.2f}% ({r['delta_mdd_pct']:+.2f}pp) | "
            f"{r['net20_sharpe']:.2f} ({r['delta_sharpe']:+.2f}) | "
            f"{r['net20_calmar']:.2f} | "
            f"{_fmt(r['ret_2026_pct'], '+.2f', '%')} | "
            f"{r['avg_cash_pct']:.1f}% | **{r['verdict']}** |"
        )
    lines.extend([
        "",
        f"## Table 3 — Axis 3: Start-Date Perturbation (`{champ_id}` exact config)",
        "",
        f"- Beat same-window `VOO KRW` at **0.20%**: **{start_beat_voo_20_count}/{len(start_rows)}** | at **0.30%**: **{start_beat_voo_30_count}/{len(start_rows)}**",
        "",
        "| Run | Window | Net20 CAGR | Net30 CAGR | Net20 MDD | Sharpe | VOO KRW CAGR (MDD) | QQQ KRW CAGR (MDD) | 20bp vs VOO | 30bp vs VOO | vs QQQ (20bp) | Verdict |",
        "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |",
        f"| `{champ_id}` (Ref) | `{champ['start']}..{champ['end']}` | {champ['net20_cagr_pct']:+.2f}% | {champ['net30_cagr_pct']:+.2f}% | {champ['net20_mdd_pct']:.2f}% | {champ['net20_sharpe']:.2f} | {champ['voo_cagr_pct']:+.2f}% ({champ['voo_mdd_pct']:.2f}%) | {champ['qqq_cagr_pct']:+.2f}% ({champ['qqq_mdd_pct']:.2f}%) | {champ['excess_vs_voo_cagr_pct']:+.2f}pp | {champ['excess30_vs_voo_cagr_pct']:+.2f}pp | {champ['excess_vs_qqq_cagr_pct']:+.2f}pp | **REF** |",
    ])
    for r in start_rows:
        lines.append(
            f"| `{r['run_id']}` | `{r['start']}..{r['end']}` | "
            f"{r['net20_cagr_pct']:+.2f}% | {r['net30_cagr_pct']:+.2f}% | "
            f"{r['net20_mdd_pct']:.2f}% | {r['net20_sharpe']:.2f} | "
            f"{r['voo_cagr_pct']:+.2f}% ({r['voo_mdd_pct']:.2f}%) | "
            f"{r['qqq_cagr_pct']:+.2f}% ({r['qqq_mdd_pct']:.2f}%) | "
            f"{r['excess_vs_voo_cagr_pct']:+.2f}pp | {r['excess30_vs_voo_cagr_pct']:+.2f}pp | "
            f"{r['excess_vs_qqq_cagr_pct']:+.2f}pp | **{r['verdict']}** |"
        )
    lines.append("")

    (reports_dir / "audit_summary.md").write_text("\n".join(lines), encoding="utf-8")
    return payload


def generate_wave35_audit_report(
    *,
    out_root: Path,
    champion_run_dir: Path = DEFAULT_PHASE2_ROOT / "wave25" / "runs" / "full__W25D_Hybrid_EqScale",
    data_dir: Path = Path("data"),
) -> Dict[str, Any]:
    return generate_audit_report(
        "wave35_audit",
        out_root=out_root,
        champion_run_dir=champion_run_dir,
        data_dir=data_dir,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate Phase 2 Permanent Scorecard.")
    parser.add_argument(
        "--wave",
        default="wave1",
        choices=sorted(list(WAVES.keys()) + ["wave35_audit", "wave55_final_audit"]),
    )
    parser.add_argument("--out-root", default=None)
    parser.add_argument("--baseline-runs-dir", default=str(DEFAULT_BASELINE_RUNS_DIR))
    parser.add_argument("--data-dir", default="data")
    args = parser.parse_args()

    out_root = Path(args.out_root) if args.out_root else (DEFAULT_PHASE2_ROOT / args.wave)
    if args.wave in ("wave35_audit", "wave55_final_audit"):
        generate_audit_report(
            args.wave,
            out_root=out_root,
            data_dir=Path(args.data_dir),
        )
        print(f"[phase2:{args.wave}] Audit summary written to {out_root / 'reports'}")
        return

    generate_wave_report(
        args.wave,
        out_root=out_root,
        baseline_runs_dir=Path(args.baseline_runs_dir),
        data_dir=Path(args.data_dir),
    )
    print(f"[phase2:{args.wave}] Scorecard written to {out_root / 'reports'}")


if __name__ == "__main__":
    main()
