"""Scorecard for the Stage-1 trailing rearm matrix.

Usage:
    python -m research.trailing_rearm.report
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from research.final_gate.report_final_gate import (
    _apply_cost_drag,
    _curve_metrics,
    _load_benchmarks,
)
from research.trailing_rearm.policies import COST_BASES, POLICY_IDS
from src.data.fx_loader import load_fx_for_fms

DEFAULT_OUT_ROOT = Path("logs/trailing_rearm")
BASELINE_W45D = Path("logs/phase2_tuning/wave45/runs/full__W45D_P4_TrailMid")
OOS_START = pd.Timestamp("2023-01-01")
COST_RATES = (0.001, 0.002, 0.003)
BASELINE_COST = 0.002


def _run_dir(root: Path, policy_id: str, cost_basis: str) -> Path:
    return root / "runs" / f"{policy_id}__{cost_basis}"


def _load_run(path: Path) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, Any]]:
    eq = pd.read_parquet(path / "equity_curve.parquet")
    eq["date"] = pd.to_datetime(eq["date"]).dt.normalize()
    fills = pd.read_parquet(path / "fills.parquet")
    if not fills.empty:
        fills["date"] = pd.to_datetime(fills["date"]).dt.normalize()
    meta = json.loads((path / "run_meta.json").read_text(encoding="utf-8"))
    return eq, fills, meta


def _equity_series(eq: pd.DataFrame) -> pd.Series:
    s = eq.set_index("date")["equity"].astype(float).sort_index()
    return s


def _slice_metrics(
    eq: pd.Series,
    fills: pd.DataFrame,
    start: pd.Timestamp,
    end: pd.Timestamp,
    cost_rate: float,
) -> Dict[str, Any]:
    window = eq.loc[(eq.index >= start) & (eq.index <= end)]
    if window.empty:
        return {}
    init = float(window.iloc[0])
    # Cost drag uses fills inside the window; equity path is the sliced curve.
    if fills is None or fills.empty:
        fslice = pd.DataFrame(columns=["date", "amount_krw"])
    else:
        fslice = fills.loc[(fills["date"] >= start) & (fills["date"] <= end)].copy()
    net, _ = _apply_cost_drag(window, init, fslice, cost_rate)
    m = _curve_metrics(net, init)
    return m


def _trail_stats(fills: pd.DataFrame, trading_index: pd.DatetimeIndex) -> Dict[str, Any]:
    if fills is None or fills.empty:
        return {
            "trail_fires": 0,
            "positions_with_2plus": 0,
            "refires_within_10d": 0,
        }
    trail = fills.loc[
        (fills["side"] == "SELL")
        & fills["reason"].astype(str).str.contains("TRAILING_STOP")
    ].copy()
    fires = int(len(trail))
    if trail.empty:
        return {
            "trail_fires": 0,
            "positions_with_2plus": 0,
            "refires_within_10d": 0,
        }
    trail = trail.sort_values(["ticker", "date"])
    # Position lifetime: BUY after a full exit starts a new life. Approximate by
    # grouping consecutive trail fills until a later BUY with no shares... Use
    # fill sequence: a new position starts at the first BUY after the ticker was flat.
    buys = fills.loc[fills["side"] == "BUY", ["date", "ticker"]].copy()
    sells = fills.loc[fills["side"] == "SELL", ["date", "ticker", "position_closed"]].copy()

    date_pos = {pd.Timestamp(d).normalize(): i for i, d in enumerate(trading_index)}

    two_plus = 0
    refire_10 = 0
    for ticker, g in trail.groupby("ticker"):
        lives: List[List[pd.Timestamp]] = []
        current: List[pd.Timestamp] = []
        ticker_fills = fills.loc[fills["ticker"] == ticker].sort_values("date")
        open_life = False
        life_trails: List[pd.Timestamp] = []
        for _, row in ticker_fills.iterrows():
            dt = pd.Timestamp(row["date"]).normalize()
            if row["side"] == "BUY":
                if not open_life:
                    if life_trails:
                        lives.append(life_trails)
                    life_trails = []
                    open_life = True
            elif row["side"] == "SELL" and "TRAILING_STOP" in str(row.get("reason") or ""):
                life_trails.append(dt)
                if bool(row.get("position_closed")):
                    lives.append(life_trails)
                    life_trails = []
                    open_life = False
            elif row["side"] == "SELL" and bool(row.get("position_closed")):
                if life_trails:
                    lives.append(life_trails)
                life_trails = []
                open_life = False
        if life_trails:
            lives.append(life_trails)
        for life in lives:
            if len(life) >= 2:
                two_plus += 1
            for a, b in zip(life, life[1:]):
                ia = date_pos.get(pd.Timestamp(a).normalize())
                ib = date_pos.get(pd.Timestamp(b).normalize())
                if ia is None or ib is None:
                    delta = int((pd.Timestamp(b) - pd.Timestamp(a)).days)
                    if 0 < delta <= 14:
                        refire_10 += 1
                elif 0 < (ib - ia) <= 10:
                    refire_10 += 1
    return {
        "trail_fires": fires,
        "positions_with_2plus": int(two_plus),
        "refires_within_10d": int(refire_10),
    }


def _yearly_rows(
    eq: pd.Series,
    fills: pd.DataFrame,
    cost_rate: float,
    voo: Optional[pd.Series],
) -> List[Dict[str, Any]]:
    rows = []
    years = sorted({int(d.year) for d in eq.index})
    for year in years:
        start = pd.Timestamp(f"{year}-01-01")
        end = pd.Timestamp(f"{year}-12-31")
        window = eq.loc[(eq.index >= start) & (eq.index <= end)]
        if len(window) < 2:
            continue
        m = _slice_metrics(eq, fills, window.index[0], window.index[-1], cost_rate)
        vs_voo = None
        if voo is not None and not voo.empty:
            vw = voo.loc[(voo.index >= window.index[0]) & (voo.index <= window.index[-1])]
            if len(vw) >= 2 and float(vw.iloc[0]) > 0:
                voo_eq = vw / float(vw.iloc[0]) * float(window.iloc[0])
                vm = _curve_metrics(voo_eq, float(window.iloc[0]))
                vs_voo = float(m.get("cagr_pct", 0.0)) - float(vm.get("cagr_pct", 0.0))
        rows.append(
            {
                "year": year,
                "net_cagr_pct": m.get("cagr_pct"),
                "net_mdd_pct": m.get("mdd_pct"),
                "net_sharpe": m.get("sharpe"),
                "calmar": m.get("calmar"),
                "vs_voo_cagr_pct": vs_voo,
            }
        )
    return rows


def _fmt(v: Any, spec: str = ".2f") -> str:
    if v is None or (isinstance(v, float) and not np.isfinite(v)):
        return "n/a"
    return format(float(v), spec)


def _parity(b0_dir: Path, baseline_dir: Path) -> Dict[str, Any]:
    out: Dict[str, Any] = {"baseline_exists": baseline_dir.exists()}
    if not baseline_dir.exists():
        out["note"] = f"baseline missing: {baseline_dir}"
        return out
    eq_b0 = pd.read_parquet(b0_dir / "equity_curve.parquet")
    eq_ref = pd.read_parquet(baseline_dir / "equity_curve.parquet")
    fills_b0 = pd.read_parquet(b0_dir / "fills.parquet")
    fills_ref = pd.read_parquet(baseline_dir / "fills.parquet")
    ev_b0 = pd.read_parquet(b0_dir / "status_events.parquet")
    ev_ref = pd.read_parquet(baseline_dir / "status_events.parquet")
    meta_b0 = json.loads((b0_dir / "run_meta.json").read_text(encoding="utf-8"))
    meta_ref = json.loads((baseline_dir / "run_meta.json").read_text(encoding="utf-8"))

    def _eq_match(a: pd.DataFrame, b: pd.DataFrame) -> bool:
        try:
            pd.testing.assert_frame_equal(
                a.reset_index(drop=True),
                b.reset_index(drop=True),
                check_exact=False,
                rtol=0.0,
                atol=1e-6,
            )
            return True
        except AssertionError:
            return False

    equity_exact = False
    try:
        pd.testing.assert_frame_equal(
            eq_b0.reset_index(drop=True),
            eq_ref.reset_index(drop=True),
            check_exact=True,
        )
        equity_exact = True
    except AssertionError:
        equity_exact = False

    out.update(
        {
            "equity_exact": equity_exact,
            "equity_close": _eq_match(eq_b0, eq_ref),
            "n_days_b0": int(len(eq_b0)),
            "n_days_ref": int(len(eq_ref)),
            "n_fills_b0": int(len(fills_b0)),
            "n_fills_ref": int(len(fills_ref)),
            "n_events_b0": int(len(ev_b0)),
            "n_events_ref": int(len(ev_ref)),
            "final_equity_b0": float(meta_b0.get("final_equity", float("nan"))),
            "final_equity_ref": float(meta_ref.get("final_equity", float("nan"))),
            "final_equity_match": abs(
                float(meta_b0.get("final_equity", 0.0))
                - float(meta_ref.get("final_equity", 0.0))
            )
            < 1e-4,
        }
    )
    return out


def main(argv: Optional[List[str]] = None) -> None:
    parser = argparse.ArgumentParser(description="Trailing rearm Stage-1 report")
    parser.add_argument("--out-root", default=str(DEFAULT_OUT_ROOT))
    parser.add_argument("--baseline-dir", default=str(BASELINE_W45D))
    parser.add_argument("--data-dir", default="data")
    args = parser.parse_args(argv)

    root = Path(args.out_root)
    reports = root / "reports"
    reports.mkdir(parents=True, exist_ok=True)

    fx_usd, _, _ = load_fx_for_fms()
    summary_rows: List[Dict[str, Any]] = []
    yearly_all: Dict[str, List[Dict[str, Any]]] = {}
    payload: Dict[str, Any] = {"runs": {}, "parity": {}, "fifo_vs_avg": {}}

    b0_fifo_dir = _run_dir(root, "B0", "FIFO")
    payload["parity"] = _parity(b0_fifo_dir, Path(args.baseline_dir))

    voo_krw = None
    for policy_id in POLICY_IDS:
        for cost_basis in COST_BASES:
            run_path = _run_dir(root, policy_id, cost_basis)
            if not (run_path / "equity_curve.parquet").exists():
                raise SystemExit(f"missing run artifacts: {run_path}")
            eq_df, fills, meta = _load_run(run_path)
            eq = _equity_series(eq_df)
            if voo_krw is None:
                benches = _load_benchmarks(eq.index, Path(args.data_dir), fx_usd)
                voo_krw = benches["VOO_KRW"]

            full_net = _slice_metrics(
                eq, fills, eq.index[0], eq.index[-1], BASELINE_COST
            )
            oos_net = _slice_metrics(eq, fills, OOS_START, eq.index[-1], BASELINE_COST)
            trail = _trail_stats(fills, eq.index)
            voo_full = None
            if voo_krw is not None:
                vw = voo_krw.reindex(eq.index).ffill()
                voo_eq = vw / float(vw.iloc[0]) * float(eq.iloc[0])
                vm = _curve_metrics(voo_eq, float(eq.iloc[0]))
                voo_full = float(full_net["cagr_pct"]) - float(vm["cagr_pct"])

            cost_block = {}
            for rate in COST_RATES:
                cm = _slice_metrics(eq, fills, eq.index[0], eq.index[-1], rate)
                cost_block[f"{rate * 100:.2f}pct"] = {
                    "net_cagr_pct": cm.get("cagr_pct"),
                    "net_mdd_pct": cm.get("mdd_pct"),
                    "net_sharpe": cm.get("sharpe"),
                    "calmar": cm.get("calmar"),
                }

            yearly = _yearly_rows(eq, fills, BASELINE_COST, voo_krw)
            key = f"{policy_id}__{cost_basis}"
            yearly_all[key] = yearly
            row = {
                "policy_id": policy_id,
                "cost_basis": cost_basis,
                "full_net_cagr_pct": full_net.get("cagr_pct"),
                "full_net_mdd_pct": full_net.get("mdd_pct"),
                "full_net_sharpe": full_net.get("sharpe"),
                "full_calmar": full_net.get("calmar"),
                "full_vs_voo_cagr_pct": voo_full,
                "oos_net_cagr_pct": oos_net.get("cagr_pct"),
                "oos_net_mdd_pct": oos_net.get("mdd_pct"),
                "oos_net_sharpe": oos_net.get("sharpe"),
                "oos_calmar": oos_net.get("calmar"),
                "trail_fires": trail["trail_fires"],
                "positions_with_2plus": trail["positions_with_2plus"],
                "refires_within_10d": trail["refires_within_10d"],
                "final_equity": meta.get("final_equity"),
                "wall_sec": meta.get("wall_sec"),
            }
            summary_rows.append(row)
            payload["runs"][key] = {
                **row,
                "cost_sensitivity": cost_block,
                "yearly": yearly,
                "meta": meta,
            }

    for policy_id in POLICY_IDS:
        fifo = payload["runs"][f"{policy_id}__FIFO"]
        avg = payload["runs"][f"{policy_id}__AVG_COST"]
        payload["fifo_vs_avg"][policy_id] = {
            "cagr_gap_avg_minus_fifo": float(avg["full_net_cagr_pct"])
            - float(fifo["full_net_cagr_pct"]),
            "mdd_gap_avg_minus_fifo": float(avg["full_net_mdd_pct"])
            - float(fifo["full_net_mdd_pct"]),
            "trail_fires_gap_avg_minus_fifo": int(avg["trail_fires"])
            - int(fifo["trail_fires"]),
        }

    df = pd.DataFrame(summary_rows)
    df.to_csv(reports / "summary.csv", index=False)
    (reports / "summary.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False, default=str), encoding="utf-8"
    )

    lines: List[str] = []
    lines.append("# Trailing rearm Stage 1")
    lines.append("")
    lines.append("Full period 2018-01-01 .. 2026-12-07. OOS slice 2023-01-01 .. 2026-12-07.")
    lines.append("Engine fills are fee-free. Tables below use **0.20% one-way** net.")
    lines.append("")
    lines.append("## B0+FIFO vs W45D_P4_TrailMid")
    lines.append("")
    parity = payload["parity"]
    if not parity.get("baseline_exists"):
        lines.append(f"Baseline run missing: `{args.baseline_dir}`. B0+FIFO numbers:")
        b0 = payload["runs"]["B0__FIFO"]
        lines.append(
            f"- Net CAGR {_fmt(b0['full_net_cagr_pct'])}%  MDD {_fmt(b0['full_net_mdd_pct'])}%  "
            f"Sharpe {_fmt(b0['full_net_sharpe'])}  fires {b0['trail_fires']}"
        )
    else:
        lines.append(
            f"- equity exact match: **{parity.get('equity_exact')}** | "
            f"final equity match: **{parity.get('final_equity_match')}**"
        )
        lines.append(
            f"- B0+FIFO final equity {_fmt(parity.get('final_equity_b0'), ',.2f')} vs "
            f"baseline {_fmt(parity.get('final_equity_ref'), ',.2f')}"
        )
        lines.append(
            f"- fills {parity.get('n_fills_b0')} vs {parity.get('n_fills_ref')} | "
            f"status events {parity.get('n_events_b0')} vs {parity.get('n_events_ref')}"
        )
    lines.append("")
    lines.append("## Full period (Net 0.20%)")
    lines.append("")
    lines.append(
        "| Policy | Cost | Net CAGR | Net MDD | Net Sharpe | Calmar | vs VOO | Trail fires | 2+ fire pos | Refire <=10d |"
    )
    lines.append("| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for row in summary_rows:
        lines.append(
            f"| `{row['policy_id']}` | {row['cost_basis']} | "
            f"{_fmt(row['full_net_cagr_pct'], '+.2f')}% | "
            f"{_fmt(row['full_net_mdd_pct'], '.2f')}% | "
            f"{_fmt(row['full_net_sharpe'], '.2f')} | "
            f"{_fmt(row['full_calmar'], '.2f')} | "
            f"{_fmt(row['full_vs_voo_cagr_pct'], '+.2f')}% | "
            f"{row['trail_fires']} | {row['positions_with_2plus']} | {row['refires_within_10d']} |"
        )
    lines.append("")
    lines.append("## OOS 2023-01-01 .. 2026-12-07 (Net 0.20%)")
    lines.append("")
    lines.append(
        "| Policy | Cost | Net CAGR | Net MDD | Net Sharpe | Calmar |"
    )
    lines.append("| :--- | :--- | ---: | ---: | ---: | ---: |")
    for row in summary_rows:
        lines.append(
            f"| `{row['policy_id']}` | {row['cost_basis']} | "
            f"{_fmt(row['oos_net_cagr_pct'], '+.2f')}% | "
            f"{_fmt(row['oos_net_mdd_pct'], '.2f')}% | "
            f"{_fmt(row['oos_net_sharpe'], '.2f')} | "
            f"{_fmt(row['oos_calmar'], '.2f')} |"
        )
    lines.append("")
    lines.append("## FIFO vs AVG_COST gaps (AVG minus FIFO, full Net 0.20%)")
    lines.append("")
    lines.append("| Policy | CAGR gap | MDD gap | Trail fire gap |")
    lines.append("| :--- | ---: | ---: | ---: |")
    for policy_id in POLICY_IDS:
        g = payload["fifo_vs_avg"][policy_id]
        lines.append(
            f"| `{policy_id}` | {_fmt(g['cagr_gap_avg_minus_fifo'], '+.2f')}pp | "
            f"{_fmt(g['mdd_gap_avg_minus_fifo'], '+.2f')}pp | "
            f"{g['trail_fires_gap_avg_minus_fifo']} |"
        )
    lines.append("")
    lines.append("## Cost sensitivity (full period Net CAGR / MDD)")
    lines.append("")
    lines.append("| Policy | Cost | 0.10% CAGR | 0.10% MDD | 0.20% CAGR | 0.20% MDD | 0.30% CAGR | 0.30% MDD |")
    lines.append("| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |")
    for policy_id in POLICY_IDS:
        for cost_basis in COST_BASES:
            key = f"{policy_id}__{cost_basis}"
            cs = payload["runs"][key]["cost_sensitivity"]
            c10 = cs["0.10pct"]
            c20 = cs["0.20pct"]
            c30 = cs["0.30pct"]
            lines.append(
                f"| `{policy_id}` | {cost_basis} | "
                f"{_fmt(c10['net_cagr_pct'], '+.2f')}% | {_fmt(c10['net_mdd_pct'], '.2f')}% | "
                f"{_fmt(c20['net_cagr_pct'], '+.2f')}% | {_fmt(c20['net_mdd_pct'], '.2f')}% | "
                f"{_fmt(c30['net_cagr_pct'], '+.2f')}% | {_fmt(c30['net_mdd_pct'], '.2f')}% |"
            )
    lines.append("")
    lines.append("## Yearly breakdown (Net 0.20%)")
    lines.append("")
    for key, yearly in yearly_all.items():
        lines.append(f"### `{key}`")
        lines.append("")
        lines.append("| Year | Net CAGR | Net MDD | Sharpe | Calmar | vs VOO |")
        lines.append("| ---: | ---: | ---: | ---: | ---: | ---: |")
        for y in yearly:
            lines.append(
                f"| {y['year']} | {_fmt(y['net_cagr_pct'], '+.2f')}% | "
                f"{_fmt(y['net_mdd_pct'], '.2f')}% | {_fmt(y['net_sharpe'], '.2f')} | "
                f"{_fmt(y['calmar'], '.2f')} | {_fmt(y['vs_voo_cagr_pct'], '+.2f')}pp |"
            )
        lines.append("")

    (reports / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[trailing_rearm] wrote {reports / 'summary.md'}")
    print(f"[trailing_rearm] parity: {json.dumps(payload['parity'], default=str)}")


if __name__ == "__main__":
    main()
