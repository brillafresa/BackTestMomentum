"""Step 3B: metrics + comparison tables from ``run_step3b_backtest`` outputs.

Writes ``step3b_backtest_comparison.csv``, ``step3b_yearly_returns.csv``,
``step3b_trips.csv`` and ``step3b_summary.md`` under ``logs/fms_lab/step3b_backtest/``.

    python -m research.fms_lab.report_step3b
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from src.data.fx_loader import load_fx_for_fms
from src.data.storage import StorageManager
from research.fms_lab.run_step3b_backtest import FORMULA_LABELS, OUT_DIR, PERIODS

YEARS = tuple(range(2018, 2027))
COST_BPS_PER_SIDE = 10.0
CRISES = {
    "crisis_2018q4": ("2018-09-20", "2018-12-24"),
    "crisis_covid2020": ("2020-02-19", "2020-03-23"),
    "crisis_bear2022": ("2022-01-03", "2022-10-14"),
    "crisis_tariff2025": ("2025-02-19", "2025-04-08"),
}


def equity_metrics(eq: pd.Series, initial: float) -> Dict[str, float]:
    eq = eq.astype(float)
    days = (eq.index[-1] - eq.index[0]).days
    years = days / 365.25 if days > 0 else float("nan")
    total = eq.iloc[-1] / initial - 1.0
    cagr = (eq.iloc[-1] / initial) ** (1.0 / years) - 1.0 if years and years > 0 else float("nan")
    path = pd.concat([pd.Series([initial]), eq.reset_index(drop=True)])
    dd = path / path.cummax() - 1.0
    mdd = float(dd.min())
    r = path.pct_change().dropna()
    sd = r.std(ddof=1)
    downside = math.sqrt(float((np.minimum(r, 0.0) ** 2).mean())) if len(r) else float("nan")
    return {
        "total_return": total,
        "cagr": cagr,
        "mdd": mdd,
        "calmar": cagr / abs(mdd) if mdd < 0 else float("nan"),
        "sharpe": float(r.mean() / sd * math.sqrt(252)) if sd > 0 else float("nan"),
        "sortino": float(r.mean() / downside * math.sqrt(252)) if downside > 0 else float("nan"),
        "ann_vol": float(sd * math.sqrt(252)),
        "years": years,
    }


def yearly_returns(eq: pd.Series, initial: float) -> Dict[str, float]:
    out: Dict[str, float] = {}
    prev = initial
    for y in YEARS:
        s = eq[eq.index.year == y]
        if s.empty:
            out[f"y{y}"] = float("nan")
            continue
        out[f"y{y}"] = float(s.iloc[-1] / prev - 1.0)
        prev = float(s.iloc[-1])
    return out


def window_return(eq: pd.Series, start: str, end: str) -> float:
    s0, s1 = pd.Timestamp(start), pd.Timestamp(end)
    if eq.index[0] > s0 or eq.index[-1] < s1:
        return float("nan")
    a = eq[eq.index <= s0]
    b = eq[eq.index <= s1]
    return float(b.iloc[-1] / a.iloc[-1] - 1.0)


def exit_kind(fill: pd.Series) -> str:
    reason = str(fill.get("reason") or "")
    liq = fill.get("liquidation_reason")
    liq = "" if liq is None or (isinstance(liq, float) and math.isnan(liq)) else str(liq)
    if reason.startswith("HARD_STOP"):
        return "hard_stop"
    if reason.startswith("TRAILING"):
        return "trailing_full"
    if liq:
        return liq
    return "other"


OPEN_AT_END = "open_at_end"


def build_trips(
    fills: pd.DataFrame,
    storage: StorageManager,
    final_values: Optional[Dict[str, float]] = None,
    end_date: Optional[pd.Timestamp] = None,
) -> pd.DataFrame:
    """Round trips (first buy .. full exit). With ``final_values`` (ticker -> KRW value on
    ``end_date``) positions still open are appended, marked to market, as ``open_at_end``."""
    open_trips: Dict[str, Dict] = {}
    trips: List[Dict] = []
    for _, f in fills.iterrows():
        t = f["ticker"]
        if f["side"] == "BUY":
            tr = open_trips.setdefault(
                t,
                {"ticker": t, "open_date": f["date"], "cost": 0.0, "proceeds": 0.0, "n_buys": 0,
                 "n_sells": 0, "seed": f["reason"] == "INITIAL_SEED"},
            )
            tr["cost"] += float(f["amount_krw"])
            tr["n_buys"] += 1
            continue
        tr = open_trips.get(t)
        if tr is None:
            continue
        tr["proceeds"] += float(f["amount_krw"])
        tr["n_sells"] += 1
        if bool(f["position_closed"]):
            tr["close_date"] = f["date"]
            tr["exit_kind"] = exit_kind(f)
            trips.append(open_trips.pop(t))
    if final_values is not None and end_date is not None:
        for t, tr in open_trips.items():
            tr["proceeds"] += float(final_values.get(t, 0.0))
            tr["close_date"] = pd.Timestamp(end_date)
            tr["exit_kind"] = OPEN_AT_END
            trips.append(tr)
    df = pd.DataFrame(trips)
    if df.empty:
        return df
    bars = []
    for _, tr in df.iterrows():
        data = storage.load_data(tr["ticker"])
        if data is None or data.empty:
            bars.append(float("nan"))
            continue
        idx = pd.DatetimeIndex(data.index)
        bars.append(int(idx.searchsorted(tr["close_date"], "right") - idx.searchsorted(tr["open_date"], "left")) - 1)
    df["holding_bars"] = bars
    df["pnl_krw"] = df["proceeds"] - df["cost"]
    df["ret"] = df["pnl_krw"] / df["cost"]
    return df


def trade_metrics(fills: pd.DataFrame, events: pd.DataFrame, trips: pd.DataFrame) -> Dict[str, float]:
    buys = fills[fills["side"] == "BUY"]
    sells = fills[fills["side"] == "SELL"]
    reason = sells["reason"].fillna("").astype(str)
    hard = sells[reason.str.startswith("HARD_STOP")]
    trail = sells[reason.str.startswith("TRAILING")]
    liq_start = events[events["event"] == "liquidation_start"] if len(events) else events
    if len(trips) and "exit_kind" in trips.columns:
        marked = trips
        closed = trips[trips["exit_kind"] != OPEN_AT_END]
    else:
        marked = closed = trips
    n_closed = len(closed)
    m_wins = marked[marked["pnl_krw"] > 0] if len(marked) else marked
    m_losses = marked[marked["pnl_krw"] <= 0] if len(marked) else marked
    m_avg_win = float(m_wins["ret"].mean()) if len(m_wins) else float("nan")
    m_avg_loss = float(m_losses["ret"].mean()) if len(m_losses) else float("nan")
    wins = closed[closed["pnl_krw"] > 0] if n_closed else closed
    losses = closed[closed["pnl_krw"] <= 0] if n_closed else closed
    avg_win = float(wins["ret"].mean()) if len(wins) else float("nan")
    avg_loss = float(losses["ret"].mean()) if len(losses) else float("nan")
    by_kind = closed["exit_kind"].value_counts() if n_closed else pd.Series(dtype=int)
    notional = float(fills["amount_krw"].sum())
    return {
        "n_buy_fills": len(buys),
        "n_buy_fills_ex_seed": int((buys["reason"] != "INITIAL_SEED").sum()),
        "n_sell_fills": len(sells),
        "n_names_bought": int(buys["ticker"].nunique()),
        "n_hard_stop_sells": len(hard),
        "hard_stop_share_of_sells": len(hard) / len(sells) if len(sells) else float("nan"),
        "n_trailing_sells": len(trail),
        "n_trailing_full_exits": int(trail["position_closed"].astype(bool).sum()),
        "n_trend_exit_starts": int((liq_start["reason"] == "trend_exit").sum()) if len(liq_start) else 0,
        "n_force_liq_starts": int((liq_start["reason"] == "force_liquidity").sum()) if len(liq_start) else 0,
        "n_rescues": int((events["event"] == "rescue").sum()) if len(events) else 0,
        "n_closed_positions": n_closed,
        "closed_by_hard_stop": int(by_kind.get("hard_stop", 0)),
        "closed_by_trailing": int(by_kind.get("trailing_full", 0)),
        "closed_by_trend_exit": int(by_kind.get("trend_exit", 0)),
        "closed_by_force_liq": int(by_kind.get("force_liquidity", 0)),
        "hard_stop_share_of_closed": by_kind.get("hard_stop", 0) / n_closed if n_closed else float("nan"),
        "avg_holding_bars": float(closed["holding_bars"].mean()) if n_closed else float("nan"),
        "median_holding_bars": float(closed["holding_bars"].median()) if n_closed else float("nan"),
        "win_rate": len(wins) / n_closed if n_closed else float("nan"),
        "avg_win_ret": avg_win,
        "avg_loss_ret": avg_loss,
        "payoff_ratio": avg_win / abs(avg_loss) if avg_loss and avg_loss < 0 else float("nan"),
        "closed_pnl_krw": float(closed["pnl_krw"].sum()) if n_closed else 0.0,
        "n_open_at_end": len(marked) - n_closed,
        "win_rate_incl_open": len(m_wins) / len(marked) if len(marked) else float("nan"),
        "payoff_ratio_incl_open": m_avg_win / abs(m_avg_loss) if m_avg_loss and m_avg_loss < 0 else float("nan"),
        "avg_holding_bars_incl_open": float(marked["holding_bars"].mean()) if len(marked) else float("nan"),
        "traded_notional_krw": notional,
        "est_cost_krw_10bps": notional * COST_BPS_PER_SIDE / 1e4,
    }


def voo_krw_series(storage: StorageManager, dates: pd.DatetimeIndex) -> pd.Series:
    voo = storage.load_data("VOO")["Close"].astype(float)
    usd = load_fx_for_fms()[0]
    px = voo.reindex(voo.index.union(dates)).ffill().reindex(dates)
    fx = usd.reindex(usd.index.union(dates)).ffill().reindex(dates)
    return px * fx


def run_report(out_dir: Path = OUT_DIR) -> pd.DataFrame:
    storage = StorageManager("data")
    rows: List[Dict] = []
    trip_frames: List[pd.DataFrame] = []
    for period in PERIODS:
        voo_done = False
        for fid, label in FORMULA_LABELS.items():
            rd = out_dir / period / label
            if not (rd / "run_manifest.json").exists():
                continue
            man = json.loads((rd / "run_manifest.json").read_text(encoding="utf-8"))
            hist = pd.read_csv(rd / "history.csv", parse_dates=["date"]).set_index("date")
            fills = pd.read_csv(rd / "fills.csv", parse_dates=["date"])
            events_path = rd / "status_events.csv"
            events = pd.read_csv(events_path, parse_dates=["date"]) if events_path.stat().st_size > 2 else pd.DataFrame(columns=["event", "reason"])
            initial = float(man["initial_capital"])
            eq = hist["equity"]
            hold = pd.read_parquet(rd / "holdings.parquet")
            last = hold[pd.to_datetime(hold["date"]) == eq.index[-1]] if len(hold) else hold
            final_values = dict(zip(last["ticker"], last["invested"])) if len(last) else {}
            trips = build_trips(fills, storage, final_values=final_values, end_date=eq.index[-1])
            if len(trips):
                trip_frames.append(trips.assign(period=period, formula=label))
            row = {
                "period": period,
                "formula": label,
                "formula_id": fid,
                "k": man["k"],
                "start": man["start"],
                "end": man["end"],
                "n_days": len(hist),
                "final_equity_krw": float(eq.iloc[-1]),
                **equity_metrics(eq, initial),
                **{name: window_return(eq, a, b) for name, (a, b) in CRISES.items()},
                **yearly_returns(eq, initial),
                "avg_cash_weight": float((hist["cash"] / hist["equity"]).mean()),
                "avg_positions": float(hist["positions"].mean()),
                "avg_accum_positions": float(hist["n_accum"].mean()),
                **trade_metrics(fills, events, trips),
                "fallback_calls": man.get("fallback_calls"),
            }
            yrs = row["years"]
            row["annual_turnover_x"] = row["traded_notional_krw"] / float(eq.mean()) / yrs if yrs else float("nan")
            row["est_cost_pct_initial"] = row["est_cost_krw_10bps"] / initial
            row["est_total_return_after_cost"] = (float(eq.iloc[-1]) - row["est_cost_krw_10bps"]) / initial - 1.0
            rows.append(row)
            if not voo_done:
                v = voo_krw_series(storage, hist.index)
                v_eq = v / v.iloc[0] * initial
                rows.append(
                    {
                        "period": period,
                        "formula": "VOO_buy_hold_krw",
                        "formula_id": "benchmark",
                        "start": man["start"],
                        "end": man["end"],
                        "n_days": len(hist),
                        "final_equity_krw": float(v_eq.iloc[-1]),
                        **equity_metrics(v_eq, initial),
                        **{name: window_return(v_eq, a, b) for name, (a, b) in CRISES.items()},
                        **yearly_returns(v_eq, initial),
                    }
                )
                voo_done = True
    comp = pd.DataFrame(rows)
    if comp.empty:
        raise SystemExit(f"no run outputs under {out_dir}")
    comp.to_csv(out_dir / "step3b_backtest_comparison.csv", index=False)
    year_cols = [f"y{y}" for y in YEARS]
    comp[["period", "formula", *year_cols]].to_csv(out_dir / "step3b_yearly_returns.csv", index=False)
    if trip_frames:
        pd.concat(trip_frames, ignore_index=True).to_csv(out_dir / "step3b_trips.csv", index=False)
    write_summary_md(comp, out_dir / "step3b_summary.md")
    return comp


def _pct(x) -> str:
    return "" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x * 100:.1f}%"


def _num(x, nd=2) -> str:
    return "" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x:.{nd}f}"


def write_summary_md(comp: pd.DataFrame, path: Path) -> None:
    lines = ["# Step 3B full-portfolio backtest (v1.20.0 engine, cache replay)", ""]
    for period in comp["period"].unique():
        c = comp[comp["period"] == period]
        lines += [f"## {period}: {c['start'].iloc[0]} .. {c['end'].iloc[0]}", ""]
        lines += ["| formula | total | CAGR | MDD | Calmar | Sharpe | Sortino | cash wt | avg pos |",
                  "|---|---|---|---|---|---|---|---|---|"]
        for _, r in c.iterrows():
            lines.append(
                f"| {r['formula']} | {_pct(r['total_return'])} | {_pct(r['cagr'])} | {_pct(r['mdd'])} | "
                f"{_num(r['calmar'])} | {_num(r['sharpe'])} | {_num(r['sortino'])} | "
                f"{_pct(r.get('avg_cash_weight'))} | {_num(r.get('avg_positions'), 1)} |"
            )
        lines += ["", "| formula | " + " | ".join(str(y) for y in YEARS) + " |",
                  "|---|" + "---|" * len(YEARS)]
        for _, r in c.iterrows():
            lines.append(f"| {r['formula']} | " + " | ".join(_pct(r[f'y{y}']) for y in YEARS) + " |")
        lines += ["", "| formula | buys | sells | hard stops (share of sells) | trailing (full) | trend-exit starts | "
                  "closed (hard-stop share) | hold bars avg | win rate | payoff | win/payoff incl. open | "
                  "notional (bn KRW) | est cost 10bps |",
                  "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for _, r in c[c["formula_id"] != "benchmark"].iterrows():
            lines.append(
                f"| {r['formula']} | {int(r['n_buy_fills'])} | {int(r['n_sell_fills'])} | "
                f"{int(r['n_hard_stop_sells'])} ({_pct(r['hard_stop_share_of_sells'])}) | "
                f"{int(r['n_trailing_sells'])} ({int(r['n_trailing_full_exits'])}) | "
                f"{int(r['n_trend_exit_starts'])} | {int(r['n_closed_positions'])} "
                f"({_pct(r['hard_stop_share_of_closed'])}) | "
                f"{_num(r['avg_holding_bars'], 1)} | {_pct(r['win_rate'])} | {_num(r['payoff_ratio'])} | "
                f"{_pct(r['win_rate_incl_open'])} / {_num(r['payoff_ratio_incl_open'])} | "
                f"{r['traded_notional_krw'] / 1e9:.1f} | {_pct(r['est_cost_pct_initial'])} of initial |"
            )
        lines.append("")
    lines += ["Yearly: 2026 is YTD to the end date. Costs are an illustrative 10 bps per side estimate "
              "(the engine models no fees). 2018-2022 overlaps the k-fit / formula-selection window; "
              "2023+ was opened once in Step 3A.", ""]
    path.write_text("\n".join(lines), encoding="utf-8")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default=str(OUT_DIR))
    args = ap.parse_args(argv)
    comp = run_report(Path(args.out))
    with pd.option_context("display.width", 250, "display.max_columns", 30):
        print(comp[["period", "formula", "total_return", "cagr", "mdd", "calmar", "sharpe", "sortino"]])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
