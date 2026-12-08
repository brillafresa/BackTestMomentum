"""Step 4.5: comparison tables from ``run_step45_next_open`` outputs.

Emits Full / IS (Full sliced <= 2022-12-31) / OOS rows, including ``avg_hard_stop_ret``
(fill vs decision Close for gap slippage).

    python -m research.fms_lab.report_step45_next_open
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Dict, List, Tuple

import pandas as pd

from src.data.storage import StorageManager
from research.fms_lab.report_step3b import (
    YEARS,
    build_trips,
    equity_metrics,
    trade_metrics,
    voo_krw_series,
    yearly_returns,
)
from research.fms_lab.run_step45_next_open import EXPERIMENTS, OUT_DIR

IS_END = pd.Timestamp("2022-12-31")
REPORT_PERIODS = ("full", "is", "oos")


def _pct(x) -> str:
    return "" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x * 100:.1f}%"


def _num(x, nd=2) -> str:
    return "" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x:.{nd}f}"


def avg_hard_stop_ret(fills: pd.DataFrame, storage: StorageManager, hard_stop_mode: str) -> float:
    """Mean fill/close - 1 for HARD_STOP sells.

    - ``daily_close`` (same-day): close = fill day's Close (≈ fill price → ~0).
    - ``daily_close_next_open`` / intraday deferred: close = prior session Close
      (decision day); fill = next Open → overnight gap.
    """
    if fills is None or fills.empty:
        return float("nan")
    hs = fills[(fills["side"] == "SELL") & fills["reason"].fillna("").str.contains("HARD_STOP")]
    if hs.empty:
        return float("nan")
    rets = []
    for _, f in hs.iterrows():
        data = storage.load_data(f["ticker"])
        if data is None or data.empty:
            continue
        idx = pd.DatetimeIndex(data.index)
        fill_dt = pd.Timestamp(f["date"])
        if hard_stop_mode == "daily_close":
            loc = idx.searchsorted(fill_dt, side="right") - 1
            if loc < 0:
                continue
            close = float(data["Close"].iloc[loc])
        else:
            # Prior bar before fill date = decision Close for next-open / deferred.
            loc = idx.searchsorted(fill_dt, side="left") - 1
            if loc < 0:
                continue
            close = float(data["Close"].iloc[loc])
        px = float(f["price"])
        if close <= 0:
            continue
        rets.append(px / close - 1.0)
    return float(sum(rets) / len(rets)) if rets else float("nan")


def _load_run(rd: Path) -> Tuple[Dict, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    man = json.loads((rd / "run_manifest.json").read_text(encoding="utf-8"))
    hist = pd.read_csv(rd / "history.csv", parse_dates=["date"]).set_index("date")
    fills = pd.read_csv(rd / "fills.csv", parse_dates=["date"])
    events_path = rd / "status_events.csv"
    events = (
        pd.read_csv(events_path, parse_dates=["date"])
        if events_path.exists() and events_path.stat().st_size > 2
        else pd.DataFrame(columns=["date", "event", "reason"])
    )
    hold = pd.read_parquet(rd / "holdings.parquet")
    hold["date"] = pd.to_datetime(hold["date"])
    return man, hist, fills, events, hold


def _slice_is(
    hist: pd.DataFrame, fills: pd.DataFrame, events: pd.DataFrame, hold: pd.DataFrame
):
    hist_is = hist.loc[hist.index <= IS_END]
    fills_is = fills.loc[fills["date"] <= IS_END].copy()
    events_is = events.loc[events["date"] <= IS_END].copy() if len(events) else events
    hold_is = hold.loc[hold["date"] <= IS_END].copy()
    return hist_is, fills_is, events_is, hold_is


def _row_for(
    *,
    period: str,
    man: Dict,
    hist: pd.DataFrame,
    fills: pd.DataFrame,
    events: pd.DataFrame,
    hold: pd.DataFrame,
    storage: StorageManager,
) -> Dict:
    initial = float(man["initial_capital"])
    eq = hist["equity"]
    last_date = eq.index[-1]
    last = hold[hold["date"] == last_date] if len(hold) else hold
    final_values = dict(zip(last["ticker"], last["invested"])) if len(last) else {}
    trips = build_trips(fills, storage, final_values=final_values, end_date=last_date)
    tm = trade_metrics(fills, events, trips)
    em = equity_metrics(eq, initial)
    yrs = em["years"]
    mode = man.get("hard_stop_mode", "")
    row = {
        "period": period,
        "exp_id": man["exp_id"],
        "formula_id": man["formula_id"],
        "accum_high_krw": man["accum_high_krw"],
        "accum_mid_krw": man["accum_mid_krw"],
        "max_positions": man["max_positions"],
        "hard_stop_mode": mode,
        "force_liq_on_cap": man.get("force_liq_on_cap", True),
        "start": f"{eq.index[0]:%Y-%m-%d}",
        "end": f"{last_date:%Y-%m-%d}",
        "n_days": len(hist),
        "final_equity_krw": float(eq.iloc[-1]),
        **em,
        **yearly_returns(eq, initial),
        "avg_cash_weight": float((hist["cash"] / hist["equity"]).mean()),
        "avg_positions": float(hist["positions"].mean()),
        "avg_accum_positions": float(hist["n_accum"].mean()) if "n_accum" in hist.columns else float("nan"),
        **tm,
        "avg_hard_stop_ret": avg_hard_stop_ret(fills, storage, mode),
        "fallback_calls": man.get("fallback_calls"),
    }
    row["annual_turnover_x"] = (
        row["traded_notional_krw"] / float(eq.mean()) / yrs if yrs else float("nan")
    )
    row["est_cost_pct_initial"] = row["est_cost_krw_10bps"] / initial
    row["est_total_return_after_cost"] = (
        float(eq.iloc[-1]) - row["est_cost_krw_10bps"]
    ) / initial - 1.0
    return row


def _voo_row(period: str, hist: pd.DataFrame, initial: float, storage: StorageManager) -> Dict:
    v = voo_krw_series(storage, hist.index)
    v_eq = v / v.iloc[0] * initial
    return {
        "period": period,
        "exp_id": "VOO_buy_hold_krw",
        "formula_id": "benchmark",
        "start": f"{hist.index[0]:%Y-%m-%d}",
        "end": f"{hist.index[-1]:%Y-%m-%d}",
        "n_days": len(hist),
        "final_equity_krw": float(v_eq.iloc[-1]),
        **equity_metrics(v_eq, initial),
        **yearly_returns(v_eq, initial),
    }


def run_report(out_dir: Path = OUT_DIR) -> pd.DataFrame:
    storage = StorageManager("data")
    rows: List[Dict] = []
    voo_done = {p: False for p in REPORT_PERIODS}
    for exp in EXPERIMENTS:
        eid = exp["id"]
        full_dir = out_dir / "full" / eid
        oos_dir = out_dir / "oos" / eid
        if not (full_dir / "run_manifest.json").exists():
            continue
        man_f, hist_f, fills_f, events_f, hold_f = _load_run(full_dir)
        rows.append(
            _row_for(
                period="full",
                man=man_f,
                hist=hist_f,
                fills=fills_f,
                events=events_f,
                hold=hold_f,
                storage=storage,
            )
        )
        if not voo_done["full"]:
            rows.append(_voo_row("full", hist_f, float(man_f["initial_capital"]), storage))
            voo_done["full"] = True

        hist_is, fills_is, events_is, hold_is = _slice_is(hist_f, fills_f, events_f, hold_f)
        if len(hist_is):
            man_is = dict(man_f)
            rows.append(
                _row_for(
                    period="is",
                    man=man_is,
                    hist=hist_is,
                    fills=fills_is,
                    events=events_is,
                    hold=hold_is,
                    storage=storage,
                )
            )
            if not voo_done["is"]:
                rows.append(_voo_row("is", hist_is, float(man_f["initial_capital"]), storage))
                voo_done["is"] = True

        if (oos_dir / "run_manifest.json").exists():
            man_o, hist_o, fills_o, events_o, hold_o = _load_run(oos_dir)
            rows.append(
                _row_for(
                    period="oos",
                    man=man_o,
                    hist=hist_o,
                    fills=fills_o,
                    events=events_o,
                    hold=hold_o,
                    storage=storage,
                )
            )
            if not voo_done["oos"]:
                rows.append(_voo_row("oos", hist_o, float(man_o["initial_capital"]), storage))
                voo_done["oos"] = True

    comp = pd.DataFrame(rows)
    if comp.empty:
        raise SystemExit(f"no run outputs under {out_dir}")
    out_dir.mkdir(parents=True, exist_ok=True)
    comp.to_csv(out_dir / "step45_comparison.csv", index=False)
    year_cols = [f"y{y}" for y in YEARS]
    keep = ["period", "exp_id", *year_cols]
    comp[[c for c in keep if c in comp.columns]].to_csv(
        out_dir / "step45_yearly_returns.csv", index=False
    )
    write_summary_md(comp, out_dir / "step45_summary.md")
    return comp


def write_summary_md(comp: pd.DataFrame, path: Path) -> None:
    lines = [
        "# Step 4.5 next-open hard stop + force_liq_on_cap (cache replay)",
        "",
        "IS = Full path sliced `date <= 2022-12-31`. OOS = fresh start from 2023-01-02.",
        "`avg_hard_stop_ret` = mean(fill / decision Close − 1) on HARD_STOP sells (overnight gap for next-open).",
        "",
    ]
    order = [p for p in REPORT_PERIODS if p in set(comp["period"])]
    for period in order:
        c = comp[comp["period"] == period]
        lines += [
            f"## {period}: {c['start'].iloc[0]} .. {c['end'].iloc[0]}",
            "",
            "| exp | total | CAGR | MDD | Calmar | Sharpe | cash wt | avg pos | force_liq | HS% sells | avg HS ret |",
            "|---|---|---|---|---|---|---|---|---|---|---|",
        ]
        for _, r in c.iterrows():
            lines.append(
                f"| {r['exp_id']} | {_pct(r['total_return'])} | {_pct(r['cagr'])} | {_pct(r['mdd'])} | "
                f"{_num(r['calmar'])} | {_num(r['sharpe'])} | "
                f"{_pct(r.get('avg_cash_weight'))} | {_num(r.get('avg_positions'), 1)} | "
                f"{_num(r.get('n_force_liq_starts'), 0)} | {_pct(r.get('hard_stop_share_of_sells'))} | "
                f"{_pct(r.get('avg_hard_stop_ret'))} |"
            )
        lines += [
            "",
            "| exp | " + " | ".join(str(y) for y in YEARS) + " |",
            "|---|" + "---|" * len(YEARS),
        ]
        for _, r in c.iterrows():
            lines.append(
                f"| {r['exp_id']} | " + " | ".join(_pct(r.get(f"y{y}")) for y in YEARS) + " |"
            )
        lines.append("")
    lines += [
        "Compare to Step 4 E3a/E3b (`daily_close` same-day fill). "
        "N4/N5 set `force_liq_on_cap=False` (slot-full no longer force-liquidates).",
        "",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default=str(OUT_DIR))
    args = ap.parse_args(argv)
    comp = run_report(Path(args.out))
    cols = [
        "period",
        "exp_id",
        "total_return",
        "cagr",
        "mdd",
        "calmar",
        "sharpe",
        "avg_cash_weight",
        "avg_positions",
        "n_force_liq_starts",
        "hard_stop_share_of_sells",
        "avg_hard_stop_ret",
    ]
    with pd.option_context("display.width", 240, "display.max_columns", 20):
        print(comp[[c for c in cols if c in comp.columns]])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
