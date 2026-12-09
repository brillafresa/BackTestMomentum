"""Cold quantitative Final Gate report generator (v125_prod vs v113_patched + Benchmarks).

Usage:
    python -m research.final_gate.report_final_gate

Reads artifacts from ``logs/final_gate_v113_vs_v125/runs/`` and local benchmark
Parquets (``VOO``, ``QQQ``, ``102110.KS``) + ``fx_series.parquet``, and writes:
  - ``logs/final_gate_v113_vs_v125/reports/summary.md``
  - ``logs/final_gate_v113_vs_v125/reports/summary.csv``
  - ``logs/final_gate_v113_vs_v125/reports/summary.json``
  - ``logs/final_gate_v113_vs_v125/reports/yearly_returns.csv``
  - ``logs/final_gate_v113_vs_v125/reports/monthly_2026.csv``
  - ``logs/final_gate_v113_vs_v125/reports/cost_sensitivity.csv``
"""

from __future__ import annotations

import argparse
from collections import deque
import json
from pathlib import Path
from typing import Any, Deque, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from src.logic.currency import fx_rate_to_krw
from src.logic.initial_snapshot import load_snapshot_file

DEFAULT_OUT_ROOT = Path("logs/final_gate_v113_vs_v125")
DEFAULT_DATA_DIR = Path("data")
COST_RATES_ONEWAY: Tuple[float, ...] = (0.0, 0.001, 0.002, 0.003)
TEST_ORDER: Tuple[str, ...] = ("full", "ytd2026_clean", "ytd2026_snapshot")
STRATEGY_ORDER: Tuple[str, ...] = ("v125_prod", "v113_patched")
BENCHMARK_ORDER: Tuple[str, ...] = ("VOO_KRW", "VOO_USD", "QQQ_KRW", "TIGER200_KRW")


def _years_span(dates: pd.DatetimeIndex) -> float:
    if len(dates) < 2:
        return 1.0 / 252.0
    days = (dates[-1] - dates[0]).days
    return max(days / 365.25, 1.0 / 252.0)


def _mdd_stats(eq: pd.Series) -> Dict[str, Any]:
    if eq.empty:
        return {
            "mdd_pct": 0.0,
            "mdd_peak_date": None,
            "mdd_trough_date": None,
            "mdd_recovery_date": None,
        }
    peak = eq.cummax()
    dd = (eq / peak) - 1.0
    trough_dt = dd.idxmin()
    mdd = float(dd.loc[trough_dt]) * 100.0
    peak_dt = eq.loc[:trough_dt].idxmax()
    peak_val = float(eq.loc[peak_dt])
    after = eq.loc[trough_dt:]
    rec = after[after >= peak_val]
    rec_dt = str(rec.index[0].date()) if len(rec) > 0 else "UNRECOVERED"
    return {
        "mdd_pct": mdd,
        "mdd_peak_date": str(peak_dt.date()),
        "mdd_trough_date": str(trough_dt.date()),
        "mdd_recovery_date": rec_dt,
    }


def _curve_metrics(eq: pd.Series, initial_capital: float) -> Dict[str, Any]:
    dates = pd.DatetimeIndex(eq.index)
    years = _years_span(dates)
    final_eq = float(eq.iloc[-1])
    tot_ret = ((final_eq / initial_capital) - 1.0) * 100.0
    cagr = (((final_eq / initial_capital) ** (1.0 / years)) - 1.0) * 100.0 if final_eq > 0 else -100.0

    # Daily return series anchored on initial_capital before first bar if different
    rets = eq.pct_change().dropna()
    vol_ann = float(rets.std(ddof=1) * np.sqrt(252)) * 100.0 if len(rets) > 1 else 0.0
    sharpe = (
        float((rets.mean() / rets.std(ddof=1)) * np.sqrt(252))
        if len(rets) > 1 and rets.std(ddof=1) > 0
        else 0.0
    )
    down = np.minimum(rets.to_numpy(dtype=float), 0.0)
    down_rms = float(np.sqrt(np.mean(down * down))) if len(down) > 0 else 0.0
    sortino = (
        float((rets.mean() / down_rms) * np.sqrt(252))
        if len(rets) > 1 and down_rms > 0
        else 0.0
    )

    mdd_info = _mdd_stats(eq)
    mdd_pct = mdd_info["mdd_pct"]
    calmar = (cagr / abs(mdd_pct)) if mdd_pct < 0 else float("nan")

    return {
        "years": round(years, 4),
        "total_return_pct": tot_ret,
        "cagr_pct": cagr,
        "vol_ann_pct": vol_ann,
        "sharpe": sharpe,
        "sortino": sortino,
        "calmar": calmar,
        **mdd_info,
    }


def _period_returns(
    eq: pd.Series, initial_capital: float, freq: str
) -> Dict[str, float]:
    """Calendar year ('YE') or month ('ME') returns (%)."""
    if eq.empty:
        return {}
    grouped = eq.resample(freq).last().dropna()
    out: Dict[str, float] = {}
    prev = float(initial_capital)
    for dt, val in grouped.items():
        key = dt.strftime("%Y") if freq == "YE" else dt.strftime("%Y-%m")
        out[key] = ((float(val) / prev) - 1.0) * 100.0 if prev > 0 else 0.0
        prev = float(val)
    return out


def _fifo_roundtrip_stats(
    fills_df: pd.DataFrame,
    snapshot_path: Optional[str],
    fx_usd: Optional[pd.Series],
    fx_jpy: Optional[pd.Series],
    fx_hkd: Optional[pd.Series],
) -> Dict[str, Any]:
    """Compute FIFO closed round-trip win rate and Profit Factor in KRW."""
    lots: Dict[str, Deque[List[float]]] = {}  # ticker -> deque of [shares, unit_cost_krw]
    open_pnl: Dict[str, float] = {}

    if snapshot_path:
        snap = load_snapshot_file(snapshot_path)
        for h in snap.holdings:
            fx = fx_rate_to_krw(h.ticker, snap.asof, fx_usd, fx_jpy, fx_hkd)
            lots.setdefault(h.ticker, deque()).append(
                [float(h.shares), float(h.avg_price) * float(fx)]
            )
            open_pnl[h.ticker] = 0.0

    closed_pnls: List[float] = []
    sell_lot_pnls: List[float] = []

    if not fills_df.empty:
        ordered = fills_df.sort_values("date", kind="mergesort")
        for row in ordered.itertuples(index=False):
            t = str(row.ticker)
            side = str(row.side).upper()
            qty = float(row.quantity)
            amt_krw = float(row.amount_krw)
            if qty <= 0:
                continue
            if side == "BUY":
                lots.setdefault(t, deque()).append([qty, amt_krw / qty])
                open_pnl.setdefault(t, 0.0)
            elif side == "SELL":
                q = lots.setdefault(t, deque())
                rem = qty
                cost_krw = 0.0
                while rem > 1e-9 and q:
                    lot = q[0]
                    take = min(rem, lot[0])
                    cost_krw += take * lot[1]
                    lot[0] -= take
                    rem -= take
                    if lot[0] <= 1e-9:
                        q.popleft()
                pnl = amt_krw - cost_krw
                sell_lot_pnls.append(pnl)
                open_pnl[t] = open_pnl.get(t, 0.0) + pnl
                if not q or bool(getattr(row, "position_closed", False)):
                    closed_pnls.append(open_pnl.pop(t, 0.0))
                    q.clear()

    def _summarize(pnls: List[float]) -> Dict[str, Any]:
        n = len(pnls)
        if n == 0:
            return {
                "count": 0,
                "win_rate_pct": 0.0,
                "profit_factor": 0.0,
                "avg_win_krw": 0.0,
                "avg_loss_krw": 0.0,
                "payoff_ratio": 0.0,
                "net_realized_krw": 0.0,
            }
        wins = [x for x in pnls if x > 0]
        losses = [x for x in pnls if x <= 0]
        gross_profit = float(sum(wins))
        gross_loss = float(abs(sum(losses)))
        pf = (gross_profit / gross_loss) if gross_loss > 0 else float("inf")
        avg_w = float(np.mean(wins)) if wins else 0.0
        avg_l = float(abs(np.mean(losses))) if losses else 0.0
        payoff = (avg_w / avg_l) if avg_l > 0 else float("inf")
        return {
            "count": n,
            "win_rate_pct": (len(wins) / n) * 100.0,
            "profit_factor": pf,
            "avg_win_krw": avg_w,
            "avg_loss_krw": avg_l,
            "payoff_ratio": payoff,
            "net_realized_krw": float(sum(pnls)),
        }

    rt = _summarize(closed_pnls)
    sl = _summarize(sell_lot_pnls)
    return {
        "roundtrip_count": rt["count"],
        "roundtrip_win_rate_pct": rt["win_rate_pct"],
        "roundtrip_profit_factor": rt["profit_factor"],
        "roundtrip_payoff_ratio": rt["payoff_ratio"],
        "roundtrip_net_realized_krw": rt["net_realized_krw"],
        "sell_fill_win_rate_pct": sl["win_rate_pct"],
        "sell_fill_profit_factor": sl["profit_factor"],
        "open_positions_at_end": sum(1 for q in lots.values() if q),
    }


def _load_benchmarks(
    dates: pd.DatetimeIndex,
    data_dir: Path,
    fx_usd: pd.Series,
) -> Dict[str, pd.Series]:
    """Return benchmark price indices aligned as-of ``dates`` (Adj Close TR)."""

    def _px(sym: str) -> pd.Series:
        df = pd.read_parquet(data_dir / f"{sym}.parquet")
        col = "Adj Close" if "Adj Close" in df.columns else "Close"
        s = df[col].astype(float).copy()
        s.index = pd.to_datetime(s.index).normalize()
        s = s[~s.index.duplicated(keep="last")].sort_index()
        idx = s.index.union(dates)
        return s.reindex(idx).ffill().bfill().reindex(dates)

    fx_idx = fx_usd.index.union(dates)
    usd = fx_usd.reindex(fx_idx).ffill().bfill().reindex(dates)

    voo_usd = _px("VOO")
    qqq_usd = _px("QQQ")
    tiger = _px("102110.KS")
    return {
        "VOO_KRW": voo_usd * usd,
        "VOO_USD": voo_usd,
        "QQQ_KRW": qqq_usd * usd,
        "TIGER200_KRW": tiger,
    }


def _relative_stats(
    port_eq: pd.Series,
    bench_eq: pd.Series,
    port_init: float,
    bench_init: float,
) -> Dict[str, Any]:
    """Active CAGR, OLS Alpha/Beta, IR, Monthly Up/Down Capture, 1Y/3Y Rolling Win%."""
    p_m = _curve_metrics(port_eq, port_init)
    b_m = _curve_metrics(bench_eq, bench_init)

    rp = port_eq.pct_change().dropna()
    rb = bench_eq.pct_change().dropna()
    common = rp.index.intersection(rb.index)
    rp = rp.reindex(common)
    rb = rb.reindex(common)

    diff = rp - rb
    te = float(diff.std(ddof=1) * np.sqrt(252)) if len(diff) > 1 else 0.0
    ir = float((diff.mean() * 252) / te) if te > 0 else 0.0

    var_b = float(rb.var(ddof=1)) if len(rb) > 1 else 0.0
    cov_pb = float(np.cov(rp, rb, ddof=1)[0, 1]) if len(rb) > 1 else 0.0
    beta = (cov_pb / var_b) if var_b > 0 else 0.0
    alpha_ann = float((rp.mean() - beta * rb.mean()) * 252.0 * 100.0) if len(rb) > 1 else 0.0

    # Monthly Up/Down Capture
    pm = port_eq.resample("ME").last().pct_change().dropna()
    bm = bench_eq.resample("ME").last().pct_change().dropna()
    cm = pm.index.intersection(bm.index)
    pm, bm = pm.reindex(cm), bm.reindex(cm)
    up_mask = bm > 0
    dn_mask = bm < 0
    up_cap = (
        float((pm[up_mask].mean() / bm[up_mask].mean()) * 100.0)
        if up_mask.any() and bm[up_mask].mean() != 0
        else float("nan")
    )
    dn_cap = (
        float((pm[dn_mask].mean() / bm[dn_mask].mean()) * 100.0)
        if dn_mask.any() and bm[dn_mask].mean() != 0
        else float("nan")
    )

    # 1Y (252d) & 3Y (756d) Rolling Outperformance Win Rate
    def _roll_win(window: int) -> Optional[float]:
        if len(port_eq) <= window:
            return None
        pr = (port_eq / port_eq.shift(window) - 1.0).dropna()
        br = (bench_eq / bench_eq.shift(window) - 1.0).dropna()
        idx = pr.index.intersection(br.index)
        if len(idx) == 0:
            return None
        return float((pr.reindex(idx) > br.reindex(idx)).mean() * 100.0)

    return {
        "bench_total_return_pct": b_m["total_return_pct"],
        "bench_cagr_pct": b_m["cagr_pct"],
        "bench_mdd_pct": b_m["mdd_pct"],
        "bench_sharpe": b_m["sharpe"],
        "active_total_return_pct": p_m["total_return_pct"] - b_m["total_return_pct"],
        "active_cagr_pct": p_m["cagr_pct"] - b_m["cagr_pct"],
        "alpha_ann_pct": alpha_ann,
        "beta": beta,
        "info_ratio": ir,
        "up_capture_pct": up_cap,
        "down_capture_pct": dn_cap,
        "rolling_1y_win_pct": _roll_win(252),
        "rolling_3y_win_pct": _roll_win(756),
    }


def _apply_cost_drag(
    eq: pd.Series,
    initial_capital: float,
    fills_df: pd.DataFrame,
    oneway_rate: float,
) -> Tuple[pd.Series, float]:
    """Compound net equity after deducting ``oneway_rate * daily_traded_notional``."""
    if oneway_rate <= 0.0 or fills_df.empty:
        return eq.copy(), 0.0
    daily_notional = fills_df.groupby("date")["amount_krw"].sum()
    gross_vals = eq.to_numpy(dtype=float)
    dates = pd.DatetimeIndex(eq.index)
    net = np.empty_like(gross_vals)
    prev_gross = float(initial_capital)
    prev_net = float(initial_capital)
    total_cost = 0.0
    for i, dt in enumerate(dates):
        g = gross_vals[i]
        r_gross = (g / prev_gross) - 1.0 if prev_gross > 0 else 0.0
        notional = float(daily_notional.get(dt, 0.0))
        cost_frac = (oneway_rate * notional) / prev_gross if prev_gross > 0 else 0.0
        total_cost += oneway_rate * notional
        prev_net = max(0.0, prev_net * (1.0 + r_gross - cost_frac))
        net[i] = prev_net
        prev_gross = g
    return pd.Series(net, index=dates), total_cost


def _invested_only_curve(eq_df: pd.DataFrame, initial_capital: float) -> Dict[str, Any]:
    """Estimate implied return on invested capital only (excluding 0%-yield cash drag)."""
    dates = pd.DatetimeIndex(eq_df["date"])
    eq = eq_df["equity"].to_numpy(dtype=float)
    cash = eq_df["cash"].to_numpy(dtype=float)
    inv_w = np.where(eq > 0, (eq - cash) / eq, 0.0)
    idx_val = 1.0
    series = [1.0]
    active_days = 0
    for i in range(1, len(eq)):
        r_p = (eq[i] / eq[i - 1]) - 1.0 if eq[i - 1] > 0 else 0.0
        w_prev = inv_w[i - 1]
        if w_prev >= 0.05:
            r_inv = max(-0.95, r_p / w_prev)
            active_days += 1
        else:
            r_inv = 0.0
        idx_val *= 1.0 + r_inv
        series.append(idx_val)
    s = pd.Series(series, index=dates) * initial_capital
    m = _curve_metrics(s, initial_capital)
    return {
        "invested_total_return_pct": m["total_return_pct"],
        "invested_cagr_pct": m["cagr_pct"],
        "invested_mdd_pct": m["mdd_pct"],
        "invested_sharpe": m["sharpe"],
        "invested_active_days": active_days,
    }


def _voo_cash_blend_curve(
    voo_krw: pd.Series, avg_cash_weight: float, initial_capital: float
) -> pd.Series:
    """Blended VOO_KRW + 0%-yield Cash matching strategy average cash weight."""
    w_voo = max(0.0, min(1.0, 1.0 - avg_cash_weight))
    r_voo = voo_krw.pct_change().fillna(0.0)
    r_mix = w_voo * r_voo
    return (1.0 + r_mix).cumprod() * initial_capital


def _fmt(val: Optional[float], spec: str = ".2f", suffix: str = "") -> str:
    if val is None or (isinstance(val, float) and (np.isnan(val) or np.isinf(val))):
        return "N/A"
    return f"{val:{spec}}{suffix}"


def generate_report(out_root: Path, data_dir: Path) -> Dict[str, Any]:
    runs_dir = out_root / "runs"
    reports_dir = out_root / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)

    fx_df = pd.read_parquet(out_root / "fx_series.parquet")
    fx_df.index = pd.to_datetime(fx_df.index).normalize()
    fx_usd = fx_df["USDKRW"].dropna()
    fx_jpy = fx_df["JPYKRW"].dropna() if "JPYKRW" in fx_df.columns else None
    fx_hkd = fx_df["HKDKRW"].dropna() if "HKDKRW" in fx_df.columns else None

    summary_rows: List[Dict[str, Any]] = []
    yearly_rows: List[Dict[str, Any]] = []
    monthly_2026_rows: List[Dict[str, Any]] = []
    cost_rows: List[Dict[str, Any]] = []
    full_payload: Dict[str, Any] = {"tests": {}}

    for test_id in TEST_ORDER:
        test_block: Dict[str, Any] = {"strategies": {}, "benchmarks": {}}
        bench_cache: Optional[Dict[str, pd.Series]] = None
        bench_dates: Optional[pd.DatetimeIndex] = None

        for strategy_id in STRATEGY_ORDER:
            rdir = runs_dir / f"{test_id}__{strategy_id}"
            meta = json.loads((rdir / "run_meta.json").read_text(encoding="utf-8"))
            eq_df = pd.read_parquet(rdir / "equity_curve.parquet")
            fills_df = pd.read_parquet(rdir / "fills.parquet")
            ev_df = pd.read_parquet(rdir / "status_events.parquet")

            eq_df["date"] = pd.to_datetime(eq_df["date"]).dt.normalize()
            eq = eq_df.set_index("date")["equity"].astype(float)
            init_cap = float(meta["initial_capital"])

            if bench_cache is None:
                bench_dates = pd.DatetimeIndex(eq.index)
                bench_cache = _load_benchmarks(bench_dates, data_dir, fx_usd)
                for bname, bser in bench_cache.items():
                    b_eq = (bser / float(bser.iloc[0])) * init_cap
                    bm = _curve_metrics(b_eq, init_cap)
                    test_block["benchmarks"][bname] = {
                        **bm,
                        "yearly": _period_returns(b_eq, init_cap, "YE"),
                        "monthly_2026": {
                            k: v
                            for k, v in _period_returns(b_eq, init_cap, "ME").items()
                            if k.startswith("2026-")
                        },
                    }

            m = _curve_metrics(eq, init_cap)
            avg_cash_w = float(eq_df["cash_pct"].mean())
            med_cash_w = float(eq_df["cash_pct"].median())
            max_cash_w = float(eq_df["cash_pct"].max())
            avg_eq = float(eq.mean())

            buys = fills_df[fills_df["side"] == "BUY"] if len(fills_df) else fills_df
            sells = fills_df[fills_df["side"] == "SELL"] if len(fills_df) else fills_df
            buy_notional = float(buys["amount_krw"].sum()) if len(buys) else 0.0
            sell_notional = float(sells["amount_krw"].sum()) if len(sells) else 0.0
            total_notional = buy_notional + sell_notional
            ann_turnover_1w = (
                ((total_notional / 2.0) / avg_eq / m["years"]) if avg_eq > 0 else 0.0
            )
            ann_turnover_2w = (total_notional / avg_eq / m["years"]) if avg_eq > 0 else 0.0

            n_hs = (
                int(sells["reason"].fillna("").str.contains("HARD_STOP").sum())
                if len(sells)
                else 0
            )
            n_ts = (
                int(sells["reason"].fillna("").str.contains("TRAILING_STOP").sum())
                if len(sells)
                else 0
            )
            n_sell_trend = (
                int(
                    (
                        (ev_df["event"] == "liquidation_start")
                        & (ev_df["reason"] == "trend_exit")
                    ).sum()
                )
                if len(ev_df)
                else 0
            )
            n_sell_force = (
                int(
                    (
                        (ev_df["event"] == "liquidation_start")
                        & (ev_df["reason"] == "force_liquidity")
                    ).sum()
                )
                if len(ev_df)
                else 0
            )
            n_readmit = int((ev_df["event"] == "readmit").sum()) if len(ev_df) else 0
            n_rescue = int((ev_df["event"] == "rescue").sum()) if len(ev_df) else 0

            fifo = _fifo_roundtrip_stats(
                fills_df, meta.get("initial_snapshot_path"), fx_usd, fx_jpy, fx_hkd
            )
            inv_stats = _invested_only_curve(eq_df, init_cap)

            # Relative stats vs 4 benchmarks + VOO+Cash blend
            voo_blend = _voo_cash_blend_curve(bench_cache["VOO_KRW"], avg_cash_w, init_cap)
            rel_all: Dict[str, Any] = {}
            for bname, bser in bench_cache.items():
                b_eq = (bser / float(bser.iloc[0])) * init_cap
                rel_all[bname] = _relative_stats(eq, b_eq, init_cap, init_cap)
            rel_all["VOO_KRW_PLUS_CASH"] = _relative_stats(
                eq, voo_blend, init_cap, init_cap
            )

            # Cost sensitivity (0.00%, 0.10%, 0.20%, 0.30% one-way)
            cost_block: Dict[str, Any] = {}
            for c in COST_RATES_ONEWAY:
                net_eq, gross_cost_krw = _apply_cost_drag(eq, init_cap, fills_df, c)
                nm = _curve_metrics(net_eq, init_cap)
                beat_flags = {}
                for bname in ("VOO_KRW", "QQQ_KRW", "TIGER200_KRW"):
                    b_cagr = test_block["benchmarks"][bname]["cagr_pct"]
                    beat_flags[f"beat_{bname}"] = nm["cagr_pct"] > b_cagr
                blend_cagr = rel_all["VOO_KRW_PLUS_CASH"]["bench_cagr_pct"]
                beat_flags["beat_VOO_KRW_PLUS_CASH"] = nm["cagr_pct"] > blend_cagr

                key = f"{c * 100:.2f}pct"
                cost_entry = {
                    "test_id": test_id,
                    "strategy_id": strategy_id,
                    "oneway_cost_pct": c * 100.0,
                    "net_total_return_pct": nm["total_return_pct"],
                    "net_cagr_pct": nm["cagr_pct"],
                    "net_mdd_pct": nm["mdd_pct"],
                    "net_sharpe": nm["sharpe"],
                    "gross_cost_krw": gross_cost_krw,
                    "active_cagr_vs_VOO_KRW": nm["cagr_pct"]
                    - test_block["benchmarks"]["VOO_KRW"]["cagr_pct"],
                    "active_cagr_vs_VOO_PLUS_CASH": nm["cagr_pct"] - blend_cagr,
                    "active_cagr_vs_QQQ_KRW": nm["cagr_pct"]
                    - test_block["benchmarks"]["QQQ_KRW"]["cagr_pct"],
                    "active_cagr_vs_TIGER200_KRW": nm["cagr_pct"]
                    - test_block["benchmarks"]["TIGER200_KRW"]["cagr_pct"],
                    **beat_flags,
                }
                cost_block[key] = cost_entry
                cost_rows.append(cost_entry)

            yearly = _period_returns(eq, init_cap, "YE")
            monthly_2026 = {
                k: v
                for k, v in _period_returns(eq, init_cap, "ME").items()
                if k.startswith("2026-")
            }

            if test_id == "full":
                for yr, ret in yearly.items():
                    yearly_rows.append(
                        {"year": yr, "entity": strategy_id, "return_pct": ret}
                    )
            for mo, ret in monthly_2026.items():
                monthly_2026_rows.append(
                    {
                        "test_id": test_id,
                        "month": mo,
                        "entity": strategy_id,
                        "return_pct": ret,
                    }
                )

            row = {
                "test_id": test_id,
                "strategy_id": strategy_id,
                "initial_capital": init_cap,
                "final_equity": float(eq.iloc[-1]),
                "n_days": len(eq),
                **m,
                "avg_cash_pct": avg_cash_w * 100.0,
                "median_cash_pct": med_cash_w * 100.0,
                "max_cash_pct": max_cash_w * 100.0,
                "avg_holdings": float(eq_df["n_holdings"].mean()),
                "avg_in_slots": float(eq_df["n_in"].mean()),
                "avg_out_selling": float(eq_df["n_out_selling"].mean()),
                "annualized_turnover_oneway": ann_turnover_1w,
                "annualized_turnover_twoway": ann_turnover_2w,
                "total_traded_notional_krw": total_notional,
                "n_buys": int(len(buys)),
                "n_sells": int(len(sells)),
                "n_hard_stops": n_hs,
                "n_trailing_stops": n_ts,
                "n_sell_trend": n_sell_trend,
                "n_sell_force": n_sell_force,
                "n_readmit": n_readmit,
                "n_rescue": n_rescue,
                **fifo,
                **inv_stats,
                "active_cagr_vs_VOO_KRW": rel_all["VOO_KRW"]["active_cagr_pct"],
                "active_cagr_vs_VOO_PLUS_CASH": rel_all["VOO_KRW_PLUS_CASH"]["active_cagr_pct"],
                "active_cagr_vs_QQQ_KRW": rel_all["QQQ_KRW"]["active_cagr_pct"],
                "active_cagr_vs_TIGER200_KRW": rel_all["TIGER200_KRW"]["active_cagr_pct"],
                "ir_vs_VOO_KRW": rel_all["VOO_KRW"]["info_ratio"],
                "alpha_vs_VOO_KRW": rel_all["VOO_KRW"]["alpha_ann_pct"],
                "beta_vs_VOO_KRW": rel_all["VOO_KRW"]["beta"],
                "up_capture_vs_VOO_KRW": rel_all["VOO_KRW"]["up_capture_pct"],
                "down_capture_vs_VOO_KRW": rel_all["VOO_KRW"]["down_capture_pct"],
                "roll1y_win_vs_VOO_KRW": rel_all["VOO_KRW"]["rolling_1y_win_pct"],
                "roll3y_win_vs_VOO_KRW": rel_all["VOO_KRW"]["rolling_3y_win_pct"],
                "net_cagr_10bps": cost_block["0.10pct"]["net_cagr_pct"],
                "net_cagr_20bps": cost_block["0.20pct"]["net_cagr_pct"],
                "net_cagr_30bps": cost_block["0.30pct"]["net_cagr_pct"],
            }
            summary_rows.append(row)
            test_block["strategies"][strategy_id] = {
                "summary": row,
                "yearly": yearly,
                "monthly_2026": monthly_2026,
                "relative": rel_all,
                "cost_sensitivity": cost_block,
            }

        # Add benchmark rows to yearly & monthly_2026 CSVs
        if test_id == "full":
            for bname in BENCHMARK_ORDER:
                for yr, ret in test_block["benchmarks"][bname]["yearly"].items():
                    yearly_rows.append({"year": yr, "entity": bname, "return_pct": ret})
        for bname in BENCHMARK_ORDER:
            for mo, ret in test_block["benchmarks"][bname]["monthly_2026"].items():
                monthly_2026_rows.append(
                    {"test_id": test_id, "month": mo, "entity": bname, "return_pct": ret}
                )

        full_payload["tests"][test_id] = test_block

    pd.DataFrame(summary_rows).to_csv(reports_dir / "summary.csv", index=False)
    pd.DataFrame(yearly_rows).to_csv(reports_dir / "yearly_returns.csv", index=False)
    pd.DataFrame(monthly_2026_rows).to_csv(reports_dir / "monthly_2026.csv", index=False)
    pd.DataFrame(cost_rows).to_csv(reports_dir / "cost_sensitivity.csv", index=False)
    (reports_dir / "summary.json").write_text(
        json.dumps(full_payload, indent=2, ensure_ascii=False, default=str),
        encoding="utf-8",
    )

    md = _render_markdown(full_payload)
    (reports_dir / "summary.md").write_text(md, encoding="utf-8")
    return full_payload


def _render_markdown(payload: Dict[str, Any]) -> str:
    lines: List[str] = []
    lines.append("# Final Gate Verification Report: Forward-Patched v1.13.16 vs Production v1.25.0")
    lines.append("")
    lines.append(
        "- **Baseline (`v113_patched`)**: v1.13.16 (`5300870`) strategy verbatim (`#11-#21`: `-999` overwrite, `GATE_VOL_CAP 0.45`, cohort `300k/200k`, `EMA20+5d SMA20` exit, `max_positions=100`, intraday-low hard stop, Top-50 `EMA50` rescue) + forward-ported defect/infra/universe fixes (`#1-#10`)."
    )
    lines.append(
        "- **Candidate (`v125_prod`)**: Production `v1.25.0` (`0cf2b39`) untouched (`900k/600k`, `max_positions=25`, `force_liq_on_cap=True`, `daily_close_next_open` hard stop, `unify_out_no_rescue=True`, `GATE_NONE`)."
    )
    lines.append(
        "- **Data & Benchmarks**: Shared repaired `data/` + `cache_pure` (`universe_prod`); benchmarks use `Adj Close` (Total Return) + identical `USDKRW` series."
    )
    lines.append("")

    # === TOP-LEVEL VERDICT TABLES (Q1 & Q2) ===
    lines.append("## Executive Verdict Summary")
    lines.append("")
    lines.append("### Question 1 Verdict: Is `v1.25.0` Superior to Forward-Patched `v1.13.16`?")
    lines.append("")
    lines.append(
        "| Test | Metric | `v113_patched` | `v125_prod` | Delta (`v125 - v113`) | Winner |"
    )
    lines.append("| :--- | :--- | ---: | ---: | ---: | :---: |")
    for tid in TEST_ORDER:
        t = payload["tests"][tid]
        s1 = t["strategies"]["v113_patched"]["summary"]
        s2 = t["strategies"]["v125_prod"]["summary"]
        pairs = [
            ("Total Return", "total_return_pct", "%", True),
            ("CAGR", "cagr_pct", "%", True),
            ("MDD", "mdd_pct", "%", True),  # less negative is higher
            ("Calmar", "calmar", "", True),
            ("Sharpe", "sharpe", "", True),
            ("Sortino", "sortino", "", True),
            ("Avg Cash %", "avg_cash_pct", "%", False),
            ("Ann. Turnover (1-way)", "annualized_turnover_oneway", "x", False),
            ("Round-Trip Win Rate", "roundtrip_win_rate_pct", "%", True),
            ("Round-Trip Profit Factor", "roundtrip_profit_factor", "", True),
        ]
        for label, key, suf, higher_better in pairs:
            v1, v2 = s1[key], s2[key]
            d = v2 - v1 if (np.isfinite(v1) and np.isfinite(v2)) else float("nan")
            if label == "Avg Cash %":
                win = "INFO"
            elif higher_better:
                win = "v125_prod" if v2 > v1 else ("v113_patched" if v1 > v2 else "TIE")
            else:
                win = "v125_prod" if v2 < v1 else ("v113_patched" if v1 < v2 else "TIE")
            lines.append(
                f"| `{tid}` | {label} | {_fmt(v1, '.2f', suf)} | {_fmt(v2, '.2f', suf)} | {_fmt(d, '+.2f', suf)} | **{win}** |"
            )
    lines.append("")

    lines.append(
        "### Question 2 Verdict: Does `v1.25.0` Beat Benchmarks After Real-World One-Way Costs (0.10% / 0.20% / 0.30%)?"
    )
    lines.append("")
    lines.append(
        "| Test | Cost (1-way) | `v125` Net CAGR | `v125` Net MDD | vs `VOO KRW` | vs `VOO+Cash` | vs `QQQ KRW` | vs `102110.KS` |"
    )
    lines.append("| :--- | :---: | ---: | ---: | :---: | :---: | :---: | :---: |")
    for tid in TEST_ORDER:
        t = payload["tests"][tid]
        cs = t["strategies"]["v125_prod"]["cost_sensitivity"]
        for c in COST_RATES_ONEWAY:
            k = f"{c * 100:.2f}pct"
            r = cs[k]

            def _pf(active: float, beat: bool) -> str:
                return f"{'PASS' if beat else 'FAIL'} ({active:+.2f}%p)"

            lines.append(
                f"| `{tid}` | `{c*100:.2f}%` | {_fmt(r['net_cagr_pct'], '.2f', '%')} | {_fmt(r['net_mdd_pct'], '.2f', '%')} | "
                f"{_pf(r['active_cagr_vs_VOO_KRW'], r['beat_VOO_KRW'])} | "
                f"{_pf(r['active_cagr_vs_VOO_PLUS_CASH'], r['beat_VOO_KRW_PLUS_CASH'])} | "
                f"{_pf(r['active_cagr_vs_QQQ_KRW'], r['beat_QQQ_KRW'])} | "
                f"{_pf(r['active_cagr_vs_TIGER200_KRW'], r['beat_TIGER200_KRW'])} |"
            )
    lines.append("")

    # === FULL DETAIL PER TEST ===
    for tid in TEST_ORDER:
        t = payload["tests"][tid]
        lines.append(f"---")
        lines.append(f"## Detailed Results — `{tid}`")
        lines.append("")

        lines.append("### 1. Strategy & Benchmark Performance Overview")
        lines.append("")
        lines.append(
            "| Entity | Total Return | CAGR | MDD | MDD Peak -> Trough (Rec) | Calmar | Sharpe | Sortino | Avg Cash | Avg Hold | Turnover(1w) | Invested CAGR |"
        )
        lines.append(
            "| :--- | ---: | ---: | ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"
        )
        for sid in STRATEGY_ORDER:
            s = t["strategies"][sid]["summary"]
            mdd_span = f"{s['mdd_peak_date']} -> {s['mdd_trough_date']} ({s['mdd_recovery_date']})"
            lines.append(
                f"| **{sid}** | {_fmt(s['total_return_pct'], '.2f', '%')} | {_fmt(s['cagr_pct'], '.2f', '%')} | "
                f"{_fmt(s['mdd_pct'], '.2f', '%')} | {mdd_span} | {_fmt(s['calmar'], '.2f')} | "
                f"{_fmt(s['sharpe'], '.2f')} | {_fmt(s['sortino'], '.2f')} | "
                f"{_fmt(s['avg_cash_pct'], '.1f', '%')} | {_fmt(s['avg_holdings'], '.1f')} | "
                f"{_fmt(s['annualized_turnover_oneway'], '.2f', 'x')} | {_fmt(s['invested_cagr_pct'], '.2f', '%')} |"
            )
        for bname in BENCHMARK_ORDER:
            b = t["benchmarks"][bname]
            mdd_span = f"{b['mdd_peak_date']} -> {b['mdd_trough_date']} ({b['mdd_recovery_date']})"
            lines.append(
                f"| {bname} | {_fmt(b['total_return_pct'], '.2f', '%')} | {_fmt(b['cagr_pct'], '.2f', '%')} | "
                f"{_fmt(b['mdd_pct'], '.2f', '%')} | {mdd_span} | {_fmt(b['calmar'], '.2f')} | "
                f"{_fmt(b['sharpe'], '.2f')} | {_fmt(b['sortino'], '.2f')} | 0.0% | - | - | - |"
            )
        lines.append("")

        lines.append("### 2. Trading Activity, Stops & FIFO Quality")
        lines.append("")
        lines.append(
            "| Strategy | Buys | Sells | Hard Stops | Trail Stops | SELL_TREND | SELL_FORCE | Readmit | Rescue | Closed RTs | Win Rate | Profit Factor | Payoff |"
        )
        lines.append("| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
        for sid in STRATEGY_ORDER:
            s = t["strategies"][sid]["summary"]
            lines.append(
                f"| **{sid}** | {s['n_buys']:,} | {s['n_sells']:,} | {s['n_hard_stops']:,} | {s['n_trailing_stops']:,} | "
                f"{s['n_sell_trend']:,} | {s['n_sell_force']:,} | {s['n_readmit']:,} | {s['n_rescue']:,} | "
                f"{s['roundtrip_count']:,} | {_fmt(s['roundtrip_win_rate_pct'], '.2f', '%')} | "
                f"{_fmt(s['roundtrip_profit_factor'], '.2f')} | {_fmt(s['roundtrip_payoff_ratio'], '.2f')} |"
            )
        lines.append("")

        lines.append("### 3. Benchmark-Relative Alpha, Capture & Rolling Win Rate")
        lines.append("")
        lines.append(
            "| Strategy | Benchmark | Active CAGR | Alpha (Ann) | Beta | IR | Up Capture | Down Capture | 1Y Roll Win% | 3Y Roll Win% |"
        )
        lines.append("| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
        for sid in STRATEGY_ORDER:
            rel = t["strategies"][sid]["relative"]
            for bname in ("VOO_KRW", "VOO_KRW_PLUS_CASH", "VOO_USD", "QQQ_KRW", "TIGER200_KRW"):
                r = rel[bname]
                lines.append(
                    f"| {sid} | {bname} | {_fmt(r['active_cagr_pct'], '+.2f', '%p')} | "
                    f"{_fmt(r['alpha_ann_pct'], '+.2f', '%')} | {_fmt(r['beta'], '.2f')} | {_fmt(r['info_ratio'], '.2f')} | "
                    f"{_fmt(r['up_capture_pct'], '.1f', '%')} | {_fmt(r['down_capture_pct'], '.1f', '%')} | "
                    f"{_fmt(r['rolling_1y_win_pct'], '.1f', '%')} | {_fmt(r['rolling_3y_win_pct'], '.1f', '%')} |"
                )
        lines.append("")

        lines.append("### 4. Transaction-Cost Sensitivity (Both Strategies)")
        lines.append("")
        lines.append(
            "| Strategy | Cost (1-way) | Net Total Ret | Net CAGR | Net MDD | Net Sharpe | vs VOO KRW | vs VOO+Cash |"
        )
        lines.append("| :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: |")
        for sid in STRATEGY_ORDER:
            cs = t["strategies"][sid]["cost_sensitivity"]
            for c in COST_RATES_ONEWAY:
                r = cs[f"{c * 100:.2f}pct"]
                lines.append(
                    f"| {sid} | `{c*100:.2f}%` | {_fmt(r['net_total_return_pct'], '.2f', '%')} | "
                    f"{_fmt(r['net_cagr_pct'], '.2f', '%')} | {_fmt(r['net_mdd_pct'], '.2f', '%')} | "
                    f"{_fmt(r['net_sharpe'], '.2f')} | {_fmt(r['active_cagr_vs_VOO_KRW'], '+.2f', '%p')} | "
                    f"{_fmt(r['active_cagr_vs_VOO_PLUS_CASH'], '+.2f', '%p')} |"
                )
        lines.append("")

    # === YEARLY RETURNS (2018-2026) FOR FULL ===
    lines.append("---")
    lines.append("## Yearly Returns (Test 1 `full`, 2018 ~ 2026)")
    lines.append("")
    full_t = payload["tests"]["full"]
    years = sorted(full_t["strategies"]["v125_prod"]["yearly"].keys())
    lines.append(
        "| Year | `v113_patched` | `v125_prod` | `v125 - v113` | `VOO KRW` | `QQQ KRW` | `102110.KS` | Winner (v125 vs v113) |"
    )
    lines.append("| :---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |")
    v125_yr_wins = 0
    for yr in years:
        r113 = full_t["strategies"]["v113_patched"]["yearly"].get(yr, float("nan"))
        r125 = full_t["strategies"]["v125_prod"]["yearly"].get(yr, float("nan"))
        voo = full_t["benchmarks"]["VOO_KRW"]["yearly"].get(yr, float("nan"))
        qqq = full_t["benchmarks"]["QQQ_KRW"]["yearly"].get(yr, float("nan"))
        tig = full_t["benchmarks"]["TIGER200_KRW"]["yearly"].get(yr, float("nan"))
        win = "v125_prod" if r125 > r113 else "v113_patched"
        if r125 > r113:
            v125_yr_wins += 1
        lines.append(
            f"| {yr} | {_fmt(r113, '+.2f', '%')} | {_fmt(r125, '+.2f', '%')} | {_fmt(r125 - r113, '+.2f', '%p')} | "
            f"{_fmt(voo, '+.2f', '%')} | {_fmt(qqq, '+.2f', '%')} | {_fmt(tig, '+.2f', '%')} | **{win}** |"
        )
    lines.append("")
    lines.append(f"> Yearly head-to-head: **`v125_prod` won {v125_yr_wins} / {len(years)} years**.")
    lines.append("")

    # === 2026 MONTHLY RETURNS (TEST 2 & TEST 3) ===
    for tid in ("ytd2026_clean", "ytd2026_snapshot"):
        t = payload["tests"][tid]
        months = sorted(t["strategies"]["v125_prod"]["monthly_2026"].keys())
        lines.append(f"## 2026 Monthly Returns (`{tid}`)")
        lines.append("")
        lines.append(
            "| Month | `v113_patched` | `v125_prod` | `v125 - v113` | `VOO KRW` | `QQQ KRW` | `102110.KS` |"
        )
        lines.append("| :---: | ---: | ---: | ---: | ---: | ---: | ---: |")
        for mo in months:
            r113 = t["strategies"]["v113_patched"]["monthly_2026"].get(mo, float("nan"))
            r125 = t["strategies"]["v125_prod"]["monthly_2026"].get(mo, float("nan"))
            voo = t["benchmarks"]["VOO_KRW"]["monthly_2026"].get(mo, float("nan"))
            qqq = t["benchmarks"]["QQQ_KRW"]["monthly_2026"].get(mo, float("nan"))
            tig = t["benchmarks"]["TIGER200_KRW"]["monthly_2026"].get(mo, float("nan"))
            lines.append(
                f"| {mo} | {_fmt(r113, '+.2f', '%')} | {_fmt(r125, '+.2f', '%')} | {_fmt(r125 - r113, '+.2f', '%p')} | "
                f"{_fmt(voo, '+.2f', '%')} | {_fmt(qqq, '+.2f', '%')} | {_fmt(tig, '+.2f', '%')} |"
            )
        lines.append("")

    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate Final Gate quantitative decision report.")
    parser.add_argument("--out-root", type=Path, default=DEFAULT_OUT_ROOT)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    args = parser.parse_args()

    payload = generate_report(args.out_root, args.data_dir)
    rep = args.out_root / "reports" / "summary.md"
    print(f"[Final Gate] Report written to {rep}")
    for tid in TEST_ORDER:
        s1 = payload["tests"][tid]["strategies"]["v113_patched"]["summary"]
        s2 = payload["tests"][tid]["strategies"]["v125_prod"]["summary"]
        voo = payload["tests"][tid]["benchmarks"]["VOO_KRW"]
        print(
            f"  {tid:17s} | v113: Ret={s1['total_return_pct']:+7.2f}% CAGR={s1['cagr_pct']:+6.2f}% MDD={s1['mdd_pct']:+6.2f}% Sh={s1['sharpe']:.2f} | "
            f"v125: Ret={s2['total_return_pct']:+7.2f}% CAGR={s2['cagr_pct']:+6.2f}% MDD={s2['mdd_pct']:+6.2f}% Sh={s2['sharpe']:.2f} | "
            f"VOO_KRW: Ret={voo['total_return_pct']:+7.2f}% CAGR={voo['cagr_pct']:+6.2f}% MDD={voo['mdd_pct']:+6.2f}%"
        )


if __name__ == "__main__":
    main()
