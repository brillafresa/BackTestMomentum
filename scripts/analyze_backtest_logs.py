"""
Offline alpha analysis from MC backtest logs (no network, no strategy mutation).

Batch: logs/snapshots/<sim_id>/run_*/
Prices: data/*.parquet

Usage (repo root):
    python scripts/analyze_backtest_logs.py
    python scripts/analyze_backtest_logs.py --sim-id 20260812_224919 --strategy-version reset_obs_v1136
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.storage import StorageManager  # noqa: E402
from src.logic.currency import fx_rate_to_krw  # noqa: E402

SIM_ID = "20260812_132012"
SNAP_ROOT = ROOT / "logs" / "snapshots" / SIM_ID
STATE_PATH = ROOT / "logs" / "simulation_state.json"
REPORT_CSV = ROOT / "logs" / "simulation_report_full.csv"
OUT_DIR = ROOT / "logs" / "analysis"
OUT_JSON = OUT_DIR / f"alpha_analysis_{SIM_ID}.json"

INITIAL_CAPITAL = 300_000_000.0
SEED = {"VOO", "QQQ", "IAU", "102110.KS"}
STRATEGY_VERSION = "v1.13.5"


def configure(
    sim_id: str,
    *,
    strategy_version: Optional[str] = None,
    out_json: Optional[Path] = None,
) -> None:
    """Rebind module paths for a simulation batch."""
    global SIM_ID, SNAP_ROOT, OUT_JSON, STRATEGY_VERSION
    SIM_ID = sim_id
    SNAP_ROOT = ROOT / "logs" / "snapshots" / SIM_ID
    OUT_JSON = out_json or (OUT_DIR / f"alpha_analysis_{SIM_ID}.json")
    if strategy_version is not None:
        STRATEGY_VERSION = strategy_version


def discover_run_names() -> List[str]:
    if not SNAP_ROOT.exists():
        return []
    names = sorted(
        d.name
        for d in SNAP_ROOT.iterdir()
        if d.is_dir() and d.name.startswith("run_")
    )
    return names


@dataclass
class ForwardPath:
    ret_5: Optional[float]
    ret_20: Optional[float]
    ret_60: Optional[float]
    recovered_exit: bool  # close >= exit within 20d
    new_high_vs_pre60: bool  # post-20d high >= pre-60d high
    hit_m10_before_recover: Optional[bool]  # path hit -10% from avg before recover above exit


class PriceCache:
    def __init__(self, data_dir: Path) -> None:
        self.storage = StorageManager(data_dir=str(data_dir))
        self._fx_usd: Optional[pd.Series] = None
        self._fx_jpy: Optional[pd.Series] = None
        self._fx_hkd: Optional[pd.Series] = None

    def ohlcv(self, ticker: str) -> Optional[pd.DataFrame]:
        df = self.storage.load_data(ticker)
        if df is None or df.empty:
            return None
        out = df.copy()
        out.index = pd.to_datetime(out.index)
        return out.sort_index()

    def load_fx(self) -> None:
        # Prefer fixture-less production FX parquet if present as KRW=X style via fx_loader cache names
        data = ROOT / "data"
        for name, attr in (
            ("USDKRW=X.parquet", "_fx_usd"),
            ("KRW=X.parquet", "_fx_usd"),
            ("JPYKRW=X.parquet", "_fx_jpy"),
            ("JPY=X.parquet", "_fx_jpy"),
            ("HKDKRW=X.parquet", "_fx_hkd"),
        ):
            path = data / name
            if path.exists() and getattr(self, attr) is None:
                s = pd.read_parquet(path)
                ser = s.iloc[:, 0].astype(float)
                ser.index = pd.to_datetime(ser.index)
                setattr(self, attr, ser)

    def fx(self, ticker: str, date: pd.Timestamp) -> float:
        return float(
            fx_rate_to_krw(ticker, date, self._fx_usd, self._fx_jpy, self._fx_hkd)
        )


def load_run_snapshots(run_name: str) -> List[Dict[str, Any]]:
    run_dir = SNAP_ROOT / run_name
    files = sorted(run_dir.glob("snapshot_*.json"))
    rows: List[Dict[str, Any]] = []
    for f in files:
        with open(f, encoding="utf-8") as fh:
            rows.append(json.load(fh))
    return rows


def load_state() -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    if not STATE_PATH.exists():
        return {}, []
    with open(STATE_PATH, encoding="utf-8") as fh:
        state = json.load(fh)
    return state.get("metadata", {}), state.get("history", [])


def _is_us_like(ticker: str) -> bool:
    t = str(ticker)
    return not (
        t.endswith(".KS")
        or t.endswith(".KQ")
        or t.endswith(".T")
        or t.endswith(".HK")
    )


def integrity_scan_run(run_name: str, rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Detect FX=1.0 accounting bugs and extreme share/equity scale."""
    fx_bad = 0
    fx_ok = 0
    max_shares = ("", "", 0.0)
    max_equity = 0.0
    min_equity = float("inf")
    sample_bad: List[Dict[str, Any]] = []
    for row in rows:
        eq = float(row.get("equity") or 0)
        max_equity = max(max_equity, eq)
        min_equity = min(min_equity, eq)
        for h in row.get("holdings") or []:
            t = h["ticker"]
            fx = float(h.get("fx_to_krw") or 0)
            sh = float(h.get("shares") or 0)
            if _is_us_like(t):
                if abs(fx - 1.0) < 1e-9:
                    fx_bad += 1
                    if len(sample_bad) < 5:
                        sample_bad.append(
                            {
                                "date": row["date"],
                                "ticker": t,
                                "fx": fx,
                                "shares": sh,
                                "invested": h.get("invested"),
                            }
                        )
                elif fx > 10:
                    fx_ok += 1
            if sh > max_shares[2]:
                max_shares = (row["date"], t, sh)

    equity_blown = max_equity > INITIAL_CAPITAL * 50
    invalid_alpha = fx_bad > 0 or equity_blown
    if invalid_alpha:
        verdict = "INVALID_ALPHA_SAMPLE"
        reason = (
            f"US fx_to_krw==1.0 count={fx_bad}; "
            f"max_equity={max_equity:.3e} (>{INITIAL_CAPITAL*50:.3e} threshold). "
            "Treat CSV total_return as accounting/FX artifact, not strategy alpha."
        )
    else:
        verdict = "VALID_ALPHA_SAMPLE"
        reason = "No US FX=1.0 stickiness; equity scale near initial capital."

    return {
        "run": run_name,
        "n_snaps": len(rows),
        "fx_us_eq_1": fx_bad,
        "fx_us_ok": fx_ok,
        "max_shares": {
            "date": max_shares[0],
            "ticker": max_shares[1],
            "shares": max_shares[2],
        },
        "max_equity": max_equity,
        "min_equity": None if min_equity == float("inf") else min_equity,
        "equity_blown": equity_blown,
        "verdict": verdict,
        "reason": reason,
        "sample_fx_bad": sample_bad,
    }


def holding_lookup(holdings: List[Dict[str, Any]], ticker: str) -> Optional[Dict[str, Any]]:
    for h in holdings:
        if h.get("ticker") == ticker:
            return h
    return None


def forward_path(
    prices: PriceCache,
    ticker: str,
    event_date: pd.Timestamp,
    exit_price: float,
    avg_price: Optional[float],
) -> ForwardPath:
    df = prices.ohlcv(ticker)
    if df is None or exit_price <= 0:
        return ForwardPath(None, None, None, False, False, None)

    # session on/after event
    after = df[df.index >= event_date]
    if after.empty:
        return ForwardPath(None, None, None, False, False, None)

    # use Close path from event day (or next bar)
    closes = after["Close"].astype(float)
    pre = df[df.index < event_date]["Close"].astype(float).tail(60)
    pre_high = float(pre.max()) if len(pre) else float("nan")

    def ret_n(n: int) -> Optional[float]:
        if len(closes) <= n:
            return None
        return float(closes.iloc[n] / exit_price - 1.0)

    window20 = closes.iloc[: min(21, len(closes))]
    recovered = bool((window20 >= exit_price).any()) if len(window20) else False
    post20_high = float(window20.max()) if len(window20) else float("nan")
    new_high = (
        bool(post20_high >= pre_high)
        if not np.isnan(pre_high) and not np.isnan(post20_high)
        else False
    )

    hit_m10: Optional[bool] = None
    if avg_price is not None and avg_price > 0:
        # from event day forward 20 bars: did we touch avg*-10% before closing back above exit?
        thr = avg_price * 0.90
        recovered_idx = None
        hit = False
        for i, (idx, px) in enumerate(window20.items()):
            if float(px) <= thr:
                hit = True
            if float(px) >= exit_price and i > 0:
                recovered_idx = i
                break
        if recovered and recovered_idx is not None:
            # hit -10% on the path before recovery bar
            hit_m10 = hit
        elif not recovered:
            hit_m10 = hit  # never recovered; whether deeper stop would have mattered for false-stop thesis is weaker
        else:
            hit_m10 = hit

    return ForwardPath(ret_n(5), ret_n(20), ret_n(60), recovered, new_high, hit_m10)


def build_events(rows: List[Dict[str, Any]], prices: PriceCache) -> pd.DataFrame:
    records: List[Dict[str, Any]] = []
    prev_holdings: List[Dict[str, Any]] = []
    for row in rows:
        date = pd.Timestamp(row["date"])
        holdings = row.get("holdings") or []
        ev = row.get("events") or {}

        for t in ev.get("hard_stops") or []:
            # Position is removed before snapshot holdings; recover size from prior day.
            h = holding_lookup(holdings, t) or holding_lookup(prev_holdings, t) or {}
            exit_px = float(h.get("current_price") or 0.0)
            avg = float(h.get("avg_price") or 0.0) if h.get("avg_price") else None
            shares = float(h.get("shares") or 0.0)
            fx = float(h.get("fx_to_krw") or prices.fx(t, date))
            df = prices.ohlcv(t)
            if df is not None:
                sub = df[df.index <= date]
                if not sub.empty:
                    # Intraday hard stop ≈ day's low path; use Close as marked exit proxy
                    close_px = float(sub["Close"].iloc[-1])
                    low_px = float(sub["Low"].iloc[-1]) if "Low" in sub.columns else close_px
                    if exit_px <= 0:
                        exit_px = low_px if avg and avg > 0 else close_px
                    if avg is None or avg <= 0:
                        avg = float(h.get("avg_price") or 0.0) or None
            if (avg is None or avg <= 0) and exit_px > 0:
                avg = exit_px / 0.88  # hard stop = avg * 0.88 (−12%)
            # Prefer prior invested; else shares * exit * fx
            invested = float(h.get("invested") or 0.0)
            if invested <= 0 and shares > 0 and exit_px > 0:
                invested = shares * exit_px * fx
            elif invested <= 0 and exit_px > 0 and avg and avg > 0:
                # last resort: assume ~equal-weight slice unknown — skip size, keep price path only
                invested = 0.0
            fp = forward_path(prices, t, date, exit_px, avg)
            records.append(
                {
                    "date": date,
                    "ticker": t,
                    "event": "hard_stop",
                    "exit_price": exit_px,
                    "avg_price": avg,
                    "shares": shares,
                    "fx": fx,
                    "invested_krw": invested,
                    "seed": t in SEED,
                    **asdict(fp),
                }
            )

        for item in ev.get("trailing_stops") or []:
            t = item["ticker"] if isinstance(item, dict) else item
            trail_px = float(item.get("price") or 0.0) if isinstance(item, dict) else 0.0
            h_now = holding_lookup(holdings, t) or {}
            h_prev = holding_lookup(prev_holdings, t) or {}
            # Sold half ≈ prior shares/2; remainder sits in h_now
            exit_px = trail_px or float(h_now.get("current_price") or h_prev.get("current_price") or 0.0)
            avg = float(h_prev.get("avg_price") or h_now.get("avg_price") or 0.0) or None
            shares_sold = float(h_prev.get("shares") or 0.0) / 2.0
            if shares_sold <= 0 and h_now:
                shares_sold = float(h_now.get("shares") or 0.0)  # approx sold ≈ remainder
            fx = float(
                h_now.get("fx_to_krw")
                or h_prev.get("fx_to_krw")
                or prices.fx(t, date)
            )
            invested = shares_sold * exit_px * fx if exit_px > 0 else float(h_prev.get("invested") or 0.0) / 2.0
            fp = forward_path(prices, t, date, exit_px, avg)
            records.append(
                {
                    "date": date,
                    "ticker": t,
                    "event": "trailing_stop",
                    "exit_price": exit_px,
                    "avg_price": avg,
                    "shares": shares_sold,
                    "fx": fx,
                    "invested_krw": invested,
                    "seed": t in SEED,
                    **asdict(fp),
                }
            )

        for t in ev.get("new_liquidating") or []:
            h = holding_lookup(holdings, t) or holding_lookup(prev_holdings, t) or {}
            exit_px = float(h.get("current_price") or 0.0)
            avg = float(h.get("avg_price") or 0.0) if h.get("avg_price") else None
            shares = float(h.get("shares") or 0.0)
            fx = float(h.get("fx_to_krw") or prices.fx(t, date))
            if exit_px <= 0:
                df = prices.ohlcv(t)
                if df is not None:
                    sub = df[df.index <= date]
                    if not sub.empty:
                        exit_px = float(sub["Close"].iloc[-1])
            pnl_vs_avg = (
                float(exit_px / avg - 1.0) if avg and avg > 0 and exit_px > 0 else None
            )
            invested = float(h.get("invested") or 0.0)
            if invested <= 0 and shares > 0 and exit_px > 0:
                invested = shares * exit_px * fx
            fp = forward_path(prices, t, date, exit_px, avg)
            records.append(
                {
                    "date": date,
                    "ticker": t,
                    "event": "new_liquidating",
                    "exit_price": exit_px,
                    "avg_price": avg,
                    "shares": shares,
                    "fx": fx,
                    "invested_krw": invested,
                    "seed": t in SEED,
                    "pnl_vs_avg_at_liq": pnl_vs_avg,
                    **asdict(fp),
                }
            )

        for b in ev.get("new_buys") or []:
            t = b.get("ticker")
            amount = float(b.get("amount") or 0.0)
            h = holding_lookup(holdings, t) or {}
            entry_px = float(h.get("current_price") or 0.0)
            fx = float(h.get("fx_to_krw") or prices.fx(t, date))
            if entry_px <= 0:
                df = prices.ohlcv(t)
                if df is not None:
                    sub = df[df.index <= date]
                    if not sub.empty:
                        entry_px = float(sub["Close"].iloc[-1])
            fp = forward_path(prices, t, date, entry_px if entry_px > 0 else 1.0, None)
            records.append(
                {
                    "date": date,
                    "ticker": t,
                    "event": "new_buy",
                    "exit_price": entry_px,
                    "avg_price": float(h.get("avg_price") or entry_px),
                    "shares": float(h.get("shares") or 0.0),
                    "fx": fx,
                    "invested_krw": amount,
                    "seed": t in SEED,
                    **asdict(fp),
                }
            )

        prev_holdings = holdings

    return pd.DataFrame.from_records(records)


def equity_frame_from_snapshots(rows: List[Dict[str, Any]]) -> pd.DataFrame:
    recs = []
    for r in rows:
        bp = r.get("benchmark_price")
        recs.append(
            {
                "date": pd.Timestamp(r["date"]),
                "equity": float(r["equity"]),
                "cash": float(r["cash"]),
                "positions": int(r.get("positions") or 0),
                "benchmark_price": float(bp) if bp is not None else np.nan,
                "n_buys": len((r.get("events") or {}).get("new_buys") or []),
                "n_hard": len((r.get("events") or {}).get("hard_stops") or []),
                "n_trail": len((r.get("events") or {}).get("trailing_stops") or []),
                "n_liq": len((r.get("events") or {}).get("new_liquidating") or []),
            }
        )
    df = pd.DataFrame(recs).sort_values("date")
    df["strat_idx"] = df["equity"] / INITIAL_CAPITAL
    first_bp = df["benchmark_price"].dropna().iloc[0]
    df["voo_idx"] = df["benchmark_price"] / first_bp
    df["excess_idx"] = df["strat_idx"] - df["voo_idx"]
    df["strat_ret_d"] = df["strat_idx"].pct_change()
    df["voo_ret_d"] = df["voo_idx"].pct_change()
    df["excess_ret_d"] = df["strat_ret_d"] - df["voo_ret_d"]
    return df


def equity_frame_from_history(history: List[Dict[str, Any]]) -> pd.DataFrame:
    return equity_frame_from_snapshots(history)


def summarize_bucket(df: pd.DataFrame, event: str) -> Dict[str, Any]:
    sub = df[df["event"] == event].copy()
    n = len(sub)
    if n == 0:
        return {"n": 0}

    def pct(series: pd.Series, thresh: float) -> Optional[float]:
        s = series.dropna()
        if s.empty:
            return None
        return float((s > thresh).mean())

    def mean(series: pd.Series) -> Optional[float]:
        s = series.dropna()
        return float(s.mean()) if len(s) else None

    out: Dict[str, Any] = {
        "n": int(n),
        "unique_tickers": int(sub["ticker"].nunique()),
        "mean_ret_5": mean(sub["ret_5"]),
        "mean_ret_20": mean(sub["ret_20"]),
        "mean_ret_60": mean(sub["ret_60"]),
        "median_ret_20": float(sub["ret_20"].dropna().median())
        if sub["ret_20"].notna().any()
        else None,
        "pct_recovered_exit_20d": float(sub["recovered_exit"].mean()) if n else None,
        "pct_new_high_vs_pre60": float(sub["new_high_vs_pre60"].mean()) if n else None,
        "pct_ret20_gt_0": pct(sub["ret_20"], 0.0),
        "pct_ret20_gt_7": pct(sub["ret_20"], 0.07),
        "invested_krw_sum": float(sub["invested_krw"].fillna(0).sum()),
    }
    if event == "hard_stop" and "hit_m10_before_recover" in sub.columns:
        hm = sub["hit_m10_before_recover"].dropna()
        # false-stop candidate: recovered AND did NOT hit -10%
        rec = sub[sub["recovered_exit"] == True]  # noqa: E712
        if len(rec):
            premature = rec[rec["hit_m10_before_recover"] == False]  # noqa: E712
            out["n_recovered"] = int(len(rec))
            out["n_premature_vs_10pct"] = int(len(premature))
            out["pct_premature_among_recovered"] = float(len(premature) / len(rec))
            out["pct_hit_m10_among_recovered"] = float(
                rec["hit_m10_before_recover"].fillna(True).astype(bool).mean()
            )
        out["pct_hit_m10_known"] = float(hm.mean()) if len(hm) else None

    if event == "new_liquidating" and "pnl_vs_avg_at_liq" in sub.columns:
        p = sub["pnl_vs_avg_at_liq"].dropna()
        out["mean_pnl_vs_avg_at_liq"] = float(p.mean()) if len(p) else None
        out["pct_already_down_7_at_liq"] = float((p <= -0.07).mean()) if len(p) else None
        out["pct_already_down_15_at_liq"] = float((p <= -0.15).mean()) if len(p) else None

    if event == "new_buy":
        seed = sub[sub["seed"] == True]  # noqa: E712
        dyn = sub[sub["seed"] == False]  # noqa: E712
        out["n_seed_buys"] = int(len(seed))
        out["n_dynamic_buys"] = int(len(dyn))
        out["dyn_mean_ret_20"] = mean(dyn["ret_20"])
        out["seed_mean_ret_20"] = mean(seed["ret_20"])

    # top rebound / worst continue cases
    ranked = sub.dropna(subset=["ret_20"]).sort_values("ret_20", ascending=False)
    out["top_rebound_cases"] = [
        {
            "date": str(r.date.date()),
            "ticker": r.ticker,
            "exit_price": round(float(r.exit_price), 4),
            "ret_20": round(float(r.ret_20), 4),
            "ret_60": None if pd.isna(r.ret_60) else round(float(r.ret_60), 4),
            "recovered_exit": bool(r.recovered_exit),
            "new_high_vs_pre60": bool(r.new_high_vs_pre60),
        }
        for r in ranked.head(5).itertuples()
    ]
    out["worst_continue_cases"] = [
        {
            "date": str(r.date.date()),
            "ticker": r.ticker,
            "exit_price": round(float(r.exit_price), 4),
            "ret_20": round(float(r.ret_20), 4),
            "ret_60": None if pd.isna(r.ret_60) else round(float(r.ret_60), 4),
        }
        for r in ranked.tail(5).itertuples()
    ]
    return out


def regime_decompose(eq: pd.DataFrame, events: pd.DataFrame) -> Dict[str, Any]:
    eq = eq.dropna(subset=["excess_ret_d"]).copy()
    # weekly excess
    eq["week"] = eq["date"].dt.to_period("W-FRI").astype(str)
    weekly = (
        eq.groupby("week")
        .agg(
            start=("date", "min"),
            end=("date", "max"),
            excess=("excess_ret_d", "sum"),
            strat=("strat_ret_d", "sum"),
            voo=("voo_ret_d", "sum"),
            n_hard=("n_hard", "sum"),
            n_trail=("n_trail", "sum"),
            n_liq=("n_liq", "sum"),
            n_buys=("n_buys", "sum"),
        )
        .reset_index()
    )
    under = weekly.nsmallest(8, "excess")
    over = weekly.nlargest(5, "excess")

    def week_detail(wrow: pd.Series) -> Dict[str, Any]:
        mask = (events["date"] >= wrow["start"]) & (events["date"] <= wrow["end"])
        ev = events[mask]
        hs = ev[ev["event"] == "hard_stop"]
        return {
            "week": wrow["week"],
            "start": str(wrow["start"].date()),
            "end": str(wrow["end"].date()),
            "excess_sum": round(float(wrow["excess"]), 4),
            "strat_sum": round(float(wrow["strat"]), 4),
            "voo_sum": round(float(wrow["voo"]), 4),
            "n_hard": int(wrow["n_hard"]),
            "n_trail": int(wrow["n_trail"]),
            "n_liq": int(wrow["n_liq"]),
            "n_buys": int(wrow["n_buys"]),
            "hard_mean_ret20_after": None
            if hs.empty or hs["ret_20"].dropna().empty
            else round(float(hs["ret_20"].mean()), 4),
            "hard_pct_recovered": None
            if hs.empty
            else round(float(hs["recovered_exit"].mean()), 4),
            "label": _label_week(wrow, hs),
        }

    return {
        "worst_excess_weeks": [week_detail(r) for _, r in under.iterrows()],
        "best_excess_weeks": [week_detail(r) for _, r in over.iterrows()],
        "cum_excess_end": float(eq["excess_idx"].iloc[-1] - eq["excess_idx"].iloc[0])
        if len(eq)
        else None,
        "final_strat_idx": float(eq["strat_idx"].iloc[-1]),
        "final_voo_idx": float(eq["voo_idx"].iloc[-1]),
        "corr_daily_strat_voo": float(eq["strat_ret_d"].corr(eq["voo_ret_d"]))
        if len(eq) > 5
        else None,
        "vol_strat": float(eq["strat_ret_d"].std() * np.sqrt(252))
        if len(eq) > 5
        else None,
        "vol_voo": float(eq["voo_ret_d"].std() * np.sqrt(252)) if len(eq) > 5 else None,
        "equity_series": [
            {
                "date": str(r.date.date()),
                "strat_idx": round(float(r.strat_idx) * 100, 3),
                "voo_idx": round(float(r.voo_idx) * 100, 3),
                "excess_pp": round(float(r.excess_idx) * 100, 3),
            }
            for r in eq.iloc[:: max(1, len(eq) // 80)].itertuples()
        ],
    }


def _label_week(wrow: pd.Series, hs: pd.DataFrame) -> str:
    """Data-driven regime label."""
    if wrow["voo"] < -0.02 and wrow["strat"] < wrow["voo"] - 0.01:
        if not hs.empty and hs["recovered_exit"].mean() >= 0.45:
            return "underperform_while_stops_often_rebounded"
        if wrow["n_liq"] >= 5:
            return "underperform_with_heavy_liquidation"
        return "underperform_in_bench_drawdown"
    if wrow["voo"] > 0.01 and wrow["strat"] < wrow["voo"] - 0.01:
        if not hs.empty and hs["ret_20"].dropna().mean() > 0.03:
            return "missed_rebound_after_stops"
        return "lagged_bench_rally"
    if wrow["excess"] > 0.01:
        return "outperformed"
    return "mixed"


def holding_contribution_on_worst_days(
    rows: List[Dict[str, Any]], prices: PriceCache, n_days: int = 15
) -> List[Dict[str, Any]]:
    """Approximate day-over-day mark contribution for largest equity drops."""
    eq_dates = []
    for r in rows:
        eq_dates.append((pd.Timestamp(r["date"]), float(r["equity"]), r))
    eq_dates.sort(key=lambda x: x[0])
    drops = []
    for i in range(1, len(eq_dates)):
        d0, e0, _ = eq_dates[i - 1]
        d1, e1, row = eq_dates[i]
        drops.append((e1 / e0 - 1.0, d1, row, eq_dates[i - 1][2]))
    drops.sort(key=lambda x: x[0])
    out = []
    for ret, d1, row, prev in drops[:n_days]:
        prev_map = {h["ticker"]: h for h in prev.get("holdings") or []}
        contrib = []
        for h in row.get("holdings") or []:
            t = h["ticker"]
            if t not in prev_map:
                continue
            p0 = float(prev_map[t]["invested"])
            p1 = float(h["invested"])
            # shares may change; use invested delta
            delta = p1 - p0
            if abs(delta) > 50_000:
                contrib.append((t, delta, p0, p1))
        contrib.sort(key=lambda x: x[1])
        out.append(
            {
                "date": str(d1.date()),
                "equity_day_ret": round(float(ret), 4),
                "n_hard": len((row.get("events") or {}).get("hard_stops") or []),
                "n_liq": len((row.get("events") or {}).get("new_liquidating") or []),
                "worst_holdings": [
                    {
                        "ticker": t,
                        "delta_krw": round(delta, 0),
                        "prev_invested": round(p0, 0),
                        "curr_invested": round(p1, 0),
                    }
                    for t, delta, p0, p1 in contrib[:8]
                ],
            }
        )
    return out


def counterfactual_hard_stop(events: pd.DataFrame, capital: float) -> Dict[str, Any]:
    """
    Path what-if: if hard-stopped names were held to +20d / +60d at same shares.
    Uses invested_krw at event * forward return as PnL delta vs locking exit at 0.
    """
    hs = events[events["event"] == "hard_stop"].copy()
    hs = hs.dropna(subset=["ret_20"])
    if hs.empty:
        return {"n": 0}

    # PnL if held 20d instead of exiting (= invested * ret_20)
    pnl_20 = (hs["invested_krw"].fillna(0) * hs["ret_20"]).sum()
    pnl_60 = (
        hs.dropna(subset=["ret_60"])["invested_krw"].fillna(0)
        * hs.dropna(subset=["ret_60"])["ret_60"]
    ).sum()

    # Only premature subset (recovered without hitting -10%)
    prem = hs[
        (hs["recovered_exit"] == True)  # noqa: E712
        & (hs["hit_m10_before_recover"] == False)  # noqa: E712
    ]
    pnl_prem_20 = (prem["invested_krw"].fillna(0) * prem["ret_20"]).sum() if len(prem) else 0.0

    # What if stop at -10%: approximate by keeping premature names' +20d pnl,
    # and for names that hit -10%, assume exit at -10% vs -7% → extra -3% loss on invested
    hit = hs[hs["hit_m10_before_recover"] == True]  # noqa: E712
    # deeper stop cost relative to -7% exit ≈ -0.03 / 0.93 of avg notionals — use invested * (-0.03)
    deeper_extra = (hit["invested_krw"].fillna(0) * (-0.03)).sum() if len(hit) else 0.0
    widen_to_10_est = pnl_prem_20 + deeper_extra

    return {
        "n_with_ret20": int(len(hs)),
        "hold_all_hardstops_to_20d_pnl_krw": float(pnl_20),
        "hold_all_hardstops_to_20d_pp": float(pnl_20 / capital),
        "hold_all_hardstops_to_60d_pnl_krw": float(pnl_60),
        "hold_all_hardstops_to_60d_pp": float(pnl_60 / capital),
        "n_premature_vs_10pct": int(len(prem)),
        "skip_only_premature_20d_pnl_krw": float(pnl_prem_20),
        "skip_only_premature_20d_pp": float(pnl_prem_20 / capital),
        "widen_stop_7_to_10_est_pnl_krw": float(widen_to_10_est),
        "widen_stop_7_to_10_est_pp": float(widen_to_10_est / capital),
        "mean_ret20_all_hard": float(hs["ret_20"].mean()),
        "mean_ret20_premature": float(prem["ret_20"].mean()) if len(prem) else None,
        "mean_ret20_hit_m10": float(hit["ret_20"].mean()) if len(hit) else None,
    }


def counterfactual_trailing(events: pd.DataFrame, capital: float) -> Dict[str, Any]:
    ts = events[events["event"] == "trailing_stop"].dropna(subset=["ret_20"])
    if ts.empty:
        return {"n": 0}
    # trailing sells ~50%; remaining half still held — what-if: no trail (keep full) vs exit half
    # approximate: trail sold half at exit; if price rose ret_20, opportunity on sold half = 0.5 * invested * ret_20
    # invested_krw in snapshot is remaining after half-sell often — use exit notional carefully
    # Conservative: treat recorded invested as post-trail remainder; sold half ≈ invested (same size)
    opp = (ts["invested_krw"].fillna(0) * ts["ret_20"]).sum()  # opp on the sold half ≈ remainder * ret
    # if ret_20 < 0, no-trail would have hurt by same magnitude
    return {
        "n_with_ret20": int(len(ts)),
        "mean_ret20_after_trail": float(ts["ret_20"].mean()),
        "pct_ret20_gt_0": float((ts["ret_20"] > 0).mean()),
        "no_trail_opp_on_sold_half_pnl_krw": float(opp),
        "no_trail_opp_pp": float(opp / capital),
    }


def counterfactual_liquidation(events: pd.DataFrame, capital: float) -> Dict[str, Any]:
    liq = events[events["event"] == "new_liquidating"].copy()
    if liq.empty:
        return {"n": 0}
    # early vs late: if already down a lot at liq start, exit was late
    late = liq[liq["pnl_vs_avg_at_liq"].fillna(0) <= -0.15]
    early_wrong = liq[
        (liq["pnl_vs_avg_at_liq"].fillna(0) > -0.05)
        & (liq["ret_20"].fillna(-1) > 0.05)
    ]
    # if delayed exit by waiting until -15%: damage already in mark; accelerate wouldn't recover past damage
    # if liquidated then bounced: cost of liq ≈ invested * ret_20 (forgone)
    bounce_cost = (
        early_wrong.dropna(subset=["ret_20"])["invested_krw"].fillna(0)
        * early_wrong.dropna(subset=["ret_20"])["ret_20"]
    ).sum()
    return {
        "n": int(len(liq)),
        "n_late_already_m15": int(len(late)),
        "pct_late_already_m15": float(len(late) / len(liq)),
        "n_early_then_bounce": int(len(early_wrong)),
        "pct_early_then_bounce": float(len(early_wrong) / len(liq)),
        "forgone_pnl_early_bounce_20d_krw": float(bounce_cost),
        "forgone_pp": float(bounce_cost / capital),
        "mean_ret20_after_liq": float(liq["ret_20"].dropna().mean())
        if liq["ret_20"].notna().any()
        else None,
    }


def buy_quality(events: pd.DataFrame) -> Dict[str, Any]:
    buys = events[events["event"] == "new_buy"].copy()
    if buys.empty:
        return {"n": 0}
    g = (
        buys.groupby(["date", "ticker"], as_index=False)
        .agg(
            amount=("invested_krw", "sum"),
            seed=("seed", "first"),
            ret_5=("ret_5", "first"),
            ret_20=("ret_20", "first"),
            ret_60=("ret_60", "first"),
        )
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
    sample = (
        merged.groupby(["date", "ticker"], as_index=False)
        .agg(
            amount=("amount", "first"),
            seed=("seed", "first"),
            ret_20=("ret_20", "first"),
            hard_within_30d=("hard_within_30d", "max"),
        )
    )
    if len(sample) > 5000:
        sample = sample.sample(5000, random_state=42)

    dyn = sample[sample["seed"] == False]  # noqa: E712
    return {
        "n_buy_events": int(len(buys)),
        "n_unique_day_ticker": int(len(g)),
        "dyn_mean_ret20": float(dyn["ret_20"].dropna().mean())
        if dyn["ret_20"].notna().any()
        else None,
        "pct_dyn_hard_within_30d": float(dyn["hard_within_30d"].mean()) if len(dyn) else None,
        "mean_ret20_if_hard_soon": float(
            dyn.loc[dyn["hard_within_30d"], "ret_20"].dropna().mean()
        )
        if dyn["hard_within_30d"].any() and dyn.loc[dyn["hard_within_30d"], "ret_20"].notna().any()
        else None,
        "mean_ret20_if_survive": float(
            dyn.loc[~dyn["hard_within_30d"], "ret_20"].dropna().mean()
        )
        if (~dyn["hard_within_30d"]).any()
        and dyn.loc[~dyn["hard_within_30d"], "ret_20"].notna().any()
        else None,
    }


def fms_proxy_on_sample(
    rows: List[Dict[str, Any]], prices: PriceCache, events: pd.DataFrame
) -> Dict[str, Any]:
    """
    FMS relevance on holdings panel (not full universe): top vs bottom quintile
    subsequent 20d returns via FMSCalculator.calculate_fms.
    """
    from src.logic.analysis import FMSCalculator

    pick_idx = np.linspace(0, len(rows) - 1, num=min(8, len(rows)), dtype=int)
    results = []
    for i in pick_idx:
        row = rows[int(i)]
        date = pd.Timestamp(row["date"])
        tickers = [h["ticker"] for h in (row.get("holdings") or [])][:80]
        data_map: Dict[str, pd.DataFrame] = {}
        for t in tickers:
            df = prices.ohlcv(t)
            if df is None:
                continue
            sub = df[df.index <= date].copy()
            if len(sub) < 63:
                continue
            data_map[t] = sub
        if len(data_map) < 10:
            continue
        try:
            fms_df = FMSCalculator.calculate_fms(
                data_map,
                fx_usdkrw=prices._fx_usd,
                fx_jpykrw=prices._fx_jpy,
                fx_hkdkrw=prices._fx_hkd,
            )
        except Exception as exc:
            results.append({"date": str(date.date()), "error": str(exc)})
            continue
        if fms_df is None or fms_df.empty or "FMS" not in fms_df.columns:
            continue
        scored = fms_df["FMS"].astype(float)
        if "Tradeable" in fms_df.columns:
            from src.logic.tradeable import coerce_tradeable

            scored = scored.where(fms_df["Tradeable"].map(coerce_tradeable))
        else:
            scored = scored.replace(-999, np.nan)
        scored = scored.dropna().sort_values(ascending=False)
        if len(scored) < 10:
            continue
        q = max(3, len(scored) // 5)
        top = scored.head(q).index.tolist()
        bot = scored.tail(q).index.tolist()

        def mean_fwd(ts: List[str]) -> Optional[float]:
            rets = []
            for t in ts:
                if t not in data_map:
                    continue
                fp = forward_path(
                    prices, t, date, float(data_map[t]["Close"].iloc[-1]), None
                )
                if fp.ret_20 is not None:
                    rets.append(fp.ret_20)
            return float(np.mean(rets)) if rets else None

        top_m = mean_fwd(top)
        bot_m = mean_fwd(bot)
        results.append(
            {
                "date": str(date.date()),
                "n_scored": int(len(scored)),
                "top_quintile_mean_ret20": top_m,
                "bottom_quintile_mean_ret20": bot_m,
                "spread": None if top_m is None or bot_m is None else float(top_m - bot_m),
            }
        )
    spreads = [r["spread"] for r in results if r.get("spread") is not None]
    return {
        "sample_days": results,
        "mean_top_minus_bottom_ret20": float(np.mean(spreads)) if spreads else None,
        "pct_days_top_beats_bottom": float(np.mean([s > 0 for s in spreads]))
        if spreads
        else None,
        "note": "FMS on that day's holdings panel only (not full universe Top50).",
    }


def csv_rows_for_sim() -> List[Dict[str, Any]]:
    if not REPORT_CSV.exists():
        return []
    df = pd.read_csv(REPORT_CSV)
    if "simulation_id" in df.columns:
        df = df[df["simulation_id"].astype(str) == SIM_ID]
    out = []
    for _, r in df.iterrows():
        out.append({k: (None if pd.isna(v) else v) for k, v in r.to_dict().items()})
    return out


def analyze_run(
    run_name: str,
    rows: List[Dict[str, Any]],
    prices: PriceCache,
    *,
    deep: bool,
    integrity: Dict[str, Any],
    csv_meta: Optional[Dict[str, Any]] = None,
    partial: bool = False,
) -> Dict[str, Any]:
    """Full or light analysis for one run. deep=False skips FMS / heavy contrib."""
    if not rows:
        return {
            "run": run_name,
            "available": False,
            "integrity": integrity,
            "partial": partial,
        }

    eq = equity_frame_from_snapshots(rows)
    print(f"  [{run_name}] events + forward paths (snaps={len(rows)})...")
    events = build_events(rows, prices)
    print(
        f"  [{run_name}] events={len(events)} "
        f"types={events['event'].value_counts().to_dict() if len(events) else {}}"
    )

    buckets = {
        "hard_stop": summarize_bucket(events, "hard_stop"),
        "trailing_stop": summarize_bucket(events, "trailing_stop"),
        "new_liquidating": summarize_bucket(events, "new_liquidating"),
        "new_buy": summarize_bucket(events, "new_buy"),
    }
    regimes = regime_decompose(eq, events)
    cfs = {
        "hard_stop": counterfactual_hard_stop(events, INITIAL_CAPITAL),
        "trailing": counterfactual_trailing(events, INITIAL_CAPITAL),
        "liquidation": counterfactual_liquidation(events, INITIAL_CAPITAL),
    }
    bq = buy_quality(events)

    section: Dict[str, Any] = {
        "run": run_name,
        "available": True,
        "partial": partial,
        "alpha_usable": integrity.get("verdict") == "VALID_ALPHA_SAMPLE",
        "integrity": integrity,
        "csv": csv_meta or {},
        "snapshot_days": len(rows),
        "date_start": str(eq["date"].iloc[0].date()),
        "date_end": str(eq["date"].iloc[-1].date()),
        "regimes": regimes,
        "buckets": buckets,
        "buy_quality": bq,
        "counterfactuals": cfs,
        "strategy_version_context": STRATEGY_VERSION,
    }

    if deep and section["alpha_usable"]:
        print(f"  [{run_name}] worst equity days + FMS proxy...")
        section["worst_equity_days"] = holding_contribution_on_worst_days(rows, prices)
        section["fms_proxy"] = fms_proxy_on_sample(rows, prices, events)
    else:
        section["worst_equity_days"] = (
            holding_contribution_on_worst_days(rows, prices, n_days=5)
            if deep
            else []
        )
        section["fms_proxy"] = {"skipped": True, "reason": "invalid or shallow run"}

    # Per-run hypotheses only when usable (or shallow note for invalid)
    if section["alpha_usable"]:
        section["hypotheses"] = build_hypotheses(section)
    else:
        section["hypotheses"] = [
            {
                "id": "H0_integrity_invalid",
                "bucket": "integrity",
                "impact": "critical",
                "confidence": "high",
                "statement": (
                    f"{run_name} is NOT an alpha sample: {integrity.get('reason')}"
                ),
                "evidence": {
                    "fx_us_eq_1": integrity.get("fx_us_eq_1"),
                    "max_equity": integrity.get("max_equity"),
                    "sample": integrity.get("sample_fx_bad", [])[:3],
                },
                "risk": "Using this run for tuning would optimize an FX bug.",
                "next_verify": "Reproduce FX path for 2016 seed buys; fix accounting then re-run MC",
            }
        ]
    return section


def build_hypotheses(report: Dict[str, Any]) -> List[Dict[str, Any]]:
    hs = report["buckets"]["hard_stop"]
    tr = report["buckets"]["trailing_stop"]
    liq = report["buckets"]["new_liquidating"]
    cf_hs = report["counterfactuals"]["hard_stop"]
    cf_tr = report["counterfactuals"]["trailing"]
    cf_liq = report["counterfactuals"]["liquidation"]
    fms = report.get("fms_proxy") or {}
    bq = report["buy_quality"]
    hyp: List[Dict[str, Any]] = []

    hyp.append(
        {
            "id": "H4_entry_churn_hard_stop",
            "bucket": "entry_buy",
            "impact": "high",
            "confidence": "medium",
            "statement": (
                f"Dynamic buys hard-stopped within 30d: "
                f"{(bq.get('pct_dyn_hard_within_30d') or 0)*100:.1f}%. "
                f"Survive +20d mean {(bq.get('mean_ret20_if_survive') or 0)*100:.1f}% vs "
                f"stopped-soon {(bq.get('mean_ret20_if_hard_soon') or 0)*100:.1f}% "
                f"(observational batch; strategy_context={STRATEGY_VERSION})."
            ),
            "evidence": bq,
            "risk": "Stricter entry may lag early momentum in strong bulls.",
            "next_verify": "Harness entry rules vs 30d hard-stop rate (S0 = gate_none)",
        }
    )

    hyp.append(
        {
            "id": "H1_selective_stop_not_widen",
            "bucket": "stop_loss",
            "impact": "high",
            "confidence": "medium",
            "statement": (
                f"Hard stops n={hs['n']}: recover exit 20d "
                f"{(hs.get('pct_recovered_exit_20d') or 0)*100:.1f}%, mean +20d "
                f"{(hs.get('mean_ret_20') or 0)*100:.1f}%. "
                f"Premature-vs-10pct among recovered "
                f"{(hs.get('pct_premature_among_recovered') or 0)*100:.1f}%. "
                f"Widen 7->10 what-if {(cf_hs.get('widen_stop_7_to_10_est_pp') or 0)*100:.2f}pp. "
                f"Premature-only skip "
                f"{(cf_hs.get('skip_only_premature_20d_pp') or 0)*100:.2f}pp "
                "(look-ahead / not actionable). "
                f"Hold-all stops {(cf_hs.get('hold_all_hardstops_to_20d_pp') or 0)*100:.1f}pp."
            ),
            "evidence": {
                "pct_recovered": hs.get("pct_recovered_exit_20d"),
                "cf_widen_pp": cf_hs.get("widen_stop_7_to_10_est_pp"),
                "cf_premature_pp": cf_hs.get("skip_only_premature_20d_pp"),
                "cases": hs.get("top_rebound_cases", [])[:3],
            },
            "risk": "Look-ahead premature filter is diagnostic only.",
            "next_verify": "Do not widen global stop; test entry quality instead",
        }
    )

    if liq.get("n", 0) > 0:
        hyp.append(
            {
                "id": "H3_priority2_liquidation_bounce",
                "bucket": "exit_liquidation",
                "impact": "medium",
                "confidence": "medium",
                "statement": (
                    f"new_liquidating n={liq['n']} (trend-exit era; cut FMS_CUT_EXIT, 1.5 before v1.17.0): mean +20d "
                    f"{(liq.get('mean_ret_20') or 0)*100:.1f}%. "
                    f"Early-then-bounce {(cf_liq.get('pct_early_then_bounce') or 0)*100:.1f}% "
                    f"forgone ~{(cf_liq.get('forgone_pp') or 0)*100:.2f}pp (oracle upper bound)."
                ),
                "evidence": {
                    "forgone_pp": cf_liq.get("forgone_pp"),
                    "mean_pnl_vs_avg": liq.get("mean_pnl_vs_avg_at_liq"),
                    "cases": liq.get("top_rebound_cases", [])[:3],
                },
                "risk": "Slower exits raise MDD in true breakdowns.",
                "next_verify": "Count Priority-2 false exits vs liquidity exits",
            }
        )

    if tr.get("n", 0) > 0:
        hyp.append(
            {
                "id": "H2_trailing_path",
                "bucket": "trailing_stop",
                "impact": "low",
                "confidence": "medium",
                "statement": (
                    f"Trailing n={tr['n']}: mean +20d "
                    f"{(tr.get('mean_ret_20') or 0)*100:.1f}%. "
                    f"No-trail what-if {(cf_tr.get('no_trail_opp_pp') or 0)*100:.2f}pp."
                ),
                "evidence": {"cf_pp": cf_tr.get("no_trail_opp_pp")},
                "risk": "Regime-dependent.",
                "next_verify": "Regime-conditional trail harness",
            }
        )

    if fms.get("mean_top_minus_bottom_ret20") is not None:
        hyp.append(
            {
                "id": "H5_fms_rank_among_holdings",
                "bucket": "fms",
                "impact": "low",
                "confidence": "low",
                "statement": (
                    f"Holdings-panel FMS top-bottom +20d spread "
                    f"{(fms.get('mean_top_minus_bottom_ret20') or 0)*100:.2f}pp; "
                    f"top wins {(fms.get('pct_days_top_beats_bottom') or 0)*100:.0f}% of sample days."
                ),
                "evidence": {
                    "mean_spread": fms.get("mean_top_minus_bottom_ret20"),
                    "pct_top_wins": fms.get("pct_days_top_beats_bottom"),
                },
                "risk": "Not full-universe Top20.",
                "next_verify": "Full-universe FMS on worst excess weeks",
            }
        )

    order = {"high": 0, "medium": 1, "low": 2, "critical": -1}
    hyp.sort(key=lambda h: order.get(h["impact"], 9))
    return hyp


def build_cross_run_backlog(
    integrity: Dict[str, Any], runs: Dict[str, Any]
) -> List[Dict[str, Any]]:
    """Ranked backlog across runs (primary = worst VALID excess when set by main)."""
    backlog: List[Dict[str, Any]] = []

    for run_name, integ in sorted(integrity.items()):
        if integ.get("verdict") == "INVALID_ALPHA_SAMPLE":
            backlog.append(
                {
                    "priority": 0,
                    "title": f"{run_name} INVALID — exclude from alpha",
                    "impact": "critical",
                    "actionable": True,
                    "detail": integ.get("reason"),
                    "note": "Do not tune strategy on this run.",
                    "run": run_name,
                }
            )

    usable = [
        (n, r)
        for n, r in runs.items()
        if r.get("alpha_usable") and not r.get("partial")
    ]
    # Prefer primary pathology: worst CSV excess among usable
    def _excess(item: Tuple[str, Dict[str, Any]]) -> float:
        csv = item[1].get("csv") or {}
        try:
            return float(csv.get("total_return") or 0) - float(csv.get("voo_return") or 0)
        except (TypeError, ValueError):
            return 0.0

    usable.sort(key=_excess)
    for run_name, r in usable[:2]:
        for h in r.get("hypotheses") or []:
            backlog.append(
                {
                    "priority": 1 if h["impact"] == "high" else 2,
                    "title": h["id"],
                    "impact": h["impact"],
                    "actionable": "look-ahead" not in (h.get("statement") or "").lower()
                    and "oracle" not in (h.get("statement") or "").lower(),
                    "detail": h["statement"],
                    "next_verify": h.get("next_verify"),
                    "run": run_name,
                }
            )

    for run_name, r in runs.items():
        if r.get("partial"):
            backlog.append(
                {
                    "priority": 3,
                    "title": f"{run_name} partial — cross-check only",
                    "impact": "low",
                    "actionable": False,
                    "detail": (
                        f"partial {r.get('date_start')}→{r.get('date_end')}; "
                        f"snaps={r.get('snapshot_days')}"
                    ),
                    "note": "Excluded from score sample",
                    "run": run_name,
                }
            )
    return backlog


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Offline MC snapshot alpha analysis")
    p.add_argument("--sim-id", default=SIM_ID, help="logs/snapshots/<sim-id>/")
    p.add_argument(
        "--strategy-version",
        default=None,
        help="Context label stored in report (default: keep module STRATEGY_VERSION)",
    )
    p.add_argument(
        "--out",
        default=None,
        help="Output JSON path (default: logs/analysis/alpha_analysis_<sim>.json)",
    )
    p.add_argument(
        "--shallow",
        action="store_true",
        help="Skip deep FMS/worst-day work even on VALID runs",
    )
    p.add_argument(
        "--exclude-run",
        action="append",
        default=[],
        help="Run name to mark partial/exclude from primary (repeatable), e.g. run_6",
    )
    return p.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> int:
    args = parse_args(argv)
    out_path = Path(args.out) if args.out else None
    configure(
        args.sim_id,
        strategy_version=args.strategy_version,
        out_json=out_path,
    )
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    prices = PriceCache(ROOT / "data")
    prices.load_fx()

    run_names = discover_run_names()
    if not run_names:
        print(f"No runs under {SNAP_ROOT}")
        return 1

    exclude = set(args.exclude_run)
    print(f"SIM_ID={SIM_ID} strategy_context={STRATEGY_VERSION} runs={run_names}")
    csv_all = csv_rows_for_sim()
    csv_by_run: Dict[str, Dict[str, Any]] = {}
    for row in csv_all:
        rid = row.get("run_id") or row.get("run")
        if rid is not None:
            csv_by_run[f"run_{int(rid)}"] = row

    integrity_map: Dict[str, Any] = {}
    runs_out: Dict[str, Any] = {}
    rows_cache: Dict[str, List[Dict[str, Any]]] = {}

    for run_name in run_names:
        rows = load_run_snapshots(run_name)
        rows_cache[run_name] = rows
        integrity_map[run_name] = integrity_scan_run(run_name, rows)
        print(
            f"Integrity {run_name}: {integrity_map[run_name]['verdict']} "
            f"(fx_bad={integrity_map[run_name]['fx_us_eq_1']}, "
            f"max_eq={integrity_map[run_name]['max_equity']:.3e})"
        )

    valid_names = [
        n
        for n in run_names
        if integrity_map[n]["verdict"] == "VALID_ALPHA_SAMPLE" and n not in exclude
    ]
    primary = valid_names[0] if valid_names else None
    # Prefer the VALID run with worst CSV excess vs VOO as primary pathology focus.
    if valid_names and csv_by_run:
        scored: List[Tuple[float, str]] = []
        for n in valid_names:
            meta = csv_by_run.get(n) or {}
            try:
                tr = float(meta.get("total_return") or 0)
                vr = float(meta.get("voo_return") or 0)
                scored.append((tr - vr, n))
            except (TypeError, ValueError):
                scored.append((0.0, n))
        scored.sort(key=lambda x: x[0])
        primary = scored[0][1]

    meta_state, hist_state = load_state()
    for run_name in run_names:
        rows = rows_cache[run_name]
        partial = run_name in exclude
        if not rows and run_name in exclude and hist_state:
            rows = hist_state
        usable = integrity_map[run_name]["verdict"] == "VALID_ALPHA_SAMPLE"
        deep = (not args.shallow) and usable and not partial
        runs_out[run_name] = analyze_run(
            run_name,
            rows,
            prices,
            deep=deep,
            integrity=integrity_map[run_name],
            csv_meta=csv_by_run.get(run_name)
            or ({"metadata": meta_state} if partial else None),
            partial=partial,
        )

    report: Dict[str, Any] = {
        "generated_at": pd.Timestamp.now(tz="Asia/Seoul").isoformat(),
        "simulation_id": SIM_ID,
        "strategy_version_context": STRATEGY_VERSION,
        "primary_alpha_run": primary,
        "valid_runs": valid_names,
        "excluded_runs": sorted(exclude),
        "integrity": integrity_map,
        "runs": runs_out,
        "backlog": build_cross_run_backlog(integrity_map, runs_out),
        "notes": [
            "Hypotheses use event + forward price paths only.",
            "Premature-stop / early-bounce what-ifs are look-ahead diagnostics, not actionable filters.",
            "INVALID_ALPHA_SAMPLE runs are excluded from alpha conclusions.",
            "Benchmark = snapshot benchmark_price (VOO Close).",
            "Reset framing: do not attribute outcomes to entry_gate without a dedicated S0 A/B.",
        ],
    }

    with open(OUT_JSON, "w", encoding="utf-8") as fh:
        json.dump(report, fh, ensure_ascii=False, indent=2, default=str)
    print(f"Wrote {OUT_JSON}")

    if primary:
        print(f"\n=== PRIMARY ({primary}) HYPOTHESES ===")
        for h in (runs_out.get(primary) or {}).get("hypotheses") or []:
            print(f"[{h['impact']}/{h['confidence']}] {h['id']}")
            print(f"  {h['statement'][:220]}...")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
