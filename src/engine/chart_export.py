"""
End-of-run chart snapshots for overnight review (growth + portfolio).

Purpose
-------
After each Monte Carlo / backtest turn finishes, write static charts under
``logs/chart_snapshots/<simulation_id>/run_<N>/`` so the operator can open
PNG (or HTML fallback) without keeping Streamlit focused.

How to use
----------
Called automatically from ``MonteCarloRunner`` after ``Backtester.run()``.
Manual::

    from src.engine.chart_export import export_run_charts
    export_run_charts(history, metadata, log_dir="logs")
"""

from __future__ import annotations

import logging
import os
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

logger = logging.getLogger(__name__)


def _history_frame(
    history: List[Dict[str, Any]],
    initial_capital: float,
) -> pd.DataFrame:
    df = pd.DataFrame(history)
    if df.empty:
        return df
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values("date")
    df["strategy_return"] = (df["equity"].astype(float) / float(initial_capital)) - 1.0
    df["strategy_index"] = (1.0 + df["strategy_return"]) * 100.0
    if "benchmark_price" in df.columns and df["benchmark_price"].notnull().any():
        first_idx = df["benchmark_price"].first_valid_index()
        if first_idx is not None:
            base = float(df.loc[first_idx, "benchmark_price"])
            if base > 0:
                df["voo_return"] = (df["benchmark_price"].astype(float) / base) - 1.0
                df["voo_index"] = (1.0 + df["voo_return"]) * 100.0
    return df


def build_growth_figure(
    history: List[Dict[str, Any]],
    metadata: Optional[Dict[str, Any]] = None,
) -> Optional[go.Figure]:
    """Growth curve (Base 100, log y) + optional VOO — no live VIX fetch."""
    meta = metadata or {}
    initial = float(meta.get("initial_capital", 300_000_000))
    df = _history_frame(history, initial)
    if df.empty:
        return None

    fig = make_subplots(specs=[[{"secondary_y": False}]])
    fig.add_trace(
        go.Scatter(
            x=df["date"],
            y=df["strategy_index"],
            mode="lines",
            name="전략 (Base 100)",
        )
    )
    if "voo_index" in df.columns:
        fig.add_trace(
            go.Scatter(
                x=df["date"],
                y=df["voo_index"],
                mode="lines",
                name="VOO (Base 100)",
                line=dict(dash="dot"),
            )
        )

    sim = meta.get("simulation_id", "")
    run_id = meta.get("run_id", "")
    title = f"성장 곡선 (Log) | sim={sim} run={run_id}"
    fig.update_layout(
        title=title,
        height=480,
        margin=dict(l=40, r=20, t=50, b=40),
        hovermode="x unified",
    )
    fig.update_yaxes(title_text="Base 100 (Log)", type="log")
    start = meta.get("start_date")
    end = meta.get("end_date")
    if start and end:
        fig.update_xaxes(range=[start, end])
    return fig


def build_portfolio_figure(
    history: List[Dict[str, Any]],
    metadata: Optional[Dict[str, Any]] = None,
) -> Optional[go.Figure]:
    """Stacked area of cash + holdings mark KRW over time."""
    meta = metadata or {}
    records: List[Dict[str, Any]] = []
    for day_rec in history:
        d = day_rec.get("date")
        records.append(
            {
                "date": d,
                "ticker": "현금(Cash)",
                "value": float(day_rec.get("cash", 0) or 0),
            }
        )
        for h in day_rec.get("holdings", []) or []:
            records.append(
                {
                    "date": d,
                    "ticker": h.get("ticker", "?"),
                    "value": float(h.get("invested", 0) or 0),
                }
            )
    if not records:
        return None

    df = pd.DataFrame(records)
    df["date"] = pd.to_datetime(df["date"])
    sim = meta.get("simulation_id", "")
    run_id = meta.get("run_id", "")
    fig = px.area(
        df,
        x="date",
        y="value",
        color="ticker",
        title=f"포트폴리오 구성 | sim={sim} run={run_id}",
        line_group="ticker",
    )
    fig.update_layout(
        height=480,
        margin=dict(l=40, r=20, t=50, b=40),
        showlegend=False,
    )
    start = meta.get("start_date")
    end = meta.get("end_date")
    if start and end:
        fig.update_xaxes(range=[start, end])
    return fig


def _write_figure(
    fig: go.Figure,
    path_stem: str,
) -> Tuple[Optional[str], Optional[str]]:
    """
    Write ``path_stem.html`` always; ``path_stem.png`` when kaleido works.
    Returns (png_path_or_None, html_path_or_None).
    """
    html_path = f"{path_stem}.html"
    png_path = f"{path_stem}.png"
    html_ok: Optional[str] = None
    png_ok: Optional[str] = None
    try:
        fig.write_html(html_path, include_plotlyjs="cdn")
        html_ok = html_path
    except Exception as e:
        logger.error("Failed to write chart HTML %s: %s", html_path, e)
    try:
        fig.write_image(png_path, width=1200, height=500, scale=2)
        png_ok = png_path
    except Exception as e:
        # kaleido missing or render failure — HTML still usable
        logger.warning(
            "PNG chart export skipped (%s). Install kaleido for PNG: pip install kaleido. Detail: %s",
            png_path,
            e,
        )
    return png_ok, html_ok


def export_run_charts(
    history: List[Dict[str, Any]],
    metadata: Optional[Dict[str, Any]] = None,
    log_dir: str = "logs",
) -> Dict[str, Optional[str]]:
    """
    Write end-of-run growth + portfolio charts under
    ``{log_dir}/chart_snapshots/{simulation_id}/run_{run_id}/``.
    """
    meta = dict(metadata or {})
    if not history:
        return {}

    sim_id = str(meta.get("simulation_id") or "default")
    run_id = int(meta.get("run_id") or 1)
    out_dir = os.path.join(log_dir, "chart_snapshots", sim_id, f"run_{run_id}")
    os.makedirs(out_dir, exist_ok=True)

    written: Dict[str, Optional[str]] = {}
    growth = build_growth_figure(history, meta)
    if growth is not None:
        png, html = _write_figure(growth, os.path.join(out_dir, "growth"))
        written["growth_png"] = png
        written["growth_html"] = html

    portfolio = build_portfolio_figure(history, meta)
    if portfolio is not None:
        png, html = _write_figure(portfolio, os.path.join(out_dir, "portfolio"))
        written["portfolio_png"] = png
        written["portfolio_html"] = html

    if written:
        logger.info(
            "Chart snapshots written under %s (%s)",
            out_dir,
            ", ".join(f"{k}={v}" for k, v in written.items() if v),
        )
    return written
