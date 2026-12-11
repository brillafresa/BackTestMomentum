"""
Harness: one-shot initial portfolio snapshot (file auto-on / env disable).

Purpose
-------
- ``resolve_snapshot_path``: default JSON auto-on; ``INITIAL_SNAPSHOT_PATH=none`` off
- Backtester: cash ≠ capital, seed skipped, ACCUM + HWM / ref_px
- Never map AXIA-PC → AXIA

How to run
----------
    python -m pytest tests/test_initial_snapshot.py -q
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from src.engine.backtester import Backtester
from src.logic.initial_snapshot import (
    build_positions_from_snapshot,
    load_snapshot_file,
    report_missing_tickers,
    resolve_snapshot_path,
    snapshot_kwargs_from_env_or_default,
)
from src.logic.strategy import PositionStatus
from src.main import backtester_kwargs_for, parse_run_args


class MemStorage:
    def __init__(self, frames: dict | None = None):
        self._frames = dict(frames or {})

    def exists(self, ticker: str) -> bool:
        return ticker in self._frames

    def load_data(self, ticker: str):
        return self._frames.get(ticker)

    def save_data(self, ticker: str, df: pd.DataFrame) -> None:
        self._frames[ticker] = df


def _mini_snapshot(path: Path) -> Path:
    doc = {
        "asof": "2026-01-01",
        "initial_cash_krw": 40776.0,
        "initial_capital": 278_128_423.0,
        "ticker_map": {},
        "holdings": [
            {
                "ticker": "VOO",
                "ccy": "USD",
                "shares": 24,
                "avg_price": 558.7676,
                "ref_px_20260101": 627.13,
                "name": "VOO",
            },
            {
                "ticker": "AXIA-PC",
                "ccy": "USD",
                "shares": 34,
                "avg_price": 8.9194,
                "ref_px_20260101": 8.62,
                "name": "AXIA preferred C",
            },
        ],
    }
    path.write_text(json.dumps(doc), encoding="utf-8")
    return path


def test_resolve_auto_on_and_disable(tmp_path, monkeypatch):
    snap = _mini_snapshot(tmp_path / "initial_snapshot_20260101.json")
    assert resolve_snapshot_path({}, default_path=snap) == str(snap)
    assert resolve_snapshot_path(
        {"INITIAL_SNAPSHOT_PATH": "none"}, default_path=snap
    ) is None
    assert resolve_snapshot_path(
        {"INITIAL_SNAPSHOT_PATH": "OFF"}, default_path=snap
    ) is None
    other = tmp_path / "other.json"
    _mini_snapshot(other)
    assert resolve_snapshot_path(
        {"INITIAL_SNAPSHOT_PATH": str(other)}, default_path=snap
    ) == str(other)
    missing = tmp_path / "nope.json"
    assert resolve_snapshot_path({}, default_path=missing) is None


def test_snapshot_kwargs_respects_disable(tmp_path, monkeypatch):
    snap = _mini_snapshot(tmp_path / "config_snap.json")
    monkeypatch.setenv("INITIAL_SNAPSHOT_PATH", "none")
    # With disable token, even a real default file must not activate via env helper
    # when resolve sees none — helper uses env first.
    assert snapshot_kwargs_from_env_or_default() is None

    monkeypatch.delenv("INITIAL_SNAPSHOT_PATH", raising=False)
    # Auto-on only if default path exists; point cwd-relative default via monkeypatch
    monkeypatch.chdir(tmp_path)
    cfg = tmp_path / "config"
    cfg.mkdir()
    _mini_snapshot(cfg / "initial_snapshot_20260101.json")
    kw = snapshot_kwargs_from_env_or_default()
    assert kw is not None
    assert kw["seed_symbols"] == []
    assert "initial_snapshot_path" in kw
    assert "initial_capital" not in kw  # applied inside Backtester; avoid MC double-kw


def test_build_positions_hwm_and_ref_seed(tmp_path):
    snap_path = _mini_snapshot(tmp_path / "snap.json")
    snap = load_snapshot_file(snap_path)
    idx = pd.bdate_range("2025-12-26", periods=5)
    storage = MemStorage(
        {
            "VOO": pd.DataFrame(
                {
                    "Open": [600.0] * 5,
                    "High": [610.0] * 5,
                    "Low": [590.0] * 5,
                    "Close": [602.0, 612.0, 622.0, 628.0, 631.0],
                    "Volume": [1e6] * 5,
                },
                index=idx,
            )
        }
    )
    missing = report_missing_tickers(snap.resolved_tickers(), storage=storage)
    assert missing == ["AXIA-PC"]
    positions, miss = build_positions_from_snapshot(snap, storage=storage)
    assert miss == ["AXIA-PC"]
    assert "AXIA" not in positions
    assert positions["VOO"].status == PositionStatus.ACCUMULATING
    assert positions["VOO"].highest_3d_median == pytest.approx(
        float(pd.Series([622.0, 628.0, 631.0]).median())
    )
    # AXIA-PC seeded with ref_px bar
    assert storage.exists("AXIA-PC")
    assert float(storage.load_data("AXIA-PC")["Close"].iloc[-1]) == pytest.approx(8.62)
    assert positions["AXIA-PC"].highest_3d_median == pytest.approx(8.62)


def test_backtester_applies_snapshot(tmp_path):
    snap_path = _mini_snapshot(tmp_path / "snap.json")
    idx = pd.bdate_range("2025-12-26", periods=5)
    storage = MemStorage(
        {
            "VOO": pd.DataFrame(
                {
                    "Open": [600.0] * 5,
                    "High": [610.0] * 5,
                    "Low": [590.0] * 5,
                    "Close": [605.0, 610.0, 615.0, 620.0, 625.0],
                    "Volume": [1e6] * 5,
                },
                index=idx,
            )
        }
    )
    bt = Backtester(
        "2026-01-01",
        "2026-01-05",
        initial_capital=300_000_000.0,
        storage=storage,
        initial_snapshot_path=str(snap_path),
        write_snapshots=False,
        write_state=False,
        log_dir=str(tmp_path / "logs"),
        strategy_preset="legacy_v125",
    )
    assert bt.seed_symbols == []
    assert bt.cash == pytest.approx(40776.0)
    assert bt.initial_capital == pytest.approx(278_128_423.0)
    assert len(bt.positions) == 2
    assert bt._fms_meta.get("initial_snapshot_asof") == "2026-01-01"
    assert "initial_snapshot_path" in bt.run_meta


def test_default_backtester_unchanged(tmp_path):
    bt = Backtester(
        "2024-11-01",
        "2024-11-05",
        write_snapshots=False,
        write_state=False,
        log_dir=str(tmp_path / "logs"),
        strategy_preset="legacy_v125",
    )
    assert bt.initial_snapshot_path is None
    assert bt.seed_symbols == ["VOO", "QQQ", "IAU", "102110.KS"]
    assert bt.cash == bt.initial_capital == 300_000_000.0


def test_backtester_kwargs_merges_when_auto(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    cfg = tmp_path / "config"
    cfg.mkdir()
    _mini_snapshot(cfg / "initial_snapshot_20260101.json")
    monkeypatch.delenv("INITIAL_SNAPSHOT_PATH", raising=False)
    args = parse_run_args([])
    kw = backtester_kwargs_for(args)
    assert kw["seed_symbols"] == []
    assert "initial_snapshot_path" in kw

    monkeypatch.setenv("INITIAL_SNAPSHOT_PATH", "none")
    assert backtester_kwargs_for(args) is None


def test_repo_snapshot_71_and_no_axia_common_map():
    repo = Path(__file__).resolve().parents[1]
    path = repo / "config" / "initial_snapshot_20260101.json"
    if not path.is_file():
        pytest.skip("repo snapshot not present")
    snap = load_snapshot_file(path)
    assert len(snap.holdings) == 71
    assert snap.initial_cash_krw == 40776.0
    assert snap.initial_capital == 278_128_423.0
    assert all(h.ticker != "AXIA" for h in snap.holdings)
    assert any(h.ticker == "AXIA-PC" for h in snap.holdings)
