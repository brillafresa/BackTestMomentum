"""
One-shot initial portfolio snapshot (auto-on when default JSON exists).

Activation (``resolve_snapshot_path``):
  1. ``INITIAL_SNAPSHOT_PATH`` in {none, off, 0, false} → disabled
  2. else non-empty env path → that file
  3. else ``config/initial_snapshot_20260101.json`` if present → auto-on
  4. else inactive (production INITIAL_SEED path)

Harness: ``tests/test_initial_snapshot.py`` (Mock storage; no live fetch).
"""

from __future__ import annotations

import json
import logging
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import pandas as pd

from src.logic.strategy import (
    ActionStatus,
    BuyLot,
    Position,
    PositionStatus,
    StrategyEngine,
)

logger = logging.getLogger(__name__)

DEFAULT_SNAPSHOT_PATH = Path("config") / "initial_snapshot_20260101.json"
_DISABLE_TOKENS = frozenset({"none", "off", "0", "false"})

REQUIRED_HOLDING_KEYS = (
    "ticker",
    "ccy",
    "shares",
    "avg_price",
    "ref_px_20260101",
)


@dataclass
class SnapshotHolding:
    ticker: str
    ccy: str
    shares: int
    avg_price: float
    ref_px: float
    name: str = ""


@dataclass
class InitialSnapshot:
    path: str
    asof: pd.Timestamp
    initial_cash_krw: float
    initial_capital: float
    holdings: List[SnapshotHolding]
    ticker_map: Dict[str, str] = field(default_factory=dict)

    def resolved_tickers(self) -> List[str]:
        return [h.ticker for h in self.holdings]


def resolve_snapshot_path(
    env: Optional[Dict[str, str]] = None,
    *,
    default_path: Path = DEFAULT_SNAPSHOT_PATH,
) -> Optional[str]:
    """Return snapshot file path to load, or None if inactive."""
    mapping = env if env is not None else os.environ
    raw = (mapping.get("INITIAL_SNAPSHOT_PATH") or "").strip()
    if raw:
        if raw.lower() in _DISABLE_TOKENS:
            return None
        return raw
    if Path(default_path).is_file():
        return str(Path(default_path))
    return None


def load_snapshot_file(path: str | Path) -> InitialSnapshot:
    """Load and validate snapshot JSON. Raises ``ValueError`` on bad schema."""
    p = Path(path)
    if not p.is_file():
        raise ValueError(f"initial snapshot not found: {p}")
    raw = json.loads(p.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError("initial snapshot root must be an object")

    asof_s = raw.get("asof")
    if not asof_s:
        raise ValueError("initial snapshot missing 'asof'")
    asof = pd.Timestamp(asof_s).normalize()

    try:
        cash = float(raw["initial_cash_krw"])
        capital = float(raw["initial_capital"])
    except (KeyError, TypeError, ValueError) as e:
        raise ValueError(f"initial snapshot cash/capital invalid: {e}") from e
    if capital <= 0:
        raise ValueError("initial_capital must be > 0")

    ticker_map_raw = raw.get("ticker_map") or {}
    if not isinstance(ticker_map_raw, dict):
        raise ValueError("ticker_map must be an object")
    ticker_map = {
        str(k): str(v) for k, v in ticker_map_raw.items() if str(k) and str(v)
    }

    rows = raw.get("holdings")
    if not isinstance(rows, list) or not rows:
        raise ValueError("initial snapshot holdings must be a non-empty list")

    holdings: List[SnapshotHolding] = []
    seen: set = set()
    for i, row in enumerate(rows):
        if not isinstance(row, dict):
            raise ValueError(f"holdings[{i}] must be an object")
        for key in REQUIRED_HOLDING_KEYS:
            if key not in row:
                raise ValueError(f"holdings[{i}] missing '{key}'")
        src_ticker = str(row["ticker"]).strip()
        ticker = ticker_map.get(src_ticker, src_ticker)
        if ticker in seen:
            raise ValueError(f"duplicate ticker after map: {ticker}")
        seen.add(ticker)
        shares = int(row["shares"])
        if shares <= 0:
            raise ValueError(f"holdings[{i}] shares must be > 0")
        holdings.append(
            SnapshotHolding(
                ticker=ticker,
                ccy=str(row["ccy"]).strip().upper(),
                shares=shares,
                avg_price=float(row["avg_price"]),
                ref_px=float(row["ref_px_20260101"]),
                name=str(row.get("name") or ""),
            )
        )

    return InitialSnapshot(
        path=str(p),
        asof=asof,
        initial_cash_krw=cash,
        initial_capital=capital,
        holdings=holdings,
        ticker_map=ticker_map,
    )


def report_missing_tickers(
    tickers: Sequence[str],
    *,
    storage: Any = None,
    data_dir: str | Path = "data",
) -> List[str]:
    missing: List[str] = []
    data_path = Path(data_dir)
    for t in tickers:
        if storage is not None and hasattr(storage, "exists"):
            if storage.exists(t):
                continue
            missing.append(t)
            continue
        if (data_path / f"{t}.parquet").is_file():
            continue
        missing.append(t)
    return missing


def _hwm_from_frame(
    df: Optional[pd.DataFrame], asof: pd.Timestamp, ref_px: float
) -> float:
    if df is None or df.empty or "Close" not in df.columns:
        return float(ref_px)
    idx = pd.DatetimeIndex(df.index).normalize()
    mask = idx <= pd.Timestamp(asof).normalize()
    closes = df.loc[mask, "Close"].astype(float).dropna()
    if closes.empty:
        return float(ref_px)
    window = closes.iloc[-3:] if len(closes) >= 3 else closes
    med = float(window.median())
    if med != med or med <= 0:
        return float(ref_px)
    return med


def _seed_ref_px_bar(
    storage: Any, ticker: str, asof: pd.Timestamp, ref_px: float
) -> None:
    """Single-session bar so MTM uses ``ref_px`` when live history is missing."""
    px = float(ref_px)
    ts = pd.Timestamp(asof).normalize()
    df = pd.DataFrame(
        {
            "Open": [px],
            "High": [px],
            "Low": [px],
            "Close": [px],
            "Adj Close": [px],
            "Volume": [0],
        },
        index=pd.DatetimeIndex([ts]),
    )
    storage.save_data(ticker, df)
    logger.warning(
        "Seeded ref_px bar for %s at %s Close=%.4f (no local/fetched history)",
        ticker,
        ts.date(),
        px,
    )


def build_positions_from_snapshot(
    snapshot: InitialSnapshot,
    *,
    storage: Any = None,
    strategy: Optional[StrategyEngine] = None,
    seed_missing_ref_bars: bool = True,
) -> Tuple[Dict[str, Position], List[str]]:
    """
    Build ACCUM positions. Returns ``(positions, missing_before_seed)``.

    When ``seed_missing_ref_bars`` and storage is set, tickers still missing
    after load get a one-bar ``ref_px`` frame (never maps AXIA-PC → AXIA).
    """
    _ = strategy
    missing = report_missing_tickers(snapshot.resolved_tickers(), storage=storage)
    if missing:
        logger.warning(
            "Initial snapshot missing local price data for %s ticker(s): %s",
            len(missing),
            ", ".join(missing),
        )
        if seed_missing_ref_bars and storage is not None:
            by_ticker = {h.ticker: h for h in snapshot.holdings}
            for t in missing:
                h = by_ticker.get(t)
                if h is not None:
                    _seed_ref_px_bar(storage, t, snapshot.asof, h.ref_px)

    positions: Dict[str, Position] = {}
    lot_date = pd.Timestamp(snapshot.asof).normalize()
    for h in snapshot.holdings:
        df = None
        if storage is not None and hasattr(storage, "load_data"):
            try:
                df = storage.load_data(h.ticker)
            except Exception:
                df = None
        hwm = _hwm_from_frame(df, snapshot.asof, h.ref_px)
        avg = float(h.avg_price)
        shares = int(h.shares)
        positions[h.ticker] = Position(
            ticker=h.ticker,
            shares=shares,
            avg_price=avg,
            total_invested=avg * shares,
            highest_3d_median=float(hwm),
            status=PositionStatus.ACCUMULATING,
            in_action=ActionStatus.HOLD,
            lots=[BuyLot(date=lot_date, price=avg, shares=shares)],
        )
    return positions, missing


def snapshot_kwargs_from_env_or_default(
    env: Optional[Dict[str, str]] = None,
) -> Optional[Dict[str, Any]]:
    """
    If a snapshot path resolves, return Backtester kwargs.

    Only ``initial_snapshot_path`` + ``seed_symbols=[]``. Capital/cash are applied
    inside ``Backtester`` from the JSON (do not pass ``initial_capital`` here —
    ``MonteCarloRunner`` already sets that kwarg and a duplicate raises TypeError).
    """
    path = resolve_snapshot_path(env)
    if not path:
        return None
    # Validate file early so callers fail before the run loop.
    load_snapshot_file(path)
    return {
        "initial_snapshot_path": str(Path(path)),
        "seed_symbols": [],
    }
