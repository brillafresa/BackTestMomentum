"""
Generate isolated Mock universe + OHLCV + FX for harness tests.

Does NOT call DataFetcher / yfinance. Output lands under tests/fixtures/.

Usage (from repo root):
    python scripts/setup_mock_universe.py
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

FIXTURES = ROOT / "tests" / "fixtures"
UNIVERSE_DIR = FIXTURES / "universe"
OHLCV_DIR = FIXTURES / "ohlcv"
FX_DIR = FIXTURES / "fx"

# Deterministic mock universe (US + KR + HK), analogous to universe/*.csv
MOCK_US: List[Tuple[str, float, float]] = [
    # ticker, start_price, daily_drift
    ("MOCKA", 50.0, 0.0012),
    ("MOCKB", 80.0, 0.0008),
    ("MOCKC", 25.0, 0.0015),
    ("MOCKD", 120.0, 0.0005),
    ("TQQQ", 40.0, 0.0020),  # leveraged name — should be filtered by UniverseSimulator
]
MOCK_KR: List[Tuple[str, float, float]] = [
    ("000660.KS", 120_000.0, 0.0009),
    ("005930.KS", 70_000.0, 0.0006),
    ("035420.KQ", 180_000.0, 0.0010),
    ("102110.KS", 45_000.0, 0.0004),  # Backtester seed ETF
]
MOCK_HK: List[Tuple[str, float, float]] = [
    ("0700.HK", 300.0, 0.0007),  # Tencent-like
    ("0005.HK", 50.0, 0.0003),
]

# Seed ETFs injected by Backtester on day 0 (must exist in mock OHLCV)
MOCK_SEEDS: List[Tuple[str, float, float]] = [
    ("VOO", 400.0, 0.0004),
    ("QQQ", 350.0, 0.0005),
    ("IAU", 35.0, 0.0002),
]

N_DAYS = 260  # >200 for SMA200 eligibility in UniverseSimulator
SEED = 42


def _business_days(n: int) -> pd.DatetimeIndex:
    # Fixed window ending well before "today" so harness dates are stable.
    end = pd.Timestamp("2024-12-31")
    return pd.bdate_range(end=end, periods=n)


def synthesize_ohlcv(
    start_price: float,
    drift: float,
    dates: pd.DatetimeIndex,
    rng: np.random.Generator,
    base_volume: float = 800_000.0,
) -> pd.DataFrame:
    """Build a rising series that passes typical US screen thresholds when drift > 0."""
    noise = rng.normal(0.0, 0.008, size=len(dates))
    rets = drift + noise
    close = start_price * np.cumprod(1.0 + rets)
    open_ = np.roll(close, 1)
    open_[0] = start_price
    high = np.maximum(open_, close) * (1.0 + rng.uniform(0.0, 0.01, size=len(dates)))
    low = np.minimum(open_, close) * (1.0 - rng.uniform(0.0, 0.01, size=len(dates)))
    volume = base_volume * (1.0 + rng.uniform(-0.1, 0.2, size=len(dates)))
    return pd.DataFrame(
        {
            "Open": open_,
            "High": high,
            "Low": low,
            "Close": close,
            "Adj Close": close,
            "Volume": volume.astype(int),
        },
        index=dates,
    )


def write_universe_csvs() -> None:
    UNIVERSE_DIR.mkdir(parents=True, exist_ok=True)
    us_syms = [t for t, _, _ in MOCK_US] + [t for t, _, _ in MOCK_SEEDS]
    us = pd.DataFrame({"Symbol": us_syms})
    kr = pd.DataFrame({"Symbol": [t for t, _, _ in MOCK_KR]})
    hk = pd.DataFrame({"Symbol": [t for t, _, _ in MOCK_HK]})
    us.to_csv(UNIVERSE_DIR / "screened_universe.csv", index=False)
    kr.to_csv(UNIVERSE_DIR / "korean_universe.csv", index=False)
    hk.to_csv(UNIVERSE_DIR / "hongkong_universe.csv", index=False)


def write_ohlcv() -> Dict[str, Path]:
    OHLCV_DIR.mkdir(parents=True, exist_ok=True)
    dates = _business_days(N_DAYS)
    rng = np.random.default_rng(SEED)
    written: Dict[str, Path] = {}
    # Keep US/KR/SEED on the original RNG stream so fixture goldens stay stable.
    for ticker, start, drift in MOCK_US + MOCK_KR + MOCK_SEEDS:
        df = synthesize_ohlcv(start, drift, dates, rng)
        path = OHLCV_DIR / f"{ticker}.parquet"
        df.to_parquet(path, compression="snappy")
        written[ticker] = path
    rng_hk = np.random.default_rng(SEED + 7)
    for ticker, start, drift in MOCK_HK:
        df = synthesize_ohlcv(start, drift, dates, rng_hk)
        path = OHLCV_DIR / f"{ticker}.parquet"
        df.to_parquet(path, compression="snappy")
        written[ticker] = path
    return written


def write_fx(dates: pd.DatetimeIndex) -> None:
    FX_DIR.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED + 1)
    usdkrw = 1300.0 + np.cumsum(rng.normal(0.0, 1.5, size=len(dates)))
    usdjpy = 150.0 + np.cumsum(rng.normal(0.0, 0.05, size=len(dates)))
    jpykrw = usdkrw / usdjpy
    pd.Series(usdkrw, index=dates, name="USDKRW").to_frame().to_parquet(
        FX_DIR / "usdkrw.parquet"
    )
    pd.Series(jpykrw, index=dates, name="JPYKRW").to_frame().to_parquet(
        FX_DIR / "jpykrw.parquet"
    )
    # Separate stream so USDKRW/JPYKRW fixtures match pre-HK goldens.
    rng_hk = np.random.default_rng(SEED + 11)
    hkdusd = 7.80 + np.cumsum(rng_hk.normal(0.0, 0.002, size=len(dates)))
    hkdkrw = usdkrw / hkdusd
    pd.Series(hkdkrw, index=dates, name="HKDKRW").to_frame().to_parquet(
        FX_DIR / "hkdkrw.parquet"
    )


def generate(force: bool = False) -> None:
    """Idempotent fixture builder (safe to call from tests)."""
    marker = FIXTURES / ".generated"
    if marker.exists() and OHLCV_DIR.exists() and not force:
        print(f"Fixtures already present at {FIXTURES} (use --force to regenerate).")
        return

    FIXTURES.mkdir(parents=True, exist_ok=True)
    write_universe_csvs()
    written = write_ohlcv()
    write_fx(_business_days(N_DAYS))
    marker.write_text("generated by scripts/setup_mock_universe.py\n", encoding="utf-8")

    print(f"Mock universe CSVs -> {UNIVERSE_DIR}")
    print(f"Mock OHLCV Parquet  -> {OHLCV_DIR} ({len(written)} tickers)")
    print(f"Mock FX series      -> {FX_DIR}")
    print("Done. Harness may use StorageManager(data_dir=tests/fixtures/ohlcv).")


def main() -> None:
    parser = argparse.ArgumentParser(description="Build Mock fixtures for harness tests")
    parser.add_argument(
        "--force",
        action="store_true",
        help="Regenerate even if fixtures already exist",
    )
    args = parser.parse_args()
    generate(force=args.force)


if __name__ == "__main__":
    main()
