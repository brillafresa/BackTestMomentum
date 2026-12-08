"""
Synthetic multi-market trend world for Step 3B harnesses (no network).

Strong US / KR / HK uptrends (high FMS -> real ACCUM buys), one US crash (hard stop,
universe exit while held), and one fading name (trend exit). Written to a throwaway
``StorageManager`` directory so cache builders can reopen it by path.

How to run (indirect)::

    python -m pytest tests/test_fms_cache_replay.py tests/test_backtester_ledger.py -q
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

from src.data.storage import StorageManager

WORLD_START = "2023-01-02"
WORLD_END = "2024-09-30"
# Mini backtest window (inside the world, after >=200 sessions of warm-up).
BT_START = pd.Timestamp("2024-05-01")
BT_END = pd.Timestamp("2024-07-31")
CRASH_START = pd.Timestamp("2024-06-10")

# sym: (p0, daily drift, daily sigma, volume, kind)
_SPECS: Dict[str, Tuple[float, float, float, float, str]] = {
    "VOO": (380.0, 0.0006, 0.009, 4_000_000.0, "plain"),
    "QQQ": (300.0, 0.0008, 0.012, 3_000_000.0, "plain"),
    "IAU": (35.0, 0.0002, 0.008, 2_000_000.0, "plain"),
    "102110.KS": (30_000.0, 0.0004, 0.010, 500_000.0, "plain"),
    "US_UP1": (40.0, 0.0040, 0.016, 2_000_000.0, "plain"),
    "US_UP2": (25.0, 0.0035, 0.020, 1_500_000.0, "plain"),
    "US_CRASH": (60.0, 0.0045, 0.015, 1_200_000.0, "crash"),
    "US_FADE": (30.0, 0.0038, 0.014, 900_000.0, "fade"),
    "US_FLAT": (50.0, 0.0001, 0.010, 800_000.0, "plain"),
    "005930.KS": (60_000.0, 0.0030, 0.015, 1_000_000.0, "plain"),
    "035420.KS": (180_000.0, 0.0028, 0.018, 400_000.0, "plain"),
    "0700.HK": (300.0, 0.0030, 0.017, 900_000.0, "plain"),
}


def _fx(bdays: pd.DatetimeIndex, rng: np.random.Generator) -> Tuple[pd.Series, pd.Series, pd.Series]:
    usd = pd.Series(1300.0 + np.cumsum(rng.normal(0.0, 2.0, len(bdays))), index=bdays)
    jpy = pd.Series(9.5 + np.cumsum(rng.normal(0.0, 0.01, len(bdays))), index=bdays)
    hkd = pd.Series(166.0 + np.cumsum(rng.normal(0.0, 0.2, len(bdays))), index=bdays)
    return usd, jpy, hkd


def build_trend_world(root: Path) -> Tuple[StorageManager, List[str], Tuple[pd.Series, pd.Series, pd.Series]]:
    """Write the world under ``root`` and return ``(storage, master_list, (usd, jpy, hkd))``."""
    rng = np.random.default_rng(31415)
    bdays = pd.bdate_range(WORLD_START, WORLD_END)
    fx = _fx(bdays, rng)
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    storage = StorageManager(data_dir=str(root))
    kr_holidays = {pd.Timestamp("2024-05-06"), pd.Timestamp("2024-06-06")}
    hk_holidays = {pd.Timestamp("2024-05-15"), pd.Timestamp("2024-07-01")}
    us_holidays = {pd.Timestamp("2024-05-27"), pd.Timestamp("2024-07-04")}

    for sym, (p0, mu, sig, vol, kind) in _SPECS.items():
        u = sym.upper()
        hol = kr_holidays if u.endswith(".KS") else hk_holidays if u.endswith(".HK") else us_holidays
        idx = pd.DatetimeIndex([d for d in bdays if d not in hol])
        drift = np.full(len(idx), mu)
        if kind == "crash":
            c = int(np.searchsorted(idx, CRASH_START))
            drift[c : c + 6] = -0.05
            drift[c + 6 :] = -0.002
        elif kind == "fade":
            c = int(np.searchsorted(idx, pd.Timestamp("2024-05-20")))
            drift[c:] = -0.004
        rets = drift + rng.normal(0.0, sig, len(idx))
        close = p0 * np.exp(np.cumsum(rets))
        open_p = close * np.exp(rng.normal(0.0, 0.004, len(idx)))
        high_p = np.maximum(open_p, close) * (1.0 + np.abs(rng.normal(0.004, 0.004, len(idx))))
        low_p = np.minimum(open_p, close) * (1.0 - np.abs(rng.normal(0.004, 0.004, len(idx))))
        df = pd.DataFrame(
            {
                "Open": open_p,
                "High": high_p,
                "Low": low_p,
                "Close": close,
                "Adj Close": close,
                "Volume": np.full(len(idx), vol),
            },
            index=idx,
        )
        storage.save_data(sym, df)
    return storage, sorted(_SPECS), fx
