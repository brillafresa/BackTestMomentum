"""
US listed equity symbols for the backtest master list.

Sources (NASDAQ Official Stock Guide — pipe-delimited, daily updated):
  - https://www.nasdaqtrader.com/dynamic/SymDir/nasdaqlisted.txt
  - https://www.nasdaqtrader.com/dynamic/SymDir/otherlisted.txt

These files list NASDAQ and other US exchange issues. We exclude Test Issue = Y
and footer lines. For NYSE/AMEX rows we prefer the ``NASDAQ Symbol`` column when
present (e.g. preferreds as ABR-D for yfinance) else ``ACT Symbol``.

This replaces ad-hoc Finviz snapshot CSVs: the simulation still applies
``UniverseSimulator`` filters per simulation day; this file is only the
broad US eligibility pool (see README / STRATEGY_DESCRIPTION).
"""

from __future__ import annotations

import urllib.request
from pathlib import Path
from typing import List, Optional, Set, Tuple

NASDAQ_LISTED_URL = "https://www.nasdaqtrader.com/dynamic/SymDir/nasdaqlisted.txt"
OTHER_LISTED_URL = "https://www.nasdaqtrader.com/dynamic/SymDir/otherlisted.txt"


def _http_get_text(url: str, timeout: float = 60.0) -> str:
    req = urllib.request.Request(url, headers={"User-Agent": "BackTestMomentum/1.0"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        raw = resp.read()
    return raw.decode("utf-8", errors="replace")


def _parse_nasdaq_listed(content: str) -> Set[str]:
    out: Set[str] = set()
    for line in content.splitlines():
        line = line.strip()
        if not line or "|" not in line or line.startswith("File Creation Time:"):
            continue
        parts = line.split("|")
        if len(parts) < 4:
            continue
        if parts[0].upper() == "SYMBOL":
            continue
        sym = parts[0].strip()
        test_issue = parts[3].strip().upper()
        if test_issue == "Y":
            continue
        if sym:
            out.add(sym)
    return out


def _parse_other_listed(content: str) -> Set[str]:
    out: Set[str] = set()
    for line in content.splitlines():
        line = line.strip()
        if not line or "|" not in line or line.startswith("File Creation Time:"):
            continue
        parts = line.split("|")
        if len(parts) < 8:
            continue
        if parts[0].upper() == "ACT SYMBOL":
            continue
        act = parts[0].strip()
        test_issue = parts[6].strip().upper()
        if test_issue == "Y":
            continue
        nasdaq_sym = parts[7].strip()
        sym = nasdaq_sym if nasdaq_sym else act
        if sym:
            out.add(sym)
    return out


def fetch_us_listed_symbols() -> Tuple[List[str], int]:
    """
    Download and merge NASDAQ + other US listings.

    Returns:
        (sorted unique symbols, count)
    """
    nasdaq_raw = _http_get_text(NASDAQ_LISTED_URL)
    other_raw = _http_get_text(OTHER_LISTED_URL)
    merged = _parse_nasdaq_listed(nasdaq_raw) | _parse_other_listed(other_raw)
    symbols = sorted(merged)
    return symbols, len(symbols)


def write_screened_universe_csv(
    output_path: Path,
    symbols: Optional[List[str]] = None,
) -> Tuple[int, str]:
    """
    Write ``universe/screened_universe.csv`` with a single ``Symbol`` column.

    If ``symbols`` is None, fetches from NASDAQ Trader.
    """
    import pandas as pd

    if symbols is None:
        symbols, _n = fetch_us_listed_symbols()

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame({"Symbol": sorted(set(symbols))})
    df.to_csv(output_path, index=False)
    return len(df), "nasdaq + otherlisted (Test Issue Y excluded)"


def main() -> int:
    import argparse

    parser = argparse.ArgumentParser(
        description="Build universe/screened_universe.csv from NASDAQ Trader US listings."
    )
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        default=Path("universe/screened_universe.csv"),
        help="Output CSV path (default: universe/screened_universe.csv)",
    )
    args = parser.parse_args()
    n, src = write_screened_universe_csv(args.output)
    print(f"Wrote {n} symbols ({src}) -> {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
