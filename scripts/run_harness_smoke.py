"""
End-to-end smoke harness: engine + logic on Mock fixtures only.

Patches FX loader so Backtester never hits yfinance.

Usage (from repo root):
    python scripts/setup_mock_universe.py
    python scripts/run_harness_smoke.py
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tests.harness import (  # noqa: E402
    ensure_fixtures,
    harness_date_window,
    mock_fx,
    mock_master_list,
    mock_storage,
)

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
logger = logging.getLogger("harness.smoke")


def main() -> int:
    ensure_fixtures()
    storage = mock_storage()
    master = mock_master_list()
    start, end = harness_date_window()
    usdkrw, jpykrw, hkdkrw = mock_fx()

    logger.info("Fixtures OK | tickers=%d | window=%s -> %s", len(master), start.date(), end.date())

    # --- Logic-only checks ---
    from src.logic.universe import UniverseSimulator
    from src.logic.analysis import FMSCalculator

    sim = UniverseSimulator(storage)
    universe = sim.get_valid_universe(end, master)
    logger.info("UniverseSimulator valid count on %s: %d", end.date(), len(universe))

    data_map = {}
    for t in set(universe) | set(master[:3]):
        df = storage.load_data(t)
        if df is not None:
            data_map[t] = df[df.index <= end]

    fms_df = FMSCalculator.calculate_fms(
        data_map,
        fx_usdkrw=usdkrw,
        fx_jpykrw=jpykrw,
        fx_hkdkrw=hkdkrw,
        reference_tickers=set(),
    )
    logger.info("FMS rows: %d", 0 if fms_df is None else len(fms_df))

    # --- Engine mini-run (FX patched) ---
    from src.engine.backtester import Backtester

    with patch(
        "src.engine.backtester.load_fx_for_fms",
        return_value=(usdkrw, jpykrw, hkdkrw),
    ):
        bt = Backtester(
            start_date=start,
            end_date=end,
            initial_capital=300_000_000,
            storage=storage,
            simulation_id="harness_smoke",
            run_id=0,
        )
        bt.set_master_list(master)
        # Divert snapshot I/O away from production logs layout noise if needed
        bt.log_dir = str(ROOT / "tests" / "fixtures" / "logs")
        bt.snapshot_dir = str(Path(bt.log_dir) / "snapshots")
        Path(bt.snapshot_dir).mkdir(parents=True, exist_ok=True)
        bt.state_file = str(Path(bt.log_dir) / "simulation_state.json")
        bt.run()

    logger.info(
        "Backtester smoke finished | cash=%.0f | positions=%d | history_days=%d",
        bt.cash,
        len(bt.positions),
        len(bt.history),
    )
    logger.info("HARNESS SMOKE PASS (no DataFetcher / network)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
