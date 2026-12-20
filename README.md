# Event-Driven Momentum Backtesting System

![Version](https://img.shields.io/badge/version-v2.1.0-blue)
![Python](https://img.shields.io/badge/python-3.8%2B-green)

A sophisticated backtesting system simulating a "Daily Installment Buying & Selling" strategy using Monte Carlo methods.

## Overview
This system backtests a momentum “daily installment” style strategy. **Highlights** (see `CHANGELOG.md` for versions):
*   **FMS Logic v5**: Nonlinear momentum scoring (`alive_pullback`); KOSPI/KOSDAQ/HK alongside US markets. Daily ACCUM budgets sized by **FMS** tiers (900k / 600k / 0 KRW; N2 / v1.22.0).
*   **Improved Liquidation Logic**: Fixed massive sell-off bug and implemented **FIFO** accounting for positions.
*   **Structured Logging**: Snapshots are now organized by `Simulation_ID/Run_ID` for better traceability.
*   **Dynamic Universe Regeneration**: Reconstructs the investment universe historically based on Finviz-like filters (Price, Volume, SMA, etc.), including segmented Korean tracking.
*   **Robust Data Fetching**: Handles throttling and errors with exponential backoff and localized Parquet caching.
*   **Event-Driven Engine**: Simulates daily trading with mark-to-market accuracy.
*   **Risk Management (N2)**: Hard stop on Close ≤ avg×0.88 → next Open full exit; trailing ±7% still fires on intraday Low (50% sell).
*   **Detailed Analytics**:
    *   **Return Curve**: Visualization of strategy growth (Base 100) on Log Scale.
    *   **Benchmark Comparison**: Automaticaly fetches and plots **VOO (S&P 500)** performance.
    *   **Event Snapshots**: Capture full portfolio state (JSON) upon daily events (Buy/Sell/Stop) for deep-dive analysis.
*   **Real-time Dashboard**: Interactive Streamlit UI for monitoring active simulations.
*   **Monte Carlo Simulation**: Validates strategy robustness by running simulations across randomized timeframes.

## Project Structure
```
├── tests/              # Isolation harness (pytest) + fixtures/ + harness helpers
├── scripts/            # Mock setup, harness smoke, FMS/EQ lab runners
├── data/               # Local cache for OHLCV data (Parquet), gitignored
├── logs/               # Runtime outputs (gitignored except logs/README.md)
├── src/                # Source code
│   ├── data/           # Data fetching, storage, FX, US listing builder
│   ├── logic/          # Strategy, universe, FMS, entry_gate
│   ├── engine/         # Backtester and Monte Carlo runner
│   ├── dashboard/      # Streamlit UI
│   ├── metadata.py     # APP_VERSION (single source; sync badge + CHANGELOG when bumping)
│   └── main.py         # CLI entry point
├── universe/           # Input CSV master lists
├── HARNESS_RULES.md    # Verification-first policy (wins on conflict)
├── CHANGELOG.md
├── STRATEGY_DESCRIPTION.md
├── DEVELOPMENT.md      # Workflow pointers + harness inventory
├── TODO.md / BUG_REPORTS.md  # Short signposts; real work in issue tracker
├── requirements.txt
├── setup_env.bat
├── run_simulation.bat / run_full_simulation.bat / run_dashboard.bat
└── build_universe.bat  # Regenerate universe/screened_universe.csv
```

## Getting Started

### Prerequisites
*   Windows OS (PowerShell/CMD)
*   Python 3.8+
*   **Internet Connection**: Required for initial historical data download (approx. 4GB+).

### Installation
1.  **Clone the repository**.
2.  **Run Setup Script**:
    Double-click `setup_env.bat` or run in terminal:
    ```cmd
    .\setup_env.bat
    ```
    This creates a `venv` and installs dependencies.

**Developers:** see `DEVELOPMENT.md` (version bump checklist, paths). AI/editor rules: `.cursorrules`.

### Usage
**1. Default Dry Run (Fast Verification)**
    Runs a **small fixed subset** (first 30 US + 20 Korean tickers from the sorted master list, or up to 50 symbols if no Korean tickers) for 60 days with 1 simulation. This is **not** FMS-ranked sampling—only a quick logic smoke test.
    ```cmd
    .\run_simulation.bat
    ```
    (Report: `logs/simulation_report_dry.csv` with VOO comparison)

**2. Full Scale Simulation** (`python -m src.main --full`)
    Fetches/prepares data for the **entire** master list (all symbols in `universe/*.csv`), then runs 252 days × 1000 simulations. **Takes hours.**
    ```cmd
    .\run_full_simulation.bat
    ```
    (Report: `logs/simulation_report_full.csv` with VOO comparison)

**3. Fixed-Date Run** (one run over a chosen period)
    ```cmd
    python -m src.main --start-date 2021-03-04 --days 252 --no-fetch
    python -m src.main --start-date 2021-03-04 --end-date 2022-01-03
    ```
    *   `--days N` = N business days after the start (default 252, same as random runs). `--end-date` and `--days` are mutually exclusive.
    *   Calendar is weekday-only: a weekend start moves to the next Monday, a weekend end to the previous Friday. Weekday holidays are not moved.
    *   The period must lie within the local data of VOO and 102110.KS and start on or after `MIN_BACKTEST_START` (~2017-08-24). Invalid periods exit with code 2 and a Korean message before any heavy data collection.
    *   Default (dashboard / CLI without `--no-fetch`): **incremental ensure** — reuse local `data/*.parquet`, full-download if missing, append only the missing tail through the run end date (`src/data/ensure_history.py`). `--no-fetch` is offline/debug only (cached symbols only; missing skipped). The dashboard has no cache checkbox; fixed-date pickers allow through **today** (stale cache is filled on run).
    *   Report: `logs/simulation_report_fixed.csv`. Every run (random or fixed) also writes `logs/snapshots/<sim>/run_<N>/run_manifest.json` and appends a row to `logs/run_registry.csv`.

**4. Real-time Dashboard**
    Visualizes simulation progress, equity curve, and daily events in real-time.
    ```cmd
    .\run_dashboard.bat
    ```
    *   **Features**:
        *   **Control**: Start/Stop simulation directly from UI. Mode: random (previous `--full`) or fixed date, with a preview of the applied period; the start button is disabled for invalid input. Stop only ends the process recorded in `logs/sim.pid`.
        *   **Monitor**: Real-time Equity/Cash/Holdings updates.
        *   **Logs**: View daily buy/sell/stop-loss events.
        *   **Auto-Refresh**: Configurable refresh rate.

### Configuration
*   **Universe inputs** (`universe/`):
    *   **`screened_universe.csv`**: US **master ticker pool** only. The live **Momentum** app can refresh a Finviz-based `screened_universe.csv` (point-in-time momentum screen); **this backtest repo** instead builds the file from **NASDAQ Trader** `nasdaqlisted.txt` + `otherlisted.txt` so the pool is “broad US-listed issues,” while **daily** eligibility still comes from `UniverseSimulator` on OHLCV. Regenerate with:
        ```cmd
        .\build_universe.bat
        ```
        or `python -m src.data.us_listed_universe -o universe\screened_universe.csv`. Each simulation day, `UniverseSimulator` applies price/volume/SMA/momentum filters **as of that date**—the CSV does not pre-score FMS.
    *   **`korean_universe.csv`** / **`hongkong_universe.csv`**: Korean (`.KS` / `.KQ`) and Hong Kong (`.HK`) tickers, byte mirrors of Momentum pinned in `policy_data/SOURCE.json`, merged into the master list; they bypass US-style numeric screens and go straight to FMS (see `STRATEGY_DESCRIPTION.md`).
*   **Simulation parameters**: Edit `src/main.py` for `days_per_sim`, `n_simulations`, and dry-run subset behavior (`sample` / `prepare_data`).
*   **FMS parity with Momentum**: FMS is Momentum's absolute `alive_pullback` score (pure float, not watchlist-relative), computed on **KRW-scaled** prices (`src/data/fx_loader.py`). Execution and marks still use local OHLC from yfinance. Check parity read-only with `python scripts/check_momentum_sync.py` (sibling `../Momentum`): `[Policy & Universe Sync]` must be `IN SYNC`; `[FMS Logic Sync]` compares the score contract and warns on divergence (`--strict-fms` makes it fail).

## Strategy Logic
The strategy implements:
1.  **Accumulation**: Daily installment buying by absolute FMS cuts (≥7.5 → 300k, ≥4.5 → 200k, else 0 / hold; Tradeable=False → 0). New entry only if the name would rank in the **top 20 by FMS** among current `ACCUMULATING` + same-day admits + itself **and** Tradeable (fill free slots only). Price capped at Budget + 90,000 KRW. Production entry Score B (`gate_vol_cap`) is **off**.
2.  **Trend exit**: Switch ACCUMULATING → LIQUIDATING when pure **FMS < 1.5** (v1.20.0 baseline; 0.75 in v1.17.0–v1.19.0).
3.  **Rescue**: Priority-2 trend-exit LIQUIDATING stops sells when **FMS ≥ 1.5** (not Top20-gated; Priority-3 force-liq excluded); then §3.B cuts.
4.  **Liquidation**: Value-based selling rules (FIFO): small lots (start value ≤ 1M KRW) sell 200k/day, large lots sell 1/20 of the starting shares per day. Forces max **10 stocks per day** into liquidation if cash is insufficient, prioritizing stocks below the `(EMA50 + EMA20)/2` midpoint, then ACCUM FMS bottom-half by Day-T mark KRW.
5.  **Risk Management (Intraday)**:
    *   **Hard Stop**: Triggered if Intraday Low $\le$ -12% (Immediate Market Sell).
    *   **Trailing Stop (v2.1.0 default, T2 rearm)**: High watermark is the prior-day 3-day Close median.
        *   First arm: prior-day 3-day Close median $\ge$ average cost $\times 1.10$.
        *   Trigger: Intraday Low $\le$ HWM $\times 0.93$. Sell $\lceil 40\% \rceil$ (minimum 1 share). No rebuy until the position is fully closed.
        *   After a partial trail fill: store that day's trigger HWM as `prev_hwm`, reset HWM to the fill-basis 3-day median, keep tracking HWM while disarmed. Rearm only if the prior-day 3-day median is **strictly above** `prev_hwm` **and** still at least $+10\%$ vs average cost.
        *   Frozen `--strategy-preset v2.0.0` keeps the B0 multi-fire champion (rearm on $+10\%$ alone). `legacy_v125` keeps the v1.25.0 $+7\%$ / 50% trail.
