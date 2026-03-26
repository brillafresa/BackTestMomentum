# Event-Driven Momentum Backtesting System

![Version](https://img.shields.io/badge/version-v1.8.0-blue)
![Python](https://img.shields.io/badge/python-3.8%2B-green)

A sophisticated backtesting system simulating a "Daily Installment Buying & Selling" strategy using Monte Carlo methods.

## Overview
This system is designed to backtest a specific momentum-based investment strategy. **Updated v1.4.0** features:
*   **FMS Logic v3**: Highly advanced nonlinear momentum scoring assessing robust trend strength, geometrical formations (EMA shape/curvature), and conditional downside penalties. Includes KOSPI & KOSDAQ alongside US markets.
*   **Improved Liquidation Logic**: Fixed massive sell-off bug and implemented **FIFO** accounting for positions.
*   **Structured Logging**: Snapshots are now organized by `Simulation_ID/Run_ID` for better traceability.
*   **Dynamic Universe Regeneration**: Reconstructs the investment universe historically based on Finviz-like filters (Price, Volume, SMA, etc.), including segmented Korean tracking.
*   **Robust Data Fetching**: Handles throttling and errors with exponential backoff and localized Parquet caching.
*   **Event-Driven Engine**: Simulates daily trading with mark-to-market accuracy.
*   **Intraday Risk Management**: Executes Stop Loss and Trailing Stop orders immediately during the day if thresholds are breached by intraday Low prices.
*   **Detailed Analytics**:
    *   **Return Curve**: Visualization of strategy growth (Base 100) on Log Scale.
    *   **Benchmark Comparison**: Automaticaly fetches and plots **VOO (S&P 500)** performance.
    *   **Event Snapshots**: Capture full portfolio state (JSON) upon daily events (Buy/Sell/Stop) for deep-dive analysis.
*   **Real-time Dashboard**: Interactive Streamlit UI for monitoring active simulations.
*   **Monte Carlo Simulation**: Validates strategy robustness by running simulations across randomized timeframes.

## Project Structure
```
├── data/               # Local cache for OHLCV data (Parquet)
├── logs/               # Simulation reports and logs
├── src/                # Source code
│   ├── data/           # Data fetching and storage
│   ├── logic/          # Core strategy and universe logic
│   ├── engine/         # Backtester and Monte Carlo runner
│   └── main.py         # Entry point
├── universe/           # Input universe/watchlist CSV files
├── venv/               # Python virtual environment
├── requirements.txt    # Dependencies
├── setup_env.bat       # Setup script (Windows)
├── run_simulation.bat # Execution script (Windows)
└── run_full_simulation.bat # Full scale execution script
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

### Usage
**1. Default Dry Run (Fast Verification)**
    Runs a small subset (top 50 symbols) for 60 days with 1 simulation. Good for testing logic.
    ```cmd
    .\run_simulation.bat
    ```
    (Report: `logs/simulation_report_dry.csv` with VOO comparison)

**2. Full Scale Simulation**
    Runs the entire master list for 252 days with 1000 simulations. **Takes hours.**
    ```cmd
    .\run_full_simulation.bat
    ```
    (Report: `logs/simulation_report_full.csv` with VOO comparison)

**3. Real-time Dashboard**
    Visualizes simulation progress, equity curve, and daily events in real-time.
    ```cmd
    .\run_dashboard.bat
    ```
    *   **Features**:
        *   **Control**: Start/Stop simulation directly from UI.
        *   **Monitor**: Real-time Equity/Cash/Holdings updates.
        *   **Logs**: View daily buy/sell/stop-loss events.
        *   **Auto-Refresh**: Configurable refresh rate.

### Configuration
*   **Universe Inputs**: Place/Update CSV files in `universe/`.
    *   `screened_universe.csv`
    *   `korean_universe.csv` (Excluded)
*   **Simulation Parameters**: Edit `src/main.py` to change:
    *   `days_per_sim`: Duration of simulation.
    *   `n_simulations`: Number of Monte Carlo runs.
    *   `subset`: Symbol limit (remove slicing for full run).

## Strategy Logic
The strategy implements:
1.  **Accumulation**: Daily installment buying of top FMS stocks. (Min 1 share forced if price > budget).
2.  **Liquidation**: Value-based selling rules (FIFO). Forces max **10 stocks per day** into liquidation if cash (incl. projected sales) is insufficient.
3.  **Risk Management (Intraday)**:
    *   **Hard Stop**: Triggered if Intraday Low $\le$ -7% (Immediate Market Sell).
    *   **Trailing Stop**: Defines High based on **Prior Day Close**.
        *   Activation: Prior Day Close $\ge$ +7%.
        *   Trigger: Intraday Low $\le$ Highest Prior Close -7%.
        *   Action: 50% Intraday Market Sell (FIFO).
