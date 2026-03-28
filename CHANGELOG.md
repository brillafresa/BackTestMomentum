# Changelog

All notable changes to this project will be documented in this file.

## [v1.8.2] - 2026-03-28

### Added
- VIX Index dynamic overlay on the Dashboard's Growth Curve chart. Implemented `yfinance` real-time fetching logic directly inside `app.py` to display the VIX correlation against strategy returns during flash crashes.

## [v1.8.1] - 2026-03-28

### Fixed
* **Dashboard (`app.py`)**: Fixed the Portfolio Composition (Cumulative Area) graph to correctly represent the daily evaluation value of all holdings (both Accumulating and Liquidating) and accurately stack the remaining Cash balance so the total height perfectly matches the Total Equity curve.

## [v1.8.0] - 2026-03-26

### Changed
* **Order Execution Sequence (`backtester.py`, `strategy.py`)**: Completely refactored the order generation and engine execution sequence. All SELL orders (liquidating) are rigorously processed BEFORE BUY orders (accumulating). This ensures that cash generated from today's liquidations is immediately available to fund today's buys, preventing false 'insufficient cash' failures.
* **Strategy (`strategy.py`)**: Increased the maximum daily limit of forced liquidating stocks from 1 to 10 when cash is insufficient.

## [v1.7.1] - 2026-03-25

### Fixed (Hotfixes)
* **KOSPI/KOSDAQ Universe Screener Fix**: Bypassed strict US-centric Finviz numerical screens (price > $10, 300k volume) for Korean stocks, correctly injecting them directly into the daily FMS evaluation.
* **Insufficient Cash Rule (`strategy.py`)**: Modified the daily order generation system to sort potential buy candidates (both new and currently accumulating) by FMS rank natively, ensuring cash is always allocated to the highest momentum stocks first.
* **Accumulation Limit Clarification**: Corrected the `max_positions` restriction logic to solely bound the number of `ACCUMULATING` stocks to 100, effectively freeing up slots previously incorrectly filled by `LIQUIDATING` (selling) positions.
* **Data Cleansing**: Cleaned up parsing anomalies and malformed whitespace in `korean_universe.csv` which was blocking Pandas imports.

## [v1.7.0] - 2026-03-25
### Added
- Feature: **FMS Logic v3** integrated from base Momentum project. Now includes 14+ non-linear indicators (EMA shapes, Drawdown penalties).
- Feature: KOSPI (`.KS`) and KOSDAQ (`.KQ`) universe formally included via updated `korean_universe.csv`.
- Feature: Dynamic position pyramiding tiers (30만/20만/10만 원) according to FMS ranks.
- Feature: Strict 100-position limit cap injected into execution engine.

### Changed
- Strategy: FMS Penalty disqualification (-999) now supports continuing daily minimal accumulation until EMA trend breaks, preventing abrupt washouts.
- Docs: Overhauled `STRATEGY_DESCRIPTION.md` to reflect advanced logic variables and sizing behaviors.

## [v1.6.0] - 2025-12-16
- Feature: **FIFO Accounting** for Position Cost Basis (Buy Lots).
- Feature: Minimum Buy Rule (Force 1 share minimum even if price > daily budget).

### Changed
- Strategy: Reverted Risk Thresholds (Stop Loss, Trailing Stop Trigger, FMS Penalty) from -10% back to **-7%** per user request.
- Strategy: Trailing Stop Activation reverted from +10% back to **+7%**.
- Strategy: FMS Disqualification "Downside Risk" threshold increased from -7% to **-10%**. (Superseded by Reversion) -> **Reverted to -7%**.
- Strategy: Trailing Stop no longer resets average price; it preserves original cost basis of remaining shares.
- Documentation: Updated strategy description to clarify Accumulation vs Liquidation rules.

## [v1.5.0] - 2025-12-16
### Added
- Feature: Exclude Korean stocks (`.KS`, `.T`) from Universe to focus on US/Global momentum.
- Feature: Explicit "Max 1 Liquidation per Day" rule to prevent cascading sell-offs.
- Feature: Stop Loss Threshold increased from -7% to **-10%**.
- Feature: Trailing Stop Activation increased from +7% to **+10%**.

### Changed
- Strategy: Liquidity check now includes proceeds from *existing* liquidating positions.
- Strategy: Trailing Stop now triggers at -10% from highest close.
- Cleanup: Removed `watchlist_free.csv` to avoid confusion.

## [v1.4.0] - 2025-12-14
### Added
- Snapshot structure organized by `Simulation_ID/Run_ID`.
- Detailed FMS logic description in docs.

### Fixed
- Fixed bug where cash shortage triggered unlimited liquidations in a single day.

## [v1.3.0]
- Initial Release of Event-Driven Backtesting System.
