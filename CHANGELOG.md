# Changelog

All notable changes to this project will be documented in this file.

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
