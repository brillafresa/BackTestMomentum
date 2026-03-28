# Development

Authoritative project rules for tools and AI: **`.cursorrules`**. This file only lists workflow pointers (no duplicate policy).

- **Version**: `src/metadata.py` → `APP_VERSION`. When bumping, also update the badge in `README.md`, add a `CHANGELOG.md` entry, and confirm `src/dashboard/app.py` still imports `APP_VERSION` for the UI title.
- **US master tickers**: `build_universe.bat` or `python -m src.data.us_listed_universe -o universe\screened_universe.csv`.
- **Caches & outputs**: `data/` (Parquet OHLCV) and `logs/` are gitignored; see `logs/README.md`.
- **Strategy detail (Korean)**: `STRATEGY_DESCRIPTION.md`.
- **Open work / bugs**: `TODO.md`, `BUG_REPORTS.md` (short indices; prefer the repo issue tracker for real work).
