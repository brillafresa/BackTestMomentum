# Development

Authoritative project rules for tools and AI: **`.cursorrules`**. Verification policy: **`HARNESS_RULES.md`** (overrides on conflict). This file only lists workflow pointers (no duplicate policy).

- **Harness**: `python scripts/setup_mock_universe.py` → `python scripts/run_harness_smoke.py` or `python -m pytest tests/ -q` (no network / no `DataFetcher`).
- **Version**: `src/metadata.py` → `APP_VERSION`. When bumping, also update the badge in `README.md`, add a `CHANGELOG.md` entry, and confirm `src/dashboard/app.py` still imports `APP_VERSION` for the UI title.
- **US master tickers**: `build_universe.bat` or `python -m src.data.us_listed_universe -o universe\screened_universe.csv`.
- **Caches & outputs**: `data/` (Parquet OHLCV) and `logs/` are gitignored; see `logs/README.md`. Harness fixtures: `tests/fixtures/` (regenerable).
- **Strategy detail (Korean)**: `STRATEGY_DESCRIPTION.md`.
- **Open work / bugs**: `TODO.md`, `BUG_REPORTS.md` (short indices; prefer the repo issue tracker for real work).
