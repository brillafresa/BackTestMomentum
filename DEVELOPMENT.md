# Development

Authoritative project rules for tools and AI: **`.cursorrules`**. Verification policy: **`HARNESS_RULES.md`** (overrides on conflict). This file only lists workflow pointers (no duplicate policy).

- **Harness**: `python scripts/setup_mock_universe.py` → `python scripts/run_harness_smoke.py` or `python -m pytest tests/ -q` (no network / no `DataFetcher`).
- **FMS calibration protocol**: `docs/FMS_CALIBRATION.md` (L1–L3 ranking lab, budgets, gates, purge, Momentum handoff under `exports/fms_handoff/`). **Never edit Momentum upstream during FMS/EQ epics.**
- **What is actually live vs lab-only**: `docs/PRODUCTION_BASELINE.md` (read this before treating any `logs/fms_lab/` session as shipped).
- **Entry-quality protocol (post L1–L3)**: `docs/ENTRY_QUALITY_EXHAUSTIVE.md`. Production Score B = `gate_vol_cap` (`Vol20_Ann > 0.45` blocks **new** admits only). Code: `src/logic/entry_gate.py`. Handoff: `exports/fms_handoff/eq_t2_gate/`.
- **Version**: `src/metadata.py` → `APP_VERSION`. When bumping, also update the badge in `README.md`, add a `CHANGELOG.md` entry, and confirm `src/dashboard/app.py` still imports `APP_VERSION` for the UI title.
- **US master tickers**: `build_universe.bat` or `python -m src.data.us_listed_universe -o universe\screened_universe.csv`.
- **Caches & outputs**: `data/` (Parquet OHLCV) and `logs/` are gitignored; see `logs/README.md`. Lab JSON under `logs/fms_lab/` is local-only. Harness fixtures: `tests/fixtures/` (regenerable).
- **Strategy detail (Korean)**: `STRATEGY_DESCRIPTION.md`.
- **Open work / bugs**: `TODO.md`, `BUG_REPORTS.md` (short indices; prefer the repo issue tracker for real work).

## Commit scope (post-lab cleanup; production unchanged)

**Include:** Reset injectable removal (`strategy` / `backtester`), delete Reset stress scripts/tests, `docs/PRODUCTION_BASELINE.md`, FMS lab gate default (`gate_vol_cap`), entry autopsy script + harness, doc pointers (`DEVELOPMENT`, `FMS_CALIBRATION`, `CHANGELOG` Unreleased).

**Exclude (gitignored / local-only):** `logs/fms_lab/**` (keep thin retrospectives locally; never commit), `logs/observe_*`, snapshots, parquet caches, MC CSV dumps, one-shot session runners. Keep only `logs/README.md` in git.
