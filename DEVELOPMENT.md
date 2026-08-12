# Development

Authoritative project rules for tools and AI: **`.cursorrules`**. Verification policy: **`HARNESS_RULES.md`** (overrides on conflict). This file only lists workflow pointers (no duplicate policy).

- **Harness**: `python scripts/setup_mock_universe.py` → `python scripts/run_harness_smoke.py` or `python -m pytest tests/ -q` (no network / no `DataFetcher`).
- **FMS calibration protocol**: `docs/FMS_CALIBRATION.md` (L1–L3 ranking lab, budgets, gates, purge, Momentum handoff under `exports/fms_handoff/`). **Never edit Momentum upstream during FMS/EQ epics.**
- **Entry-quality protocol (post L1–L3)**: `docs/ENTRY_QUALITY_EXHAUSTIVE.md`. Production Score B = `gate_vol_cap` (`Vol20_Ann > 0.45` blocks **new** admits only). Code: `src/logic/entry_gate.py`. Handoff: `exports/fms_handoff/eq_t2_gate/`.
- **Version**: `src/metadata.py` → `APP_VERSION`. When bumping, also update the badge in `README.md`, add a `CHANGELOG.md` entry, and confirm `src/dashboard/app.py` still imports `APP_VERSION` for the UI title.
- **US master tickers**: `build_universe.bat` or `python -m src.data.us_listed_universe -o universe\screened_universe.csv`.
- **Caches & outputs**: `data/` (Parquet OHLCV) and `logs/` are gitignored; see `logs/README.md`. Lab JSON under `logs/fms_lab/` is local-only. Harness fixtures: `tests/fixtures/` (regenerable).
- **Strategy detail (Korean)**: `STRATEGY_DESCRIPTION.md`.
- **Open work / bugs**: `TODO.md`, `BUG_REPORTS.md` (short indices; prefer the repo issue tracker for real work).

## Commit scope (v1.13.6 EQ + FMS lab)

**Include:** `src/` (entry_gate, strategy/backtester hooks, fms_lab, fingerprint, L2/L3 formulas, feature extras), `tests/test_entry_gate*.py` / `test_fms_*.py`, `scripts/` (fms_lab_*, calibrate_fms_*, eq_*, purge, analyze), `docs/`, `exports/fms_handoff/`, versioned docs (`CHANGELOG`, `README` badge, `STRATEGY_DESCRIPTION`, `DEVELOPMENT`, `logs/README`).

**Exclude (gitignored):** `logs/fms_lab/**`, `logs/observe_*`, snapshots, parquet caches, MC CSV dumps. Keep only `logs/README.md`.
