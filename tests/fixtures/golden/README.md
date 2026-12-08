# Golden fixtures (isolation harness)

Frozen bit-identical baselines for regression. **Do not regenerate casually.**

| File | Purpose | How verified |
|------|---------|--------------|
| `backtest_prod_v120_history.parquet` | Mock-universe backtest history under **v1.20.0** portfolio knobs (300k/200k, max 100, `intraday_low` hard stop) | Pass explicit kwargs from `tests/harness/legacy_v120.py` into `Backtester`; see `test_backtester_ledger`, `test_step4_engine_optins`, `test_step45_next_open`, `test_step5_trailing_guard` |
| `fms_prod_v120_YYYY-MM-DD.parquet` | Production `alive_pullback_v5` FMS frames on fixture OHLCV | `tests/test_step25_formula_option.py` (default formula path; FMS logic unchanged in v1.22.0) |

## Layout (all mock data under `tests/fixtures/`)

```
tests/fixtures/
  ohlcv/          # Parquet bars (scripts/setup_mock_universe.py)
  fx/             # USDKRW / JPYKRW / HKDKRW
  universe/       # CSV masters for harness
  golden/         # This directory
  logs/           # Harness smoke output only (gitignored)
```

Production `data/` and `logs/` are never used by pytest (`tests/conftest.py` chdirs to `tmp_path`).

## Run

```text
python -m pytest tests/test_step25_formula_option.py tests/test_backtester_ledger.py tests/test_n2_production_defaults.py -q
```
