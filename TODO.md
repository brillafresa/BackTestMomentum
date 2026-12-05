# TODO

Use the repository issue tracker for concrete tasks. This file is only a signpost so newcomers know where work is tracked.

- No in-repo checklist is maintained here; see **CHANGELOG.md** for shipped work (latest: **v1.14.0** — FMS / Tradeable split, Momentum v5.1.0).
- Live vs lab axes: **docs/PRODUCTION_BASELINE.md**.
- Verification policy: **HARNESS_RULES.md** (SSOT); AI project rules: **`.cursorrules`**; harness map: **DEVELOPMENT.md**.
- v1.14.0 harness quick-check: `pytest tests/test_tradeability_med3.py tests/test_fms_alive_pullback.py tests/test_new_entry_top20.py -q`
- v1.13.16 harness quick-check: `pytest tests/test_fms_panel_coverage.py -q`
- v1.13.15 harness quick-check: `pytest tests/test_accum_budget_tiers.py tests/test_zero_budget_buy.py -q`
- v1.13.14 harness quick-check: `pytest tests/test_tradeability_med3.py -q`
- v1.13.13 harness quick-check: `pytest tests/test_audit_parity_fixes.py -q`

## Recent quant harness

| Version | Logic | Harness | How verified |
|---------|-------|---------|--------------|
| v1.14.0 | Pure FMS + Tradeable/Filter_Status (no −999 overwrite) | `test_tradeability_med3`, `test_fms_alive_pullback`, `test_new_entry_top20`, budget/audit packs | DQ → Tradeable=False, finite FMS; disqualified no-op; non-tradeable blocked from admit/budget |
| v1.13.16 | No FMS coverage eject; `MIN_BACKTEST_START` | `tests/test_fms_panel_coverage.py` | short US kept on long KR panel; MC starts ≥ floor |
| v1.13.15 | ACCUM buy 300k = **cohort** FMS top-10 (not universe) | `tests/test_accum_budget_tiers.py`, `test_zero_budget_buy.py` | small cohort all 300k; large top10/200k/0; admit pushes weak→0 |
| v1.13.14 | Tradeability −999 denominator **MED3** (Momentum v5.0.15) | `tests/test_tradeability_med3.py` | TR DQ; MED3 DQ/mild; SMA5-gap non-DQ; spike prev_close non-DQ (superseded schema in v1.14.0) |
| v1.13.13 | Slots / Group1 / SELL≥1 / −999 / rescue pending / post-entry trail | `tests/test_audit_parity_fixes.py` | hard-stop frees slot; Group1 hits tv=0; pending cancel; FX gate |

Full isolation: `python -m pytest tests/ -q` (no network / no `DataFetcher`).
