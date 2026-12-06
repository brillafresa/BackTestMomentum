# TODO

Use the repository issue tracker for concrete tasks. This file is only a signpost so newcomers know where work is tracked.

- No in-repo checklist is maintained here; see **CHANGELOG.md** for shipped work (latest: **v1.16.0** — budgets 500k/300k, liq 500k/1/10, entry gate off).
- Live vs lab axes: **docs/PRODUCTION_BASELINE.md**.
- Verification policy: **HARNESS_RULES.md** (SSOT); AI project rules: **`.cursorrules`**; harness map: **DEVELOPMENT.md**.
- v1.16.0 harness quick-check: `pytest tests/test_accum_budget_tiers.py tests/test_strategy_doc_parity.py tests/test_entry_gate.py tests/test_strategy_entry_gate.py tests/test_backtest_validity.py -q`
- v1.15.6 harness quick-check: `pytest tests/test_chart_export.py -q`
- v1.15.5 harness quick-check: `pytest tests/test_strategy_doc_parity.py tests/test_trend_exit_gate.py -q`
- v1.15.0 harness quick-check: `pytest tests/test_accum_budget_tiers.py tests/test_trend_exit_gate.py tests/test_new_entry_top20.py -q`
- v1.14.0 harness quick-check: `pytest tests/test_tradeability_med3.py tests/test_fms_alive_pullback.py tests/test_new_entry_top20.py -q`
- v1.13.16 harness quick-check: `pytest tests/test_fms_panel_coverage.py -q`

## Recent quant harness

| Version | Logic | Harness | How verified |
|---------|-------|---------|--------------|
| v1.16.0 | ACCUM 500k/300k; liq 500k / 1/10; gate_none; trail full-exit frees slot | `test_accum_budget_tiers`, `test_strategy_doc_parity`, `test_entry_gate`, `test_strategy_entry_gate`, `test_backtest_validity` | cut amounts; 100/10 qty; production admits high vol; hard-stop deletes; trail frees NEW |
| v1.15.6 | End-of-run growth+portfolio chart snapshots | `test_chart_export` | HTML under chart_snapshots; empty history noop |
| v1.15.5 | Rescue = P2 trend_exit only (+ FMS≥1.5); P3 never | `test_strategy_doc_parity`, `test_trend_exit_gate` | P3 stays LIQ at FMS=8; P2 rescues; reason stamped |
| v1.15.4 | Rescue = FMS ≥ 1.5 stop-sells; then §3.B cuts | `test_strategy_doc_parity`, `test_new_entry_top20` | 0.9 LIQ; 2.0 ACCUM+0; 5/9→200k/300k; Tradeable=False→0 buy |
| v1.15.3 | Rescue = §3.B admit only (superseded — misread intent) | — | — |
| v1.15.2 | Rescue = FMS ≥ 1.5 (intent restored as v1.15.4) | — | — |
| v1.15.1 | Rescue = §3.B admit (interim) | — | — |
| v1.15.0 | Absolute FMS cuts 7.5/4.5/1.5 + trend exit FMS&lt;1.5 | `test_accum_budget_tiers`, `test_trend_exit_gate`, `test_new_entry_top20`, `test_zero_budget_buy` | cut boundaries; Tradeable→0; exit LIQUIDATING; admit tv&gt;0 only ≥4.5 |
| v1.14.0 | Pure FMS + Tradeable/Filter_Status (no −999 overwrite) | `test_tradeability_med3`, `test_fms_alive_pullback`, `test_new_entry_top20`, budget/audit packs | DQ → Tradeable=False, finite FMS; disqualified no-op; non-tradeable blocked |
| v1.13.16 | No FMS coverage eject; `MIN_BACKTEST_START` | `tests/test_fms_panel_coverage.py` | short US kept on long KR panel; MC starts ≥ floor |
| v1.13.15 | ACCUM buy 300k = **cohort** FMS top-10 (superseded by v1.15.0 absolute cuts) | `tests/test_accum_budget_tiers.py` | historical |

Full isolation: `python -m pytest tests/ -q` (no network / no `DataFetcher`).
