# TODO

Use the repository issue tracker for concrete tasks. This file is only a signpost so newcomers know where work is tracked.

- No in-repo checklist is maintained here; see **CHANGELOG.md** for shipped work (latest: **v1.13.13** — strategy/doc audit parity).
- Live vs lab axes: **docs/PRODUCTION_BASELINE.md**.
- Verification policy: **HARNESS_RULES.md** (SSOT); AI project rules: **`.cursorrules`**; harness map: **DEVELOPMENT.md**.
- v1.13.13 harness quick-check: `pytest tests/test_audit_parity_fixes.py -q`
- v1.13.12 harness quick-check: `pytest tests/test_zero_budget_buy.py -q`
- v1.13.11 harness quick-check: `pytest tests/test_trailing_stop_hwm.py -q`
- v1.13.10 harness quick-check: `pytest tests/test_tradeability_sma5.py -q`
- v1.13.9 harness quick-check: `pytest tests/test_accum_budget_tiers.py tests/test_force_liquidate_group2.py -q`

## Recent quant harness (2026-11-16 session)

| Version | Logic | Harness | How verified |
|---------|-------|---------|--------------|
| v1.13.11 | Hard −12%; trail prior-day 3d Close median HWM | `tests/test_trailing_stop_hwm.py`, `test_strategy_doc_parity.py` | boundary ×0.88 vs ×0.90; median excl. Day-T; HWM ≠ exec |
| v1.13.12 | Zero ACCUM budget must not 1-share buy | `tests/test_zero_budget_buy.py` | `tv=0` no order/fill; budget+90k 1-share still OK |
| v1.13.13 | Slots / Group1 / SELL≥1 / −999 / rescue pending / post-entry trail | `tests/test_audit_parity_fixes.py` | hard-stop frees slot; Group1 hits tv=0; pending cancel; FX gate |

Full isolation: `python -m pytest tests/ -q` (no network / no `DataFetcher`).
