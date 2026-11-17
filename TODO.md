# TODO

Use the repository issue tracker for concrete tasks. This file is only a signpost so newcomers know where work is tracked.

- No in-repo checklist is maintained here; see **CHANGELOG.md** for shipped work (latest: **v1.13.15** — ACCUM-cohort top-10 buy budgets).
- Live vs lab axes: **docs/PRODUCTION_BASELINE.md**.
- Verification policy: **HARNESS_RULES.md** (SSOT); AI project rules: **`.cursorrules`**; harness map: **DEVELOPMENT.md**.
- v1.13.15 harness quick-check: `pytest tests/test_accum_budget_tiers.py tests/test_zero_budget_buy.py -q`
- v1.13.14 harness quick-check: `pytest tests/test_tradeability_med3.py -q`
- v1.13.13 harness quick-check: `pytest tests/test_audit_parity_fixes.py -q`
- v1.13.12 harness quick-check: `pytest tests/test_zero_budget_buy.py -q`
- v1.13.11 harness quick-check: `pytest tests/test_trailing_stop_hwm.py -q`

## Recent quant harness

| Version | Logic | Harness | How verified |
|---------|-------|---------|--------------|
| v1.13.15 | ACCUM buy 300k = **cohort** FMS top-10 (not universe) | `tests/test_accum_budget_tiers.py`, `test_zero_budget_buy.py` | small cohort all 300k; large top10/200k/0; admit pushes weak→0 |
| v1.13.14 | Tradeability −999 denominator **MED3** (Momentum v5.0.15) | `tests/test_tradeability_med3.py` | TR DQ; MED3 DQ/mild; SMA5-gap non-DQ; spike prev_close non-DQ; FMS=-999 |
| v1.13.13 | Slots / Group1 / SELL≥1 / −999 / rescue pending / post-entry trail | `tests/test_audit_parity_fixes.py` | hard-stop frees slot; Group1 hits tv=0; pending cancel; FX gate |
| v1.13.12 | Zero ACCUM budget must not 1-share buy | `tests/test_zero_budget_buy.py` | `tv=0` no order/fill; budget+90k 1-share still OK |
| v1.13.11 | Hard −12%; trail prior-day 3d Close median HWM | `tests/test_trailing_stop_hwm.py`, `test_strategy_doc_parity.py` | boundary ×0.88 vs ×0.90; median excl. Day-T; HWM ≠ exec |

Full isolation: `python -m pytest tests/ -q` (no network / no `DataFetcher`).
