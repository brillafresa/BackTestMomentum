# TODO

Use the repository issue tracker for concrete tasks. This file is only a signpost so newcomers know where work is tracked.

- No in-repo checklist is maintained here; see **CHANGELOG.md** for shipped work (latest: **v1.13.11** — hard −12% / trailing 3d Close median).
- Live vs lab axes: **docs/PRODUCTION_BASELINE.md**.
- Verification policy: **HARNESS_RULES.md** (SSOT); AI project rules: **`.cursorrules`**; harness map: **DEVELOPMENT.md**.
- v1.13.11 harness quick-check: `pytest tests/test_trailing_stop_hwm.py -q`
- v1.13.10 harness quick-check: `pytest tests/test_tradeability_sma5.py -q`
- v1.13.9 harness quick-check: `pytest tests/test_accum_budget_tiers.py tests/test_force_liquidate_group2.py -q`

## Recent quant harness (v1.13.11)

| Logic | Harness | Assertion focus |
|-------|---------|-----------------|
| Hard stop −12% | `tests/test_trailing_stop_hwm.py` | fires at ×0.88; not at ×0.90 |
| Trail 3d Close median | same + `test_strategy_doc_parity.py` | prior-day median (excl. Day-T); arm vs stale HWM |
| HWM reset after 50% sell | `test_trailing_stop_hwm.py` | `reference_3d_median` ≠ exec price |
