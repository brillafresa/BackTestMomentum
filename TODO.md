# TODO

Use the repository issue tracker for concrete tasks. This file is only a signpost so newcomers know where work is tracked.

- No in-repo checklist is maintained here; see **CHANGELOG.md** for shipped work (latest: **v2.1.0** — T2 trailing rearm is the production default; v2.0.0 remains the frozen B0 champion; v1.25.0 remains as preset `legacy_v125`).
- v2.1.0 harness quick-check: `pytest tests/test_t2_trailing_rearm.py tests/test_v2_champion_rules.py tests/test_two_axis_state_model.py tests/test_out_unified_replacement.py -q`; bit-exact gate: `python scripts/verify_v2_parity.py --workers 2`; sync: `python scripts/check_momentum_sync.py --strict-fms`
- v1.25.1 harness quick-check: `pytest research/final_gate/tests/ tests/test_two_axis_state_model.py tests/test_n2_production_defaults.py -q`; sync: `python scripts/check_momentum_sync.py --strict-fms`
- v1.23.0 harness quick-check: `pytest tests/test_ensure_history.py tests/test_dashboard_run_controls.py -q`
- v1.22.0 harness quick-check: `pytest tests/test_n2_production_defaults.py tests/test_accum_budget_tiers.py tests/test_step4_engine_optins.py tests/test_step45_next_open.py tests/test_step5_trailing_guard.py tests/test_dashboard_app_smoke.py -q`
- v1.21.0 harness quick-check: `pytest tests/test_step25_formula_option.py tests/test_calculate_fms_multi.py tests/test_fms_cache_replay.py tests/test_backtester_ledger.py tests/test_main_fms_formula_arg.py -q`
- v1.20.0 golden (legacy kwargs): `tests/harness/legacy_v120.py` + `tests/fixtures/golden/`
- Live vs lab axes: **docs/PRODUCTION_BASELINE.md**.
- Verification policy: **HARNESS_RULES.md** (SSOT); AI project rules: **`.cursorrules`**; harness map: **DEVELOPMENT.md**; FMS lab map: **research/fms_lab/README.md**.
- There is **no** `run_scan_batch.py` in this repo — production entrypoints are `src/main.py` / `run_simulation.bat` / `run_dashboard.bat`.

## Recent quant / data harness

| Version | Logic | Harness | How verified |
|---------|-------|---------|--------------|
| v2.1.0 | **T2 trailing rearm**: after a partial trail fill, rearm only if prior 3d median strictly exceeds `prev_hwm` and is at least +10% vs avg; v2.0.0 B0 stays frozen | `tests/test_t2_trailing_rearm.py`, `scripts/verify_v2_parity.py` | Synthetic-fixture T2 harness + bit-exact parity vs Stage 1 `T2__FIFO` and W45D |
| v2.0.0 | **Champion promotion (`W45D_P4_TrailMid`)**: HK exclusion, no rebuy after trailing, trail +10%/-7%/40%, breadth_trend brake, per-market SMA50/100 index gate, dynamic budget 0.40%/0.27% equity, per-position cap max(9M, 4.5% equity); `ChampionStrategyEngine` + `legacy_v125` preset | `tests/test_v2_champion_rules.py`, `scripts/verify_v2_parity.py` | Synthetic-fixture rule harness + bit-exact `check_exact=True` parity vs W45D and v1.25.0 final-gate artifacts |
| v1.25.1 | **Final Gate (`v1.13.16` vs `v1.25.0`)**: isolated `StrategyEngineV113` + `V113Minus999FmsProvider` + benchmark/cash-drag/cost-sensitivity (`0.10%/0.20%/0.30%` 1-way) reporter | `research/final_gate/tests/test_final_gate_v113.py`, `test_report_final_gate.py` | 15 isolated unit tests + 6-run sweep (`full`, `ytd2026_clean`, `ytd2026_snapshot`) + full `pytest` (425 passed) |
| v1.25.0 | **2-axis state model & split-seam guard**: `SlotStatus`×`ActionStatus`, `ensure_history` 14d overlap `full_fallback`, `repair_split_seams.py`, `STRATEGY_DESCRIPTION.md` SSOT | `test_two_axis_state_model`, `test_ensure_history`, `test_stage3_prefilter_plumbing`, `test_strategy_doc_parity` | Bit-exact `Prod_v124` parity + seam-fallback mocks + `--strict-fms` |
| v1.24.0 | **OUT unification (`Exp_A`)**: 1.5 Rescue removed; unified OUT `readmit` (Top-20 ∩ FMS≥4.5 ∩ Tradeable ∩ open slot); `displaced_today` guard | `test_out_unified_replacement`, `test_n2_production_defaults` | Isolated state-transition & ping-pong unit tests |
| v1.23.0 | **Incremental OHLCV**: Case A/B/C ensure; dashboard max=today; no cache checkbox; `--no-fetch` CLI-only | `test_ensure_history`, `test_dashboard_run_controls` | MockFetcher A/B/C + AppTest max=today; full `pytest` + `--strict-fms` |
| v1.22.0 | **N2 → production**: ACCUM 900k/600k, max_positions=25, `daily_close_next_open` HS; trail ±7% intraday_low; FMS unchanged; Step 5 guards stay opt-in | `test_n2_production_defaults`, `test_accum_budget_tiers`, `test_strategy_doc_parity`, `test_dashboard_app_smoke`; v1.20 golden via `legacy_v120` | Defaults assert N2; golden with explicit kwargs; full `pytest` + `--strict-fms` |
| v1.21.0 | Step 3B–5 opt-in plumbing + research runners (formulas_step25, fms_cache, engine knobs, next-open HS, trail/guard) | `test_step25_*`, `test_fms_cache_replay`, `test_step4_*`, `test_step45_*`, `test_step5_*`, `research/fms_lab/tests` | Golden FMS/history bit-identical under defaults then under legacy kwargs after N2 flip; lab matrices on prod cache |
| v1.20.0 | Stable baseline (forward from v1.19.0): ACCUM ≥7.5 → 300k, ≥4.5 → 200k; exit/Rescue 1.5; liq 200k / 1/20 | `test_accum_budget_tiers`, `test_trend_exit_cut`, `test_strategy_doc_parity`, `test_momentum_sync_logic` | Sync sections IN SYNC vs Momentum |
| v1.18.0 | Fixed-date run, manifest/registry, dashboard PID | `test_run_period`, `test_dashboard_*`, `test_harness_log_isolation` | Mock E2E; no repo `logs/` writes from pytest |

Older rows: see git history of this file / CHANGELOG.
