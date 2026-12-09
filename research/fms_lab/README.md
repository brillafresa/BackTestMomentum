# FMS lab (research) — not production

Offline formula / engine experiments for Steps 2–5. **Does not** change the dashboard or `python -m src.main` defaults.

Production FMS remains `alive_pullback_v5` in `src/logic/fms_features.py`. Engine N2 defaults (v1.22.0) live in `src/logic/strategy.py`.

## Boundary

| Layer | Path | Role |
|-------|------|------|
| Production | `src/logic/*`, `src/engine/*`, `src/main.py`, `src/dashboard/*` | What the UI/CLI run |
| Opt-in lab in src | `src/logic/fms_lab/formulas_step25.py`, `src/engine/fms_cache.py` | Wired behind `--fms-formula` / `fms_provider=` only |
| Research runners | `research/fms_lab/run_step*.py`, `report_step*.py` | Cache replay matrices; write under `logs/fms_lab/` (gitignored) |
| Isolation tests | `tests/test_step*.py`, `tests/harness/*`, `research/fms_lab/tests/` | Mock / fixture only |

Never import `research.*` from `src/` production paths. Research may import `src.*`.

## Step map (how verified)

| Step | Question | Runner / report | Isolation harness |
|------|----------|-----------------|-------------------|
| 3B | Opt-in FMS formulas + cache replay | `build_step3b_cache`, `run_step3b_backtest`, `report_step3b` | `test_step25_formula_option`, `test_fms_cache_replay`, `test_calculate_fms_multi`, golden under `tests/fixtures/golden/` |
| 4 | ACCUM size / slots / hard-stop mode | `run_step4_engine_opt`, `report_step4_engine_opt` | `test_step4_engine_optins` |
| 4.5 | Next-open HS + `force_liq_on_cap` | `run_step45_next_open`, `report_step45_next_open` | `test_step45_next_open` → **N2** winner |
| 5 | Trail modes + HS guard (opt-in) | `run_step5_trailing_guard`, `report_step5_trailing_guard` | `test_step5_trailing_guard` (guards **not** promoted) |
| Promote | N2 → production defaults | — | `test_n2_production_defaults`; v1.20 golden via `tests/harness/legacy_v120.py` |
| Stage 3 | US 1st-stage prefilter & Clean Core-4 verification | `build_stage3_prefilter_cache`, `run_stage3_prefilter`, `report_stage3_prefilter` | `test_stage3_prefilter_plumbing` → **`Prod_v124` retained** (current US prefilter + `unify_out_no_rescue=True` + `force_liq_on_cap=True`) |

## Typical commands

```text
# Isolation only (no network / no production logs)
python -m pytest tests/test_step25_formula_option.py tests/test_step4_engine_optins.py tests/test_step45_next_open.py tests/test_step5_trailing_guard.py tests/test_n2_production_defaults.py -q
python -m pytest research/fms_lab/tests/ -q

# Lab cache replay (requires logs/fms_lab/step3b_backtest/cache/ already built; do not rebuild casually)
python -m research.fms_lab.run_step45_next_open --workers 4
python -m research.fms_lab.report_step45_next_open
```

Outputs land in `logs/fms_lab/` (gitignored via `logs/*`).
