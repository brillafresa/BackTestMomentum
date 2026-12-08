# Production baseline (what is actually applied)

**Last confirmed:** 2026-12-08 (v1.23.0 incremental parquet ensure + dashboard dates through today; N2 strategy defaults still from v1.22.0; FMS `alive_pullback_v5` unchanged).

This file is the human checklist for “코드에 뭐가 켜져 있나”. Lab sessions under `logs/fms_lab/` are **experiments only** until Gate E promote.

## Applied in production code (BackTestMomentum)

| Axis | Value | SSOT |
|------|--------|------|
| App version | `v1.23.0` | [`src/metadata.py`](../src/metadata.py) |
| OHLCV cache | Incremental ensure Case A/B/C; dashboard no cache checkbox; `--no-fetch` CLI-only; fixed-date pickers max=today | [`src/data/ensure_history.py`](../src/data/ensure_history.py), [`src/main.py`](../src/main.py), [`src/dashboard/run_controls.py`](../src/dashboard/run_controls.py) |
| Run modes | Random (dry 1×60, `--full` 1000×252) or **fixed date** (`--start-date` + `--days N` / `--end-date`; weekday snap; REFERENCE ensure-to-today before bounds). Strategy identical in all modes | [`src/logic/run_period.py`](../src/logic/run_period.py), [`src/main.py`](../src/main.py) |
| Leveraged / inverse ETFs | Excluded from US/KR/HK master list and daily universe (Momentum v5.2.1 byte mirror, commit `228710f`) | [`src/logic/universe_policy.py`](../src/logic/universe_policy.py), [`policy_data/SOURCE.json`](../policy_data/SOURCE.json) |
| End-of-run charts | growth + portfolio → `logs/chart_snapshots/<sim>/run_N/` | [`src/engine/chart_export.py`](../src/engine/chart_export.py) |
| FMS panel harmonize | native as-of clip; **no coverage% drop** | [`src/logic/fms_indicators.py`](../src/logic/fms_indicators.py) `coverage=None` |
| Min backtest start | FX floor 2016-11-17 + ~200 bdays ≈ **2017-08-24** | [`src/logic/sim_bounds.py`](../src/logic/sim_bounds.py) `MIN_BACKTEST_START` |
| FMS formula | `alive_pullback_v5` (pure float; **no −999 overwrite**) | [`src/logic/fms_features.py`](../src/logic/fms_features.py) `PRODUCTION_FORMULA_ID` |
| FMS params session | `cal_fms_20260730_190637` | same file `PRODUCTION_SESSION_ID` / `PRODUCTION_ALIVE_PULLBACK_PARAMS` |
| Tradeability | `Tradeable` (bool) + `Filter_Status`; TR/prev_close>30% (63d); **MED3** downside <-7% ≥4/20d | [`src/logic/analysis.py`](../src/logic/analysis.py); version `tr_v4_tradeable_tr30_med3_dd07x4` |
| New-entry rank | Top **20** (combined ACCUM ∪ admits ∪ candidate) **AND** `Tradeable` | [`src/logic/strategy.py`](../src/logic/strategy.py) `NEW_ENTRY_RANK_LIMIT` |
| Daily ACCUM budgets | Absolute cuts: **≥7.5 → 900k**, **≥4.5 → 600k**, else **0**; `Tradeable=False` → 0 (N2 / v1.22.0; BackTest-owned) | strategy `FMS_CUT_ACCUM_HIGH/MID`, `ACCUM_BUDGET_HIGH/MID_FMS_KRW`, `_get_target_value` |
| Liquidation pace | Small (≤1M): **200k**/day; Large: **1/20** of start shares/day | strategy `LIQ_SMALL_DAILY_KRW` / `LIQ_LARGE_SLICE_DAYS` |
| Liquidity Group 2 | ACCUM FMS bottom half, Day-T mark KRW ascending (≤10/day with Group 1) | strategy liquidity block |
| Entry cool-down | **off** (0) | no injectable; removed with R3 reject |
| Entry gate (Score B) | **`gate_none`** (vol cap off); lab may inject `gate_vol_cap` | [`src/logic/entry_gate.py`](../src/logic/entry_gate.py) `EntryGateConfig.production()` |
| ACCUM slots | **`max_positions=25`**, `force_liq_on_cap=True` | [`src/logic/strategy.py`](../src/logic/strategy.py) |
| Hard stop | Close ≤ avg × **0.88** (−12%) → next Open (`daily_close_next_open`); same-day ACCUM blocked | [`src/logic/strategy.py`](../src/logic/strategy.py) |
| Trailing stop | Prior-day **3d Close median**; arm ≥ avg×1.07; trigger ≤ HWM×0.93 Low; 50% sell; HWM reset to median; full trail exit frees ACCUM slot | same; fields `highest_3d_median` / `reference_3d_median` |
| Priority-2 trend exit | **FMS < 1.5** → LIQUIDATING (v1.20.0; 0.75 in v1.17.0–v1.19.0) | strategy `meets_trend_exit_gate` / `FMS_CUT_EXIT` |
| Rescue | P2 `trend_exit` LIQUIDATING only when **FMS ≥ 1.5** → stop sells; P3 `force_liquidity` excluded; then §3.B cuts | `liquidation_reason` + `_rescue_liquidating_above_exit` |

Strategy narrative (Korean): [`STRATEGY_DESCRIPTION.md`](../STRATEGY_DESCRIPTION.md).  
FMS lab protocol: [`docs/FMS_CALIBRATION.md`](FMS_CALIBRATION.md).  
EQ gate protocol: [`docs/ENTRY_QUALITY_EXHAUSTIVE.md`](ENTRY_QUALITY_EXHAUSTIVE.md).

## Explicitly NOT applied (experiments rejected / not promoted)

| Experiment | What it tried | Status |
|------------|---------------|--------|
| EQ T2 **`gate_vol_cap`** (`Vol20_Ann > 0.45`) | Score B new-admit filter (promoted v1.13.6) | **Off in production since v1.16.0** (`gate_none`); lab/handoff still available |
| Reset **R1** Top20→Top10 | injectable `new_entry_rank_limit` | **Rejected** — code removed |
| Reset **R2** bottom ACCUM→0 | injectable `bottom_bucket_krw` | **Rejected as injectable** — code removed; **v1.13.9** ships the same *policy* as fixed production (not an injectable) |
| Reset **R3** 3d cool-down | injectable `entry_cooldown_days` | **Rejected** — code removed |
| FMS **L1** `l1_entry_surv_20260818` weight search | candidate `d247ddd98becca17` etc. | **NO-GO production** — params **not** written into `PRODUCTION_*`; see `logs/fms_lab/l1_entry_surv_20260818/RETROSPECTIVE.md` |
| FMS **L2** `l2_entry_surv_20260818` formula hyps | `mid_damp` / `grind_downside` / `decouple_alive` | **NO-GO production** — val OK, **holdout fail**; see `logs/fms_lab/l2_entry_surv_20260818/RETROSPECTIVE.md` |
| **Naive Kelly ACCUM budgets** (v1.13.7) | Size daily buys by μ₂₀/σ²₂₀ of Close returns instead of FMS | **NO-GO production** — backtest showed no benefit; **reverted to FMS tiers** in v1.13.8; module removed |
| Observational MC `20260812_224919` | gated pathology sample | **Not** S0 performance baseline |

## How to verify quickly

```text
python -c "from src.logic.fms_features import PRODUCTION_FORMULA_ID, PRODUCTION_SESSION_ID; from src.logic.entry_gate import EntryGateConfig; from src.logic.strategy import StrategyEngine; g=EntryGateConfig.production(); e=StrategyEngine(); print(PRODUCTION_FORMULA_ID, PRODUCTION_SESSION_ID, g.gate_id, e.NEW_ENTRY_RANK_LIMIT, e.FMS_CUT_ACCUM_HIGH, e.FMS_CUT_ACCUM_MID, e.FMS_CUT_EXIT, e.ACCUM_BUDGET_HIGH_FMS_KRW, e.ACCUM_BUDGET_MID_FMS_KRW, e.max_positions, e.hard_stop_mode, e.LIQ_SMALL_DAILY_KRW, e.LIQ_LARGE_SLICE_DAYS, e.HARD_STOP_MULT, e.TRAIL_MEDIAN_WINDOW)"
```

Expected: `alive_pullback_v5` · `cal_fms_20260730_190637` · `gate_none` · `20` · `7.5` · `4.5` · `1.5` · `900000.0` · `600000.0` · `25` · `daily_close_next_open` · `200000.0` · `20` · `0.88` · `3`.

Momentum sync (read-only; both sections should report `IN SYNC`):

```text
python scripts/check_momentum_sync.py
python scripts/check_momentum_sync.py --strict-fms
```

Absolute budget cuts, trend exit, Group 2, stops, zero-budget, audit parity, Tradeable/MED3, panel coverage:

```text
python -m pytest tests/test_accum_budget_tiers.py tests/test_trend_exit_gate.py tests/test_strategy_doc_parity.py tests/test_force_liquidate_group2.py tests/test_trailing_stop_hwm.py tests/test_zero_budget_buy.py tests/test_audit_parity_fixes.py tests/test_tradeability_med3.py tests/test_fms_panel_coverage.py tests/test_new_entry_top20.py -q
```
