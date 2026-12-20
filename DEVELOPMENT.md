# Development

Authoritative project rules for tools and AI: **`.cursorrules`**. Verification policy: **`HARNESS_RULES.md`** (overrides on conflict). This file only lists workflow pointers (no duplicate policy).

- **Harness**: `python scripts/setup_mock_universe.py` → `python scripts/run_harness_smoke.py` or `python -m pytest tests/ -q` (no network / no `DataFetcher`).
- **FMS calibration protocol**: `docs/FMS_CALIBRATION.md` (L1–L3 ranking lab, budgets, gates, purge, Momentum handoff under `exports/fms_handoff/`). **Never edit Momentum upstream during FMS/EQ epics.**
- **What is actually live vs lab-only**: `docs/PRODUCTION_BASELINE.md` (read this before treating any `logs/fms_lab/` session as shipped).
- **Entry-quality protocol (post L1–L3)**: `docs/ENTRY_QUALITY_EXHAUSTIVE.md`. Production Score B = **`gate_none`** (v1.16.0; lab may inject `gate_vol_cap`). Code: `src/logic/entry_gate.py`. Handoff (historical): `exports/fms_handoff/eq_t2_gate/`.
- **Version**: `src/metadata.py` → `APP_VERSION`. When bumping, also update the badge in `README.md`, add a `CHANGELOG.md` entry, and confirm `src/dashboard/app.py` still imports `APP_VERSION` for the UI title.
- **US master tickers**: `build_universe.bat` or `python -m src.data.us_listed_universe -o universe\screened_universe.csv`.
- **Caches & outputs**: `data/` (Parquet OHLCV) and `logs/` are gitignored; see `logs/README.md`. Lab JSON under `logs/fms_lab/` is local-only. Harness fixtures: `tests/fixtures/` (regenerable).
- **Strategy detail (Korean)**: `STRATEGY_DESCRIPTION.md`.
- **Open work / bugs**: `TODO.md`, `BUG_REPORTS.md` (short indices; prefer the repo issue tracker for real work).

## Production vs harness boundary

See **`HARNESS_RULES.md` §7** (SSOT). This repo has **no** `run_scan_batch.py`; production entrypoints are `src/main.py` + `.bat` files and Streamlit `src/dashboard/app.py` (no Mock fixtures).

## Harness inventory (strategy / FMS / quant)

| Area | What it protects | How to verify |
|------|------------------|---------------|
| ACCUM budget absolute cuts | `_get_target_value` FMS ≥7.5→900k / ≥4.5→600k / else 0 (+Tradeable; N2 / v1.22.0); max_positions=25; hard_stop next-open; amount-free constant names | `pytest tests/test_accum_budget_tiers.py tests/test_n2_production_defaults.py -q` |
| N2 production defaults / Step 4–5 knobs | Bare engine = 900k/600k, slots 25, next-open HS; lab opt-ins; v1.20 golden via legacy kwargs | `pytest tests/test_n2_production_defaults.py tests/test_step4_engine_optins.py tests/test_step45_next_open.py tests/test_step5_trailing_guard.py -q` |
| +90k price cap per tier | One-share cap = tier budget + 90k (390k high / 290k mid) | `pytest tests/test_strategy_doc_parity.py -q -k price` |
| Trend exit FMS&lt;1.5 | Priority-2 ACCUM→LIQUIDATING (v1.20.0 cut) | `pytest tests/test_trend_exit_gate.py tests/test_trend_exit_cut.py -q` |
| Leveraged/inverse policy | Momentum v5.2.1 mirror: curated US L&I, KRX label, HK codes, Korean keywords, fail-open denylist; master list + daily universe | `pytest tests/test_leveraged_inverse_policy.py tests/test_policy_source_integrity.py -q` |
| Momentum sync checker | Policy HEAD drift = mismatch; FMS score contract (constants, scorer closure, append-only lab features, harmonize known-intentional) | `pytest tests/test_momentum_sync_logic.py -q`; live: `python scripts/check_momentum_sync.py [--strict-fms]` |
| Liquidity Group 2 | FMS bottom-half ACCUM × Day-T mark KRW ascending | `pytest tests/test_force_liquidate_group2.py -q` |
| Tradeable / Filter_Status (MED3 rules) | Momentum v5.1.0 schema; pure FMS; MED3 downside | `pytest tests/test_tradeability_med3.py -q` |
| New-entry Top20 + entry gate | Combined FMS rank; production `gate_none`; lab `gate_vol_cap` | `test_new_entry_top20.py`, `test_entry_gate.py`, `test_strategy_entry_gate.py` |
| Hard / trailing stops | −12% hard; prior-day 3d Close median trail HWM; full trail frees slot | `test_trailing_stop_hwm.py`, `test_strategy_doc_parity.py`, `test_backtest_validity.py` |
| v2.1.0 T2 trailing rearm | First fire = B0; `prev_hwm` strict breakout +10%; Backtester fill hook; v2.0.0 stays B0 | `pytest tests/test_t2_trailing_rearm.py tests/test_v2_champion_rules.py -q`; parity `python scripts/verify_v2_parity.py --workers 2` |
| Zero-budget BUY guard | `tv<=0` must not emit/fill 1-share (+90k) buys | `test_zero_budget_buy.py` |
| Audit parity pack | slots/hard-stop, Group1 all-ACCUM, SELL≥1, −999, rescue pending, trail post-entry | `test_audit_parity_fixes.py` |
| Rescue P2-only FMS≥1.5 | trend_exit LIQ→ACCUM; P3 force_liquidity never; then §3.B cuts | `test_strategy_doc_parity.py`, `test_trend_exit_gate.py` |
| Doc parity / FX / holidays | Liquidation 200k / 1/20, T+1, trail activation, pending cancel | `test_strategy_doc_parity.py`, `test_backtest_validity.py` |
| FMS v5 `alive_pullback` | Frozen params, golden, reference-invariance | `test_fms_alive_pullback.py`, `test_fms_params_inject.py` |
| FMS lab / L2–L3 formulas | Session budgets, panel smoke, formula finite scores | `test_fms_lab_smoke.py`, `test_fms_l2_formulas.py`, `test_fms_l3_formulas.py` |
| Entry autopsy | Hard≤30d vs survivor feature deltas | `test_fms_entry_autopsy.py` + `scripts/fms_entry_autopsy.py` |
| Universe / HK / as-of | Screens, native calendar, FX scale | `test_universe_isolation.py`, `test_hk_and_native_asof.py`, `test_momentum_parity_audit.py` |
| FMS panel coverage / sim floor | No coverage eject; MC ≥ `MIN_BACKTEST_START` | `pytest tests/test_fms_panel_coverage.py -q` |
| End-of-run chart snapshots | growth + portfolio HTML/PNG under `logs/chart_snapshots/` | `pytest tests/test_chart_export.py -q` |
| E2E smoke (mock) | Mini backtest without API | `scripts/setup_mock_universe.py` then `scripts/run_harness_smoke.py` |
| Fixed-date run | Weekend snap, data/warm-up bounds, CLI exit 2, `run_mode` metadata, manifest + registry, dashboard preview/disabled start, PID helpers | `pytest tests/test_run_period.py tests/test_run_cli_args.py tests/test_run_manifest.py tests/test_dashboard_run_controls.py tests/test_fixed_date_smoke.py -q` |
| Incremental parquet ensure | Case A/B/C merge; empty incremental keeps local; dashboard max=today / no cache checkbox | `pytest tests/test_ensure_history.py tests/test_dashboard_run_controls.py -q` |
| Dashboard app smoke | Whole `app.py` renders from mock state (imports, run controls, run-mode caption); no network | `pytest tests/test_dashboard_app_smoke.py -q` |
| Harness output isolation | Tests never write repo `logs/` (conftest `tmp_path` cwd; `Backtester(log_dir=...)`) | `pytest tests/test_harness_log_isolation.py -q` |

**2026-12-08 (v1.23.0):** Fix stale-cache skip bug (`exists()` ≠ fresh). `ensure_history` Case A/B/C; `DataFetcher` `start`/`end`; dashboard date pickers through today; `--no-fetch` CLI-only. FMS/N2 strategy untouched. How verified: `test_ensure_history` + `test_dashboard_run_controls` then full pytest + `--strict-fms`.

**2026-12-08 (v1.22.0):** Promote N2 to production defaults (900k/600k, max_positions=25, `daily_close_next_open` hard stop). FMS unchanged. v1.20.0 golden preserved via `tests/harness/legacy_v120.py`. How verified: harness-first then full pytest + `--strict-fms`. Docs: `STRATEGY_DESCRIPTION.md` rewrite.

**2026-12-07 (v1.21.0):** Step 3B–5 research plumbing (opt-in formulas, FMS cache, engine knobs, next-open HS, trailing/guard). Defaults stayed v1.20 until v1.22. Harnesses: `test_step25_*`, `test_step4_*`, `test_step45_*`, `test_step5_*`; lab under `research/fms_lab/`.

**2026-12-07 (v1.20.0):** Stable baseline as a forward change from v1.19.0 (no reset). Restored v1.15.x values: ACCUM 300k (FMS ≥7.5) / 200k (4.5–7.5), trend exit and Rescue at 1.5, liquidation 200k/day small and 1/20 large (small/large threshold 1M unchanged since v1.15.x). `check_momentum_sync.py` split into `[Policy & Universe Sync]` (pinned sha256 + Momentum HEAD drift, must match) and `[FMS Logic Sync]` (static score-contract comparison; DIVERGED warns, `--strict-fms` enforces); the removed Momentum `FMS_ACTION_CUT_*` comparison is gone. One-off `scripts/analyze_post_hardstop.py` deleted. Pre-push sweep removed dead script constants/aliases and unused imports (see CHANGELOG) and fixed the stale README Z-score paragraph. How verified: tests updated first (41 failed), then green; checker reports both sections IN SYNC against Momentum v5.3.0. Harnesses: `test_accum_budget_tiers`, `test_trend_exit_cut` (renamed from `test_trend_exit_cut_075`), `test_strategy_doc_parity`, `test_momentum_sync_logic`.

**2026-12-07 (v1.19.0):** ACCUM daily budget amounts inverted as an experiment (inverse pyramid): FMS ≥7.5 → 300k, 4.5 ≤ FMS < 7.5 → 500k. Constants renamed to tier names without KRW amounts (`FMS_CUT_ACCUM_HIGH/MID`, `ACCUM_BUDGET_HIGH/MID_FMS_KRW`). FMS thresholds, liquidation pace, L&I policy, `gate_none` unchanged; Momentum untouched (`check_momentum_sync.py` compares thresholds only). How verified: tests updated first and confirmed failing (10 failed), then green; +90k price cap now 390k (high tier) / 590k (mid tier). Harnesses: `test_accum_budget_tiers`, `test_strategy_doc_parity`, `test_trend_exit_cut_075`. Dead-code sweep: removed `StrategyEngine._fx`, `PRODUCTION_FMS_WEIGHTS`, `candidate_feature_columns`, `DataFetcher.fetch_batch_history` (no callers anywhere).

**2026-12-06 (v1.18.0):** Fixed-date backtest (`python -m src.main --start-date ... [--days N | --end-date ...] [--no-fetch]`) and dashboard mode selector with period preview. Weekday calendar (weekends only snap). Every run writes `run_manifest.json` and a `logs/run_registry.csv` row. Dashboard process control uses `logs/sim.pid` instead of `wmic`. No strategy change.

**2026-12-06 (v1.17.0):** Momentum v5.2.1 sync. Leveraged/inverse ETFs excluded from US/KR/HK (`core/universe_policy.py` byte mirror, `policy_data/SOURCE.json` pins commit `228710f` and sha256). Legacy substring heuristic removed (it had excluded INVH, LEVI, GPRO, PROK, FLEX, IMAX). Korean universe mirrored (933 symbols). Trend exit cut 1.5 → 0.75. Harnesses: `test_leveraged_inverse_policy`, `test_policy_source_integrity`, `test_trend_exit_cut_075`. Sync check: `python scripts/check_momentum_sync.py`.

**2026-12-06 (v1.16.3):** Monitoring log completeness: hard-stop / full trailing exit / liquidation sells / buys / liquidation start / rescue all log with `[YYYY-MM-DD]` sim date (no strategy change). Harness: `test_log_dates`.

**2026-12-06 (v1.16.2):** Monitoring log: trailing-stop / insufficient-cash lines carry `[YYYY-MM-DD]` sim date (no strategy change). Harness: `test_log_dates`.

**2026-12-06 (v1.16.1):** Universe min history aligned to Momentum (KR/HK/JP 63 bars; US 200); `korean_universe.csv` synced to Momentum (862). FMS numerically identical to Momentum v5.1.3. Harness: `test_universe_min_bars`.

**2026-12-06 (v1.16.0):** ACCUM budgets 500k/300k; liquidation 500k/day or 1/10 shares; production entry gate → `gate_none`; trailing full exit frees ACCUM slot (position still deleted at shares==0). Harnesses: `test_accum_budget_tiers`, `test_strategy_doc_parity`, `test_entry_gate`, `test_strategy_entry_gate`, `test_backtest_validity`.

**2026-12-05 (v1.15.6):** After each MC turn, export growth + portfolio charts to `logs/chart_snapshots/<sim>/run_N/` (HTML always; PNG via kaleido). How verified: mock history → HTML files; empty noop. Harness: `test_chart_export.py`.

**2026-12-05 (v1.15.5):** Rescue limited to Priority-2 `trend_exit` + FMS ≥ 1.5; Priority-3 `force_liquidity` never auto-rescues. How verified: P3 stays LIQ at FMS=8; P2 stamps reason + rescues; budgets unchanged. Harness: `test_strategy_doc_parity.py`, `test_trend_exit_gate.py`.

**2026-12-05 (v1.15.4):** Rescue = FMS ≥ 1.5 stops installment sells; then §3.B cuts. Not Top20 new-entry. Tradeable ignored on exit/rescue, still zeros buys. Harness: `test_strategy_doc_parity.py`, `test_new_entry_top20.py`.

**2026-12-05 (v1.15.3):** Misread Rescue as §3.B admit-only (superseded by v1.15.4).

**2026-12-05 (v1.15.2):** Same intent as v1.15.4 (FMS≥1.5 stop-sells).

**2026-12-05 (v1.15.1):** Interim §3.B-admit Rescue (superseded).

**2026-12-05 (v1.15.0):** Absolute FMS budget cuts (7.5/4.5/1.5, Momentum UI) + trend exit `FMS < 1.5`. How verified: cut boundaries 300k/200k/0; Tradeable False → 0; FMS&lt;1.5 → LIQUIDATING; new-entry tv&gt;0 only ≥4.5. Harnesses: `test_accum_budget_tiers.py`, `test_trend_exit_gate.py`, `test_new_entry_top20.py`, `test_zero_budget_buy.py`.

**2026-12-05 (v1.14.0):** FMS / Tradeable split (Momentum v5.1.0) — no FMS=-999 overwrite; `Tradeable`+`Filter_Status`; new entry + daily buy gate on Tradeable. How verified: DQ name → `Tradeable=False` + finite FMS ≠ -999 + MED3 `Filter_Status`; production `disqualified_symbols` no-op; legacy sparse still -999; non-tradeable blocked from admit/budget/Group1-above-midpoint. Harnesses: `test_tradeability_med3.py`, `test_fms_alive_pullback.py`, `test_accum_budget_tiers.py`, `test_audit_parity_fixes.py`, `test_new_entry_top20.py`.

**2026-11-17 (v1.13.16):** FMS `harmonize_calendar` **drops coverage filter** (keep short FX/listing suffixes); MC/Backtester start ≥ `MIN_BACKTEST_START` (~2017-08-24). Harness: `test_fms_panel_coverage.py`.

**2026-11-17 (v1.13.15):** Daily ACCUM buy budgets → **ACCUM-cohort FMS top-10 → 300k** (was universe-wide top-10). Else cohort median → 200k/0. Harness: `test_accum_budget_tiers.py`.

**2026-11-16 (v1.13.14):** Tradeability repeated-downside denominator → **MED3(close)** (Momentum v5.0.15 parity; was SMA5 / v5.0.12). Harness: `test_tradeability_med3.py`.

**2026-11-16 (v1.13.13):** Doc/code audit parity (slots, Group1 pool, small-lot SELL, −999 budget, rescue pending cancel, post-entry trail HWM). Harness: `test_audit_parity_fixes.py`.

**2026-11-16 (v1.13.12):** Zero ACCUM budget must not buy (fixes sub-100k 1-share fills). Harness: `test_zero_budget_buy.py`.

**2026-11-16 (v1.13.11):** Hard stop → **−12%** (`×0.88`); trailing reference → **prior-day 3d Close median** (was 5d SMA). Harness: `test_trailing_stop_hwm.py`.

**2026-10-05 (v1.13.10):** Tradeability repeated-downside denominator → **SMA5(close)** (Momentum v5.0.12; superseded by v1.13.14 MED3).

**2026-10-05 (v1.13.9):** ACCUM cohort FMS bottom half daily buy → **0** (stay ACCUM). Liquidity Group 2 → bottom-half by Day-T mark KRW ascending (replaces worst 1M return). Harness: `test_accum_budget_tiers.py`, `test_force_liquidate_group2.py`.

**2026-09-22 (v1.13.7 → v1.13.8):** Tried sizing ACCUM budgets by Naive Kelly (μ₂₀/σ²₂₀). Backtest showed **no material benefit** → **NO-GO**; production restored to **FMS** tiers; `src/logic/naive_kelly.py` removed. Recorded in `docs/PRODUCTION_BASELINE.md`.

## Local-only artifacts (do not commit)

`logs/fms_lab/**`, `logs/observe_*`, snapshots, parquet under `data/`, MC CSV dumps, one-shot lab runners. Keep only `logs/README.md` in git.
