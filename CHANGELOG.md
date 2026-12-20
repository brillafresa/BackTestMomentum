# Changelog

All notable changes to this project will be documented in this file.

## [Unreleased]

## [v2.1.0] - 2026-12-20

**Breaking default change.** Promote research trailing-rearm policy **T2** as the production default. The v2.0.0 B0 multi-fire champion stays bit-exact as preset `v2.0.0`. T1/T3/T4/T5 and average-cost lots stay in `research/trailing_rearm/`.

### Changed
- **Default strategy preset is now `v2.1.0`** (`src/logic/champion_rules.py`, `src/logic/trailing_rearm.py`). `Backtester`, the CLI, the dashboard run path, and Monte Carlo all use T2 unless told otherwise.
- **T2 rearm:** first fire matches W45D (`+10%` arm, `Low <= HWM × 0.93`, `ceil(40%)`, `no_rebuy_after_trailing`). On a trailing fill the engine stores that day's trigger HWM as `prev_hwm`, the backtester resets HWM to the fill-basis prior-day 3d median, and HWM keeps tracking MED3 while disarmed. Rearm requires `prior_3d_median > prev_hwm` **and** `>= avg × 1.10` (equality does not rearm). A later fire replaces `prev_hwm`. Full exit clears the trailing life. Adds stay blocked until full exit.
- **Production fill hook:** `Backtester.execute_orders` calls `on_trailing_fill` after the trailing fill and HWM reset. Engine-only T2 is not sufficient.
- **Frozen B0:** `--strategy-preset v2.0.0` still builds `ChampionStrategyEngine`. Research B0 remains bound to that frozen engine.

### Added
- `tests/test_t2_trailing_rearm.py`: isolated T2 harness, including the production Backtester fill hook.
- `scripts/verify_v2_parity.py` now also requires `v2.1.0` to match Stage 1 `logs/trailing_rearm/runs/T2__FIFO` exactly, while `v2.0.0` still matches W45D.

## [v2.0.0] - 2026-12-11

**Breaking default change.** Promote the Phase 2 research champion `W45D_P4_TrailMid` into `src/` as the production default. The v1.25.0 engine remains available bit-exact as the `legacy_v125` preset. The 2-axis state model, FMS, Tradeable, universe, and the `ensure_history` data path are unchanged.

### Changed
- **Default strategy preset is now `v2.0.0`** (`src/logic/champion_rules.py`, `src/logic/champion_engine.py`). `Backtester`, the CLI, the dashboard run path, and Monte Carlo all use it unless told otherwise.
- **Seven champion rules ported:**
  - (a) Hong Kong (`.HK`) excluded from new buys and from the breadth denominator.
  - (b) No rebuy after a trailing sell, until the position is fully closed.
  - (c) Trailing stop: arm at `+10%` (was `+7%`), trigger unchanged at `HWM × 0.93`, sell `40%` (was `50%`) rounded up with a 1-share minimum.
  - (d) `breadth_trend` regime brake: causal daily breadth of `FMS ≥ 4.5 & Tradeable` names, MA5 vs MA60 cooling, with a `3%` ratio floor and a `15`-name minimum. One condition gives `BRAKE_HALF`, both give `BRAKE_ZERO`.
  - (e) Per-market index gate on VOO (in KRW) for USA and `102110.KS` for KOR, with SMA50/SMA100 three-tier states. It combines with breadth by taking the stricter state.
  - (f) Dynamic daily budget: high tier `max(900k, equity × 0.40%)`, mid tier `max(600k, equity × 0.27%)`.
  - (g) Per-position cost cap `max(9M, equity × 4.5%)` KRW, applied to held names.
- **Strategy knob is now explicit.** `Backtester(strategy_preset=...)` and `python -m src.main --strategy-preset {v2.0.0,legacy_v125}` select the engine. `legacy_v125` is the plain `StrategyEngine`, which is unchanged from v1.25.0.
- **Index inputs:** `Backtester.run()` attaches VOO and `102110.KS` series from the existing storage layer after FX resolution. If inputs are missing, the index gate stays `NORMAL` and a warning is logged.
- **Documentation:** `STRATEGY_DESCRIPTION.md` rewritten to the v2.0.0 rules, with the v1.25.0 rules kept as Appendix A. `research/phase2_tuning/README.md` records the frozen champion.

### Added
- `tests/test_v2_champion_rules.py`: isolated synthetic-fixture harness (no yfinance or `DataFetcher`) covering each rule (a)–(g), breadth and index-gate tier transitions, the preset contract, and the CLI flag.
- `scripts/verify_v2_parity.py`: bit-exact parity gate. `v2.0.0` must match the W45D run artifacts. `legacy_v125` must match the v1.25.0 Final Gate `full__v125_prod` artifacts. Comparison uses `assert_frame_equal(check_exact=True)` on equity curve, fills, and status events.

### Pinned
- All tests and research runners that assert v1.25.x behavior now pass `strategy_preset="legacy_v125"` explicitly, without changing their expected values. Examples are the two-axis, N2 defaults, step 4/4.5/5 opt-ins, final gate, and wave runners. `tests/test_strategy_doc_parity.py` runs on the champion default.

### Research reference (W45D, full period 2018-01-01 .. 2026-12-07, 300M KRW, 0.20% one-way)
- Net CAGR `+20.61%`, Net MDD `-23.52%`, Net Sharpe `0.99`, vs VOO `+4.42%`. Legacy `v125_prod` on the same run: Net CAGR `+9.64%`, MDD `-22.79%`.

## [v1.25.1] - 2026-12-10

Add the isolated **Final Gate Verification Harness & Benchmark/Cost-Sensitivity Suite** (`research/final_gate/`) comparing forward-patched `v1.13.16` (`#1-#10` defect/infra/universe fixes applied, `#11-#21` strategy rules verbatim) against unmodified production `v1.25.0` across `full` (`2018-01-01..2026-12-07`), `ytd2026_clean`, and `ytd2026_snapshot` (`config/initial_snapshot_20260101.json.bak`), and sync harness/documentation SSOTs.

### Added
- **Isolated Final Gate Harness (`research/final_gate/`)**:
  - `strategy_v113.py`: Verbatim `5300870` (`v1.13.16`) `StrategyEngineV113` with `#2` trailing full-exit slot release and `#4` duplicate-index guard, plus `V113Minus999FmsProvider` restoring `#11` (`~Tradeable -> FMS=-999.0`) on top of shared `cache_pure` (`universe_prod` + `Vol20_Ann`).
  - `run_final_gate.py`: Parallel (`workers=4`) 6-run sweep writing isolated artifacts under `logs/final_gate_v113_vs_v125/runs/` without touching `src/`.
  - `report_final_gate.py`: Generates Q1 (`v1.25.0` vs `v1.13.16`) and Q2 (`VOO KRW/USD`, `VOO+Cash`, `QQQ KRW`, `102110.KS`, Alpha/Beta/IR/Capture/1Y&3Y rolling win rate, FIFO round-trip Win Rate & Profit Factor, and `0.10%/0.20%/0.30%` one-way transaction-cost sensitivity) reports under `logs/final_gate_v113_vs_v125/reports/`.
  - `research/final_gate/tests/` (`test_final_gate_v113.py`, `test_report_final_gate.py`, 15 isolated tests): Verifies every backport/original rule (`#2`, `#3`, `#4`, `#11`, `#12`, `#13-#19`), `initial_snapshot` parity, and report/cost-drag math.
- **Documentation Sync**: Updated `TODO.md`, `HARNESS_RULES.md`, `.cursorrules`, `README.md`, and `src/metadata.py` (`v1.25.1`).

### Unchanged
- Production trading engine, FMS formula (`alive_pullback_v5`), universe policy, and all `src/logic/` / `src/engine/` behavior remain identical to `v1.25.0`.

## [v1.25.0] - 2026-12-09

Consolidate **`Prod_v124`** (OUT unified / no 1.5 Rescue + `force_liq_on_cap=True` + current US 1st-stage prefilter) as the official production strategy after Clean Stage 3 Core-4 verification, refactor the position state model to the explicit 2-axis `SlotStatus` × `ActionStatus` design (zero behavior change), permanently harden incremental Parquet merges against split seams, and overhaul `STRATEGY_DESCRIPTION.md`.

### Added
- **2-Axis State Model (`src/logic/strategy.py`, `src/engine/backtester.py`, `src/logic/initial_snapshot.py`)**:
  - Added explicit `SlotStatus` (`IN`, `OUT`) and `ActionStatus` (`BUY`, `HOLD`, `SELL_TREND`, `SELL_FORCE`, `WATCH`) enums, `position_state(pos)` helper, and first-class `Position` properties/helpers (`slot`, `action`, `is_in`, `is_out`, `is_selling`, `set_in_action`, `enter_in`, `enter_out`).
  - `Backtester.record_state` (`holdings`) and `status_events` now record `slot` and `action` alongside the backward-compatible `status` field.
  - Added `tests/test_two_axis_state_model.py` verifying all 5 state combinations, transitions, ledger fields, and bit-exact `Prod_v124` parity before/after refactoring.
- **Data Seam Repair Utility (`scripts/repair_split_seams.py`)**:
  - Parallel (`workers=4`) scanner and atomic full-history re-fetcher for split-seam jumps and stale Parquets; eliminated 98.7% of `2026-03-30` (467 → 6) and 93.0% of `2025-12-15` (57 → 4) seam jumps across `data/`.
- **Stage 3 Prefilter Archive (`research/fms_lab/*_stage3_prefilter*.py`, `tests/test_stage3_prefilter_plumbing.py`)**:
  - Archived US 1st-stage prefilter & Clean Core-4 verification runners/reports (`Prod_v124` confirmed over `Legacy_v123` on Full/YTD2026 and retained with current US prefilter).

### Fixed
- **Incremental History Seam Protection (`src/data/ensure_history.py`, `tests/test_ensure_history.py`)**:
  - Case B incremental updates now fetch a 14-day overlap window and validate `Close` / `Adj Close` relative mismatch (`> 0.5%`) and boundary jumps (`> 50%`), automatically falling back to a full-history refresh (`full_fallback`) while preserving local data on empty fallback.
- **Subset Universe Cache Replay (`src/engine/fms_cache.py`, `src/engine/backtester.py`, `src/logic/entry_gate.py`)**:
  - Prevented unscored in-universe tickers (e.g., negative Yahoo `Adj Close` exclusions) from triggering live `FMSCalculator` fallback when replaying subset `universe_subdir` masks; added `extra_columns` and `supports_entry_gate` replay checks.

### Changed
- **`STRATEGY_DESCRIPTION.md`**: Rewritten as a human-readable SSOT documenting the 2-axis `SlotStatus` × `ActionStatus` model, full Mermaid state transition diagram, 5-step daily pipeline, and exact numeric rules with concrete examples.
- **`.gitignore`**: Added `*.bak` and `config/*.bak` to prevent local snapshot backups from being tracked.

### Unchanged
- Production trading behavior (`Prod_v124` / N2 + Exp_A OUT unification), production FMS (`alive_pullback_v5`), Momentum policy/FMS strict sync contract, and v1.20.0 golden reproduction via `tests/harness/legacy_v120.py`.

## [v1.24.0] - 2026-12-09

Promote **Exp_A** (2-axis IN/OUT unification — 1.5 Rescue removed, `LIQUIDATING` readmit via Top-20 & FMS ≥ 4.5 & Tradeable & open slot; `force_liq_on_cap=True` kept) to production default. Rejected Exp_B (`replace_weakest_at_cap`) removed.

### Changed
- **OUT Unification / No 1.5 Rescue (`unify_out_no_rescue=True` default)**:
  - Removed automatic `FMS >= 1.5` Rescue for `LIQUIDATING` positions (`trend_exit` and `force_liquidity` both stay on the OUT axis).
  - `LIQUIDATING` positions can re-enter `ACCUMULATING` (`readmit`) only through the unified Top-20 & `FMS >= 4.5` & `Tradeable` & price-cap & open-slot gate, immediately cancelling same-day/pending liquidation sells and joining `potential_buys` for same-day installment buying.
  - Tickers moved to `LIQUIDATING` by `force_liquidity` on Day T are blocked from same-day `entry2` readmit (`displaced_today`).
  - `_fms_meta` records `unify_out_no_rescue: true` (propagated to `run_manifest.json` and `simulation_state.json`).
  - Legacy `unify_out_no_rescue=False` opt-in retained only for `LEGACY_V120_*_KWARGS` golden reproduction.
- **FMS Cache (`src/engine/fms_cache.py`)**:
  - `ensure_fms_cache_coverage` auto-extends missing date ranges, inherits `chunk_days`, aligns chunk grid to on-disk manifest origin so sub-window ensures do not rebuild existing chunks, and deduplicates duplicate ticker indices.
  - `_finite_fms` in `src/logic/strategy.py` safely handles duplicate-index `pd.Series`.
- **Docs**: `STRATEGY_DESCRIPTION.md` updated to the 2-axis IN/OUT + `readmit` model.

### Removed
- Rejected `Exp_B` (`replace_weakest_at_cap`, `LIQ_REASON_DISPLACEMENT`, `TRANSITION_DISPLACEMENT`, displacement helpers) and temporary experiment script `scripts/exp_out_unified_replacement.py`.

### Unchanged
- Production FMS (`alive_pullback_v5`), N2 budgets (900k/600k), `max_positions=25`, `force_liq_on_cap=True`, hard stop (`daily_close_next_open`, −12%), trailing stop (±7% intraday Low), L&I policy mirror, and Momentum sync contract.

## [v1.23.0] - 2026-12-08

Data-layer fix: local parquet is no longer treated as fresh merely because the file exists. Dashboard fixed-date UI can select through today; FMS / N2 strategy defaults unchanged.

### Added
- `src/data/ensure_history.py`: Case A (missing → full `period` fetch), Case B (stale → `start`/`end` incremental merge + dedupe), Case C (covers `needed_end` / `market_last` → skip). Empty incremental never overwrites local bars.
- `DataFetcher.fetch_history(..., start=, end=)` range mode (yfinance); `period` path unchanged for FX / cold start.
- Harness `tests/test_ensure_history.py` (MockFetcher + tmp StorageManager; no network).

### Changed
- `prepare_data` / fixed-date `main`: ensure REFERENCE through **today** before `get_data_bounds`, then ensure master through `period.end` (or today for dry/full).
- `MonteCarloRunner` VOO benchmark uses the same ensure path when `fetch_benchmark=True`.
- Dashboard: removed `--no-fetch` checkbox; caption documents auto incremental. Start/end `max_value` = **today**; end-date default = today; preview uses `ui_bounds.last = max(cache_last, today)` so selection past stale cache is allowed (CLI still ensures before resolve).

### Unchanged
- N2 production strategy defaults (v1.22.0); `fms_features` / `fms_indicators`; Momentum sync contract.

## [v1.22.0] - 2026-12-08

Promote Step 4.5 **N2** engine rules to production defaults. FMS stays `alive_pullback_v5` (`fms_features` / `fms_indicators` untouched). Opt-in kwargs remain for lab/legacy. v1.20.0 golden history is preserved by passing explicit legacy kwargs in harnesses.

### Changed
- **ACCUM daily budgets**: `FMS >= 7.5` → **900k** KRW; `4.5 <= FMS < 7.5` → **600k** KRW (was 300k / 200k).
- **`max_positions`**: default **25** (was 100); `force_liq_on_cap=True` unchanged.
- **Hard stop**: default `hard_stop_mode="daily_close_next_open"` — Close ≤ avg×0.88 → block same-day ACCUM, fill next Open (was intraday Low immediate).
- Trailing stays `intraday_low` +7%/−7%; `intraday_hard_stop_guard_pct=None` (Step 5 guards remain opt-in only).
- Dashboard shows production knobs from `simulation_state` metadata; launch path still uses engine defaults with no overrides.
- `STRATEGY_DESCRIPTION.md` rewritten as N2 SSOT (state diagram + slot/rescue notes).

### Docs / harness map
- `research/fms_lab/README.md`, `tests/fixtures/golden/README.md`, `TODO.md` / `HARNESS_RULES.md` / `.cursorrules` updated for Steps 3B–5 and N2 promote.

### Unchanged
- Production FMS scorer/features; liquidation pace 200k/1/20; trend exit / rescue at 1.5; Top20 + Tradeable entry; L&I policy mirror.

## [v1.21.0] - 2026-12-07

Opt-in Step 3B research plumbing. The default run is unchanged: production `alive_pullback_v5` frames and the v1.20.0 mock backtest history are bit-identical to golden fixtures captured before the change, and `check_momentum_sync.py --strict-fms` stays IN SYNC (`fms_features.py` / `fms_indicators.py` untouched).

### Added
- `src/logic/fms_lab/formulas_step25.py`: Step 2.5 candidates `step25_m4_r3m_r4m_bridge`, `step25_s1_invariant_core`, `step25_q4_mid_support` ported verbatim from `research/fms_lab`, plus extra as-of features `R_6M`, `R2_4M`, `R2_6M`, `Vol60_Ann`. Engine FMS = `k * raw` with frozen k (M4 6.234 / S1 4.847 / Q4 6.039) fit only on research panel rows `asof < 2023-01-01`, `tradeable == True`.
- `FMSCalculator.calculate_fms_multi`: one shared KRW / `harmonize_calendar` / Tradeable pass scored by several formula IDs; `calculate_fms` delegates to it.
- `--fms-formula` CLI option (default production) and `backtester_kwargs_for`.
- `Backtester(fms_provider=..., write_state=...)`: optional precomputed universe/FMS provider (formula and `gate_none` checked) and skipping the per-day state JSON (last day still written). New in-memory ledgers `fills` and `status_events`.
- `src/engine/fms_cache.py`: parallel, resumable daily universe + FMS cache builder and `CachedFmsProvider` (live fallback for held names outside the cached universe).
- Harnesses: `test_step25_formula_option`, `test_calculate_fms_multi`, `test_fms_cache_replay`, `test_backtester_ledger`, `test_main_fms_formula_arg`; golden fixtures under `tests/fixtures/golden/`; world builder `tests/harness/step3b_world.py`.

### Unchanged
- All strategy constants, cuts, budgets, stops, liquidation pace, universe rules, policy mirror, FMS production scorer and features.

## [v1.20.0] - 2026-12-07

Stable baseline, as a forward change from v1.19.0 (no reset or commit restore). The v1.15.x strategy values come back; everything else added in v1.16.0–v1.19.0 stays.

### Changed
- **ACCUM daily budgets**: `FMS >= 7.5` (Tradeable) stays **300k**; `4.5 <= FMS < 7.5` (Tradeable) **500k → 200k** KRW; else 0. The +90k one-share cap follows: 390k (high tier) / 290k (mid tier).
- **Trend exit / Rescue cut** `FMS_CUT_EXIT`: **0.75 → 1.5**. Exit when FMS < 1.5; Priority-2 Rescue when FMS ≥ 1.5. The 0.75 ≤ FMS < 1.5 band exits again.
- **Liquidation pace**: small lot (start value ≤ 1M KRW) **500k → 200k**/day; large lot **1/10 → 1/20** of start shares/day (`LIQ_LARGE_SLICE_DAYS = 20`). The 1M small/large threshold is unchanged; `git show 4065fa4` (v1.15.6) vs `2f63a9c` (v1.16.0) confirms v1.16.0 never changed it.
- `src/logic/strategy.py` comments and docstrings no longer cite Momentum `FMS_ACTION_CUT_*` / UI 적립·편출 (removed upstream in Momentum v5.3.0); the cuts are BackTest-owned. No logic change besides the constant values.
- **`scripts/check_momentum_sync.py`** has two sections:
  - `[Policy & Universe Sync]` (must match, else exit 1): local files vs `SOURCE.json` sha256, pinned commit vs local bytes, **new** Momentum `--momentum-ref` (default `HEAD`) vs pinned copies (upstream drift), curated L&I list. `SOURCE.json` stays pinned at `228710f`.
  - `[FMS Logic Sync]` (watch): static score-contract comparison of Momentum `core/fms_features.py` / `core/indicators.py` vs BackTest. It checks the production identity constants, `PRODUCTION_ALIVE_PULLBACK_PARAMS` and `PRODUCTION_FMS_COLUMNS`, and requires strict AST equality (docstrings ignored) for the scorer and its in-module closure, the production feature helpers and the shared indicators. BackTest lab features are allowed only as additions: `_symbol_features` / `build_panel_feature_frame` must keep every Momentum statement in order, `FEATURE_DIRECTION` must be a superset, and lab keys stay out of production columns. The `score_production_fms_features` default path must use the production params. `harmonize_calendar` coverage is reported as `INFO: known intentional difference (v1.13.16)`. `DIVERGED (experimental)` is a warning by default and fails with `--strict-fms`.
  - Removed the Momentum `config.FMS_ACTION_CUT_*` comparison, the `config.py` probe (replaced by `git rev-parse --verify`), and the `StrategyEngine` import.
  - Momentum is still read only via `git show` + `ast`; nothing is executed or written.

### Removed
- `scripts/analyze_post_hardstop.py` (one-off read-only analysis, never committed) and its output `logs/post_hardstop_analysis.csv`. No references remain.
- Dead code found by a repo-wide reference sweep over `src/`, `scripts/`, `tests/` and `.bat` files (each name occurred only at its definition):
  - `scripts/purge_obsolete_backtests.py`: `KEEP_NAMES`. Never read, and it implied protection the purge logic does not need, because the purge only touches `snapshots/run_*`, `simulation_state.json` and `analysis/alpha_analysis_*.json`.
  - `scripts/analyze_backtest_logs.py`: `equity_frame_from_history` (alias of `equity_frame_from_snapshots`).
  - `scripts/calibrate_fms_l1.py`: `PARAM_KEYS`.
- Unused imports: `local_to_krw` (`tests/test_backtest_validity.py`), `Set` (`purge_obsolete_backtests`), `copy` / `List` (`calibrate_fms_l1`), `Optional` / `SEED` (`fms_entry_autopsy`), `apply_gate_mask` (`eq_calibrate_dual`).
- Kept on purpose: `src/logic/fms_*` and `src/logic/fms_lab/` (protected in this release; leftover imports in `fms_lab/panels.py` / `eq_session.py` are left for a separate lab cleanup), provenance IDs, Momentum-ported `align_bday_ffill`, FMS lab panel I/O helpers.

### Docs
- README "FMS parity with Momentum" no longer describes the retired v4 watchlist-relative Z-score reference batch; it now states the v5 absolute `alive_pullback` score and the two-section sync check. The universe section notes the HK mirror.

### Unchanged
- Constant names `FMS_CUT_ACCUM_HIGH/MID`, `ACCUM_BUDGET_HIGH/MID_FMS_KRW`; FMS cuts 7.5 / 4.5; production `gate_none`; hard −12%; trailing (3d median, +7% arm, −7% trigger, 50%); FIFO average price; snapshot schema; all `src/logic/fms_*`; L&I policy mirror and `policy_data/` (incl. `SOURCE.json`); `korean_universe.csv`; `UniverseSimulator` memoization; fixed-date run, registry, manifest, run controls, PID stop.

### Impact
- Results are not comparable with v1.16.0–v1.19.0. Trend exits fire more often than under the 0.75 cut, mid-tier names accumulate more slowly, and liquidations take longer (20 days for large lots).

### Verification
- Tests were updated first and confirmed failing (41 failed, 269 passed against v1.19.0 code), then green after the change.
  - `test_accum_budget_tiers`: high 300k / mid 200k; exit 1.5, liquidation 200k and 20 days guarded; amount-free name guard kept.
  - `test_trend_exit_cut` (renamed via `git mv` from `test_trend_exit_cut_075`): 1.4999 exits, 1.5 holds, Rescue ≥ 1.5, the former 0.75–1.5 band exits.
  - `test_trend_exit_gate`: 1.5 boundary.
  - `test_strategy_doc_parity`: Rescue then 5.0 → 200k / 9.0 → 300k; mid-tier cap 280k bought / 300k skipped; high tier 380k / 400k; large lot 100 start shares → 5/day.
  - `test_audit_parity_fixes`: small-lot one-share progress at a 200k target (renamed without `500k`).
  - New `test_momentum_sync_logic` (23 tests, synthetic sources): identical → IN SYNC; lab additions → IN SYNC; params / identity / scorer / closure-helper / feature-helper / statement edits → DIVERGED; `FEATURE_DIRECTION` superset; production default path; `harmonize_calendar` → INFO only; policy HEAD drift → MISMATCH (CSV CRLF ignored); no `FMS_ACTION_CUT` / `StrategyEngine` in the checker; missing repo → exit 2.
- Final state: full pytest 310 passed; `scripts/run_harness_smoke.py` pass; `python scripts/check_momentum_sync.py` against sibling Momentum v5.3.0 (`5822192`) → both sections `IN SYNC`, exit 0 (also with `--strict-fms`).

## [v1.19.0] - 2026-12-07

Experiment: invert the two daily ACCUM budget amounts (inverse pyramid, to soften chasing the highest FMS). Amounts only; no other strategy change.

### Changed
- **ACCUM daily budgets**: `FMS >= 7.5` (Tradeable) **500k → 300k** KRW; `4.5 <= FMS < 7.5` (Tradeable) **300k → 500k** KRW; else 0 (unchanged).
- **Constant names** no longer embed KRW amounts: `FMS_CUT_500K` → `FMS_CUT_ACCUM_HIGH` (7.5), `FMS_CUT_300K` → `FMS_CUT_ACCUM_MID` (4.5), `ACCUM_BUDGET_HIGH` → `ACCUM_BUDGET_HIGH_FMS_KRW` (300_000), `ACCUM_BUDGET_MID` → `ACCUM_BUDGET_MID_FMS_KRW` (500_000). No compatibility aliases (only the sync script, one test and the baseline command referenced the old names).
- `scripts/check_momentum_sync.py`: uses the new names; still compares FMS thresholds only (7.5 / 4.5 / 0.75). KRW amounts are not compared, so Momentum stays untouched and the check remains in sync.

### Removed (dead code; no caller in `src/`, `tests/`, `scripts/`, `.bat` entry points)
- `StrategyEngine._fx` (private FX helper never called; sizing uses `local_to_krw` / `_share_price_krw`) and its now-unused `fx_rate_to_krw` import.
- `fms_features.PRODUCTION_FMS_WEIGHTS` (back-compat alias of `LEGACY_SPARSE_FMS_WEIGHTS`; no importer left) and `fms_features.candidate_feature_columns` (unused scratch-refit helper).
- `DataFetcher.fetch_batch_history` (unused; `src/main.py` calls `fetch_history` per ticker) and its unused `typing` imports.
- Unused `numpy` / `pytest` imports in `tests/test_strategy_doc_parity.py`.
- Kept on purpose: provenance IDs (`PRODUCTION_SNAPSHOT_ID`, `PRODUCTION_ENTRY_GATE_SESSION`), Momentum-ported indicators (`align_bday_ffill`, `ytd_return`; 1:1 port of Momentum `core/indicators.py`), FMS lab I/O helpers.

### Unchanged (pinned by `tests/test_accum_budget_tiers.py`)
- FMS thresholds 7.5 / 4.5 / 0.75, liquidation pace (small 500k/day, large 1/10), hard −12% / trailing stops, Top20 new-entry rank, leveraged/inverse policy, production `entry_gate = gate_none`.

### Impact
- The +90k one-share price cap follows the budget: high tier (FMS ≥ 7.5) now skips shares above 390k, mid tier (4.5–7.5) up to 590k.
- Results are not comparable with v1.18.0 and earlier. Momentum keeps its own amounts (300k / 200k); the BackTest amounts are an intentional experimental deviation.

### Verification
- Tests were updated first and confirmed failing (10 failed against v1.18.0 code), then green after the change: `test_accum_budget_tiers` (new boundary values, constant values/names, fixed-item guards), `test_strategy_doc_parity` (Rescue then tiers 5.0→500k / 9.0→300k; +90k cap 550k bought / 600k skipped at FMS 5.0, 380k bought / 400k skipped at FMS 8.0), `test_trend_exit_cut_075`.
- `python scripts/check_momentum_sync.py` → in sync with pinned Momentum commit.
- Quant harnesses added or changed on 2026-12-07 (all Mock data, no network):
  - `test_accum_budget_tiers`: boundaries 7.5 / 7.49 / 4.5 / 4.49 → 300k / 500k / 500k / 0; Tradeable=False → 0; cohort size irrelevant; constant values; no KRW amount in `FMS_CUT_*` / `ACCUM_BUDGET_*` names and legacy names absent; fixed items (exit 0.75, liq 500k and 1/10, hard 0.88, trailing 1.07 / 0.93 / 3d, Top20, production `gate_none`).
  - `test_strategy_doc_parity`: tier sizing after Rescue and the per-tier +90k cap (helper `_buy_tickers_for_held`).
  - `test_trend_exit_cut_075`: thresholds asserted through the new names.
- Final state: full pytest 284 passed, `scripts/run_harness_smoke.py` pass, imports of `src.main`, `src.dashboard.app` (AppTest smoke) and `src.data.us_listed_universe` (all `.bat` entry points) checked.

## [v1.18.0] - 2026-12-06

Fixed-date backtest in the CLI and dashboard. No strategy change; random runs keep their previous behaviour.

### Added
- **Fixed-date run**: `python -m src.main --start-date YYYY-MM-DD [--days N | --end-date YYYY-MM-DD] [--no-fetch]`. Default length 252 business days after the start. One run; report `logs/simulation_report_fixed.csv`; simulation id `fixed_<timestamp>`.
- `src/logic/run_period.py`: weekday calendar (weekend start → next Monday, weekend end → previous Friday; weekday holidays unchanged), validation against `MIN_BACKTEST_START`, the 200-session warm-up and the local data window of VOO and 102110.KS. Invalid periods raise `RunPeriodError`; the CLI prints a Korean message and exits with code 2 before heavy data collection.
- `--no-fetch`: reuses only the local Parquet cache left by earlier runs, including the VOO benchmark (missing symbols are skipped and counted). Dashboard checkbox "이전 실행에서 남은 로컬 캐시 재사용 (--no-fetch)" defaults to off, so the default run fetches missing data.
- Run metadata: `simulation_state.json` metadata has `run_mode` (`random` / `fixed_date` / `unspecified`) and `run_period` (requested and applied dates, decision days, snap reason). History rows carry `run_mode` and the applied start/end.
- `src/engine/run_registry.py`: `run_manifest.json` per run (written before the loop, so it exists even without event snapshots) and cumulative `logs/run_registry.csv` for comparing random and fixed runs. Report CSVs gain a `run_mode` column.
- Dashboard (`src/dashboard/run_controls.py`): random / fixed-date mode, live preview of the applied period, start button disabled on invalid input, "stop the running run and start" confirmation.
- Harnesses: `test_run_period`, `test_run_cli_args`, `test_run_manifest`, `test_dashboard_run_controls` (Streamlit AppTest), `test_fixed_date_smoke`.

### Fixed
- Dashboard start/stop no longer relies on `wmic` (not available on current Windows, so the old cleanup silently did nothing). `src/engine/run_process.py` uses the PID file `logs/sim.pid` and stops only that process tree.
- Dashboard ignores a `simulation_state.json` older than the latest start click ("새 실행 대기 중"), so a new run does not show the previous run's results.
- **Harness/production log separation**: pytest runs that built a `Backtester` from the repo root overwrote production `logs/simulation_state.json` (the dashboard then showed mock results). `tests/conftest.py` now runs every test from its own `tmp_path`; `Backtester` takes an injectable `log_dir` (default `logs`, unchanged), used by `scripts/run_harness_smoke.py` instead of patching attributes after construction. Guard: `tests/test_harness_log_isolation.py`.

### Removed
- `SymbolLoader.load_csv_symbols` (unused since v1.17.0 switched the master list to policy-filtered frames). `SymbolLoader` messages now go through `logging` instead of `print`. Unused imports dropped (`numpy` in `src/logic/universe.py`, typing names in `scripts/check_momentum_sync.py`).

### Verification (harnesses built on 2026-12-06 and how they were checked)
- **Quant / FMS logic (v1.17.0)**: `test_leveraged_inverse_policy` (curated US L&I incl. CHAU/CWEB/SJB blocked; KRX `TrackingLabel`; HK code ranges; Korean keywords; ordinary names INVH/LEVI/GPRO pass), `test_policy_source_integrity` (byte/sha256 pins vs Momentum `228710f`), `test_trend_exit_cut_075` (exit at FMS < 0.75, rescue at ≥ 0.75, budget cuts 7.5/4.5 unchanged). Read-only `scripts/check_momentum_sync.py` reports in sync.
- **Run period (v1.18.0)**: `test_run_period` (weekend snap, 252 days → 253 decision days, every `RunPeriodError` code), `test_run_cli_args` (old modes unchanged; invalid combos and periods exit 2 before data collection), `test_run_manifest`, `test_dashboard_run_controls` (Streamlit AppTest: preview, error, disabled start; PID helpers), `test_fixed_date_smoke` (mock E2E: history ends on the applied end; `run_mode` random / fixed_date / unspecified), `test_harness_log_isolation`, `test_dashboard_app_smoke` (whole `app.py` rendered by AppTest from a mock run; no network).
- Feature harnesses were written before implementation and confirmed failing first; final state: full pytest 278 passed, harness smoke pass, CLI error path exit 2 on real data, dashboard default / preview / error states checked in a browser.

## [v1.17.0] - 2026-12-06

Sync from Momentum v5.2.1 (commit `228710f`; v5.2.0 policy `77e863d`). Strategy-visible changes: leveraged/inverse exclusion and trend-exit cut.

### Changed
- **Leveraged / inverse ETFs excluded** from US, KR and HK universes and new entries (Momentum `core/universe_policy.py`, byte-identical copy in `src/logic/universe_policy.py`). Evidence order: KRX `TrackingLabel`, HKEX L&I code ranges, US curated list (57 historical US L&I tickers plus v5.2.1 `CHAU`, `CWEB`, `SJB`), Korean keywords, fund-context name rules. Korean alphanumeric listings (`0112X0.KS`, `0102X0.KS`) and ordinary stocks are not excluded.
- **Trend-exit cut** `StrategyEngine.FMS_CUT_EXIT`: 1.5 → **0.75** (Momentum `FMS_ACTION_CUT_EXIT`). Exit when FMS < 0.75; rescue when FMS ≥ 0.75. Budget cuts 7.5 / 4.5 unchanged.
- **Korean universe mirrored** from Momentum: `universe/korean_universe.csv` now 933 rows (`Symbol,Name`), was 862 symbols.
- **Legacy substring heuristic removed** from `UniverseSimulator.is_leveraged_or_inverse`. It falsely excluded ordinary stocks such as INVH, LEVI, GPRO, PROK, FLEX and IMAX.
- `UniverseSimulator` and `SymbolLoader` take injectable `tracking_labels` / `denylist`. The verdict is memoized per (ticker, name); results are unchanged.

### Added
- `src/data/policy_snapshot.py`: loaders mirroring Momentum `universe_utils` (`load_krx_tracking_labels`, `load_us_leveraged_inverse_denylist`). Same names and fail-open behaviour; default paths resolve from the repository root, not the cwd.
- `policy_data/` with `krx_etf_tracking_multiple.csv` and `SOURCE.json` (Momentum commit and sha256 per mirrored file). `us_leveraged_inverse_etfs.csv` is intentionally absent, as in Momentum.
- `scripts/check_momentum_sync.py`: read-only comparison with the pinned Momentum commit (file hashes, exit and budget cuts, curated list). Exit 0 means in sync.
- Harnesses: `tests/test_leveraged_inverse_policy.py`, `tests/test_policy_source_integrity.py`, `tests/test_trend_exit_cut_075.py`.

### Impact
- Results change versus v1.16.x. Leveraged/inverse names are blocked, including the previously unblocked `CHAU`, `CWEB`, `SJB`. 27 US L&I names that BackTest had bought in past runs are now blocked by the curated list. 29 US and 2 Korean ordinary names are newly allowed after false-positive removal. Trend exits now fire only at FMS < 0.75, so they are less frequent than with the old 1.5 cut.
- New Korean listings (about 110) need data collection on the next `run_simulation.bat`.

## [v1.16.3] - 2026-12-06

### Added
- **Monitoring log (sim-date prefix `[YYYY-MM-DD]` on every line; no strategy change; `tests/test_log_dates.py`)**:
  - `Executed Hard Stop` (previously no log); `Executed Trailing Stop Exit` for full trailing exits (previously silent); trailing-half line now reports actual filled qty.
  - `Executed Liquidation Sell` for every liquidation installment / force-liq fill, with `reason=` and `(position closed)` on the last one.
  - `Bought <ticker>` for every ACCUM / new-entry / seed BUY fill (INFO — logs are longer).
  - `Liquidation started` (with reason) and `Rescued ... back to ACCUMULATING` on status changes (`Backtester._log_status_changes`).
  - `No price for ...` warning and seed-injection line now use the same date-only prefix.

## [v1.16.2] - 2026-12-06

### Changed
- **Monitoring log**: `Executed Trailing Stop Half` and `Insufficient cash` lines now start with the simulation date `[YYYY-MM-DD]` (wall-clock timestamps are not market dates, so repeated trailing sells on one ticker looked like duplicates). Trailing line also shows sold qty, exec price and shares left. No strategy change; harness `tests/test_log_dates.py`.

## [v1.16.1] - 2026-12-06

### Changed
- **Universe min history (Momentum parity)**: KR/HK/JP (`.KS/.KQ/.HK/.T`) now need only **63 bars** (FMS minimum) instead of the BackTest-only 200-bar gate. US still needs 200 bars (local SMA200 screen). Constants `MIN_BARS_BYPASS_MARKETS` / `MIN_BARS_US` in `src/logic/universe.py`; harness `tests/test_universe_min_bars.py`.
- **`universe/korean_universe.csv`**: synced to Momentum (809 → 862 symbols; +53 mostly alphanumeric-code ETFs, sorted). HK list already identical. Production run needs a data fetch for the new symbols; past backtest results will differ.

### Verified
- Numeric FMS parity vs Momentum v5.1.3 (synthetic KR + fixtures): max |ΔFMS| = 0.0; Tradeable / Filter_Status / ranks identical. No FMS code change required.

## [v1.16.0] - 2026-12-06

### Changed
- **ACCUM daily budgets**: Absolute cuts now **≥7.5 → 500k**, **≥4.5 → 300k** (was 300k / 200k); hold / Tradeable=False still 0.
- **Liquidation pace**: Small (≤1M KRW start) sells **500k**/day (was 200k); large sells **1/10** of start shares/day over ~10 days (was 1/20).
- **Production entry gate**: Score B defaults to **`gate_none`** (removes `Vol20_Ann > 0.45` new-entry filter). Lab may still inject `gate_vol_cap`.
- **Trailing full exit**: When trail qty covers all shares, ticker joins `positions_to_close_intraday` so ACCUM slots free same day (position still deleted on fill at shares==0 — no ghost LIQUIDATING).

### Verification (harness)
- Budgets / rescue tiers: `python -m pytest tests/test_accum_budget_tiers.py tests/test_strategy_doc_parity.py -q`
- Entry gate off + lab vol-cap: `python -m pytest tests/test_entry_gate.py tests/test_strategy_entry_gate.py -q`
- Liq pace / full-exit lifecycle: `python -m pytest tests/test_strategy_doc_parity.py tests/test_backtest_validity.py tests/test_audit_parity_fixes.py -q`
- Full isolation: `python -m pytest tests/ -q` then `python scripts/run_harness_smoke.py`

## [v1.15.6] - 2026-12-05

### Added
- **End-of-run chart snapshots**: After each Monte Carlo turn, write growth + portfolio charts to `logs/chart_snapshots/<simulation_id>/run_<N>/` (HTML always; PNG when `kaleido` is installed). Module: `src/engine/chart_export.py`. Wired from `MonteCarloRunner` so overnight `run_dashboard` / `--full` runs accumulate images even if Streamlit is idle.

### Verification (harness)
- `python -m pytest tests/test_chart_export.py -q`
- Full isolation: `python -m pytest tests/ -q`

## [v1.15.5] - 2026-12-05

### Changed
- **Rescue scope**: Only **Priority-2** (`liquidation_reason=trend_exit`) LIQUIDATING names auto-rescue on **FMS ≥ 1.5**. **Priority-3** force-liquidity (`force_liquidity`) never auto-rescues (cash/slot purpose). Field `Position.liquidation_reason` stamped on P2/P3 transitions.

### Verification (harness)
- `python -m pytest tests/test_strategy_doc_parity.py tests/test_trend_exit_gate.py tests/test_new_entry_top20.py -q`
- Full isolation: `python -m pytest tests/ -q` then `python scripts/run_harness_smoke.py`

## [v1.15.4] - 2026-12-05

### Changed
- **Rescue (clarified)**: `FMS ≥ 1.5` stops installment sells → `ACCUMULATING` (excl. same-day `newly_liquidating`). **Not** Top20/slot/vol new-entry gated. After rescue, §3.B absolute cuts apply unchanged (hold → 0; ≥4.5 → 200k; ≥7.5 → 300k). New-entry path remains **unheld-only**. Tradeable ignored for exit/rescue; still gates daily buy budget and new admits (Momentum v5.1.0).

### Verification (harness)
- Rescue matrix: FMS 0.9 stays LIQ+sell; 2.0 → ACCUM+no buy; 5/9 → 200k/300k; Tradeable=False + FMS≥1.5 → ACCUM+no buy — `tests/test_strategy_doc_parity.py`
- New-entry unheld-only + Tradeable gate — `tests/test_new_entry_top20.py`
- Absolute cuts / trend exit — `tests/test_accum_budget_tiers.py`, `tests/test_trend_exit_gate.py`
- Full isolation: `python -m pytest tests/ -q` then `python scripts/run_harness_smoke.py`

## [v1.15.3] - 2026-12-05

### Changed
- **Rescue (방안 A, superseded by v1.15.4)**: Had tied LIQUIDATING resume to §3.B new-entry admit only. User intent is stop-sells on FMS≥1.5, then §3.B budgets — restored in v1.15.4.
- **STRATEGY §2**: Replace stale “상위 50 / FMS&gt;0” wording with Top20 + absolute cuts 7.5/4.5/1.5.

### Verification (harness)
- `python -m pytest tests/test_strategy_doc_parity.py tests/test_new_entry_top20.py -q`
- Full isolation: `python -m pytest tests/ -q` then `python scripts/run_harness_smoke.py`

## [v1.15.2] - 2026-12-05

### Changed
- **Rescue**: LIQUIDATING (excl. same-day `newly_liquidating`) resumes ACCUM when **FMS ≥ 1.5** (inverse of trend exit). Not slot-/Top20-/vol-gated. After rescue, §3.B absolute cuts apply: hold band → tv=0 (stop sells only); FMS ≥ 4.5 → 200k/300k buys. New-entry admit is **unheld-only**.

### Removed
- Legacy `_rescue_liquidating_in_top50` (top-50 ∩ EMA50 path).
- Unused `potential_buys` argument on `_append_new_entries` (admits write `new_buys` only).

### Verification (harness)
- Rescue / new-entry: `python -m pytest tests/test_strategy_doc_parity.py tests/test_new_entry_top20.py -q`
- Absolute cuts + trend exit: `python -m pytest tests/test_accum_budget_tiers.py tests/test_trend_exit_gate.py -q`
- Full isolation: `python -m pytest tests/ -q` then `python scripts/run_harness_smoke.py`

## [v1.15.1] - 2026-12-05

### Changed
- **Rescue**: Drop dedicated top-50 ∩ close≥EMA50 path. LIQUIDATING (excl. same-day `newly_liquidating`) resumes ACCUM only when selected as a §3.B new-entry admit — combined Top20 + Tradeable + `gate_vol_cap` + **FMS ≥ 4.5** (tv&gt;0) + free ACCUM slot (+90k price cap).

### Verification (harness)
- `python -m pytest tests/test_strategy_doc_parity.py tests/test_new_entry_top20.py -q`
- Full isolation: `python -m pytest tests/ -q`

## [v1.15.0] - 2026-12-05

### Changed
- **Daily ACCUM budgets**: Absolute FMS cuts matching Momentum UI `적립/편출` — `FMS >= 7.5` → 300k; `FMS >= 4.5` → 200k; else 0 (적립중단). `Tradeable=False` (with FMS ≥ 1.5) → 0. Cohort top-10 / median ranking removed from `_get_target_value`.
- **Priority-2 trend exit**: `FMS < 1.5` → `LIQUIDATING` (replaces EMA20 + 5d-under-SMA20 gate).

### Verification (harness)
- Absolute cuts / Tradeable: `tests/test_accum_budget_tiers.py`, `tests/test_audit_parity_fixes.py`, `tests/test_zero_budget_buy.py`
- Trend exit FMS&lt;1.5: `tests/test_trend_exit_gate.py`
- New-entry + tv&gt;0 under cuts: `tests/test_new_entry_top20.py`
- Full isolation: `python -m pytest tests/ -q` then `python scripts/run_harness_smoke.py`

## [v1.14.0] - 2026-12-05

### Changed
- **FMS / Tradeable (Momentum v5.1.0 parity)**: Production no longer overwrites FMS with `-999`. Snapshot columns are pure `FMS` (float) + `Tradeable` (bool) + `Filter_Status` (str). `score_production_fms_features(..., disqualified_symbols=...)` is an API-compat **no-op**. Legacy sparse scoring still applies `-999` for archive harnesses.
- **Strategy consumers**: new admits require `Tradeable == True`; daily ACCUM budget is 0 when non-tradeable; Group 1 midpoint exception uses `Tradeable == False` (was `FMS <= -999`).
- **Fingerprint**: `TRADEABILITY_VERSION` → `tr_v4_tradeable_tr30_med3_dd07x4` (thresholds unchanged; schema split).
- **Lab calibrate L1–L3**: DQ restore stamps `Tradeable=False` instead of `FMS=-999`.

### Added
- `src/logic/tradeable.py` — `coerce_tradeable` (NaN fail-closed) + `is_tradeable_in_frame` (missing column → True / OHLC-less).

### Verification (harness)
- Tradeable schema / MED3 rules / coerce fail-closed: `tests/test_tradeability_med3.py`
- Production DQ no-op + legacy sparse -999 archive: `tests/test_fms_alive_pullback.py`
- Budget 0 when non-tradeable: `tests/test_accum_budget_tiers.py`, `tests/test_audit_parity_fixes.py`
- New-entry Tradeable gate + Group1 exception: `tests/test_new_entry_top20.py`, `tests/test_audit_parity_fixes.py`
- Full isolation: `python -m pytest tests/ -q` then `python scripts/run_harness_smoke.py`

## [v1.13.16] - 2026-11-17

### Fixed
- **FMS panel drought**: Production `harmonize_calendar` no longer drops columns for shared-calendar coverage < 50%. Short FX/listing suffixes stay in the panel (native as-of clip unchanged). Stops the “only 102110.KS survives FMS” failure mode.
- **Monte Carlo / Backtester start floor**: Windows begin at/after `MIN_BACKTEST_START` (FX floor 2016-11-17 + ~200 bdays ≈ 2017-08-24) via `src/logic/sim_bounds.py`.

### Chore (pre-push)
- Removed unused `Backtester.current_date` (loop uses clamped `start_date`).
- Native-as-of harnesses call `harmonize_calendar()` with production default (`coverage=None`); coverage=0.5 kept only as a negative control in `test_fms_panel_coverage.py`.

### Verification (harness)
- Built/locked: panel keep-short-suffix + `MIN_BACKTEST_START` clamp (`tests/test_fms_panel_coverage.py`)
- Related quant harnesses still green: MED3 tradeability, ACCUM cohort budgets, stops/slots packs
- Full isolation suite: `python -m pytest tests/ -q`

## [v1.13.15] - 2026-11-17

### Changed
- **Strategy (daily ACCUM budgets)**: 300k tier is now **ACCUM-cohort FMS top-10** (held `ACCUMULATING` + same-day admits; excludes `LIQUIDATING`), not universe-wide FMS rank. Else cohort median → 200k / 0. Cohort size ≤10 → all valid FMS get 300k. Tie-break: FMS desc, ticker asc, first 10.

### Removed
- Unused universe `fms_ranks` plumbing into `_get_target_value` / rescue / new-entry helpers (budget tiers no longer read global rank).

### Docs / harness
- `STRATEGY_DESCRIPTION.md`, `.cursorrules`, `HARNESS_RULES.md`, `docs/PRODUCTION_BASELINE.md`, `DEVELOPMENT.md`, `TODO.md`
- `tests/test_accum_budget_tiers.py`, `tests/test_zero_budget_buy.py`, `tests/test_audit_parity_fixes.py` updated for cohort top-10

### Verification (harness)
- `python -m pytest tests/test_accum_budget_tiers.py tests/test_zero_budget_buy.py -q`
- Full isolation suite: `python -m pytest tests/ -q`

## [v1.13.14] - 2026-11-16

### Changed
- **FMS tradeability (Momentum v5.0.15 parity)**: Repeated downside disqualification now uses `(low / MED3(close)_t) - 1 < -7%` (≥4 of last 20), not SMA5. Fatal TR/prev_close >30% in 63d unchanged. Added `rolling_close_median` in `fms_indicators`. `TRADEABILITY_VERSION` → `tr_v3_tr30_med3_dd07x4`.

### Docs / harness
- Replaced `tests/test_tradeability_sma5.py` with `tests/test_tradeability_med3.py` (purpose + run instructions in module docstring).
- Synced `.cursorrules`, `HARNESS_RULES.md`, `STRATEGY_DESCRIPTION.md`, `docs/PRODUCTION_BASELINE.md`, `DEVELOPMENT.md`, `TODO.md`, handoff `COMPAT.md`.
- Dashboard title uses `APP_VERSION` once (avoids `vv1.x` double prefix).

### Verification (harness)
- `python -m pytest tests/test_tradeability_med3.py -q` (MED3 DQ · mild · SMA5-gap non-DQ · spike prev_close non-DQ · FMS=-999 · version id)
- Full isolation suite: `python -m pytest tests/ -q`


## [v1.13.13] - 2026-11-16

### Fixed
- **Small-lot SELL deadlock**: value-target liquidation with Open ≥ 200k KRW now sells **≥1 share** (was `qty=0` skip).
- **Slot accounting**: ACCUM slot count excludes intraday hard-stops and includes same-day unheld `new_buys`; second-pass admits keep prior admits in the combined rank set.
- **Liquidity Group 1**: midpoint-breach pool is **all ACCUM** (not only `potential_buys` / tv>0).
- **Force-liquidate trigger**: no longer requires `potential_buys > 0`; continues while cash-short or full up to 10/day with recount after each eviction.
- **Trailing HWM**: prior-day 3d median uses **post-entry** closes only; 1-share trail sells that share.
- **Rescue / pending**: cancel deferred next-open SELL after rescue (and BUY if now LIQUIDATING).
- **FMS −999 budget**: penalty names never get 200k/300k (incl. top-10 / median-tie).
- **Fill FX**: refuse non-KR fills when the FX series was never loaded (no silent 1:1 sizing at execution).
- **Cash priority at fill**: BUY batch ordered by FMS `priority` after SELLs.

### Verification (harness)
- `python -m pytest tests/test_audit_parity_fixes.py -q`
- Full isolation suite: `python -m pytest tests/ -q`

## [v1.13.12] - 2026-11-16

### Fixed
- **Strategy / Engine (zero-budget BUY)**: Recomputed ACCUM cohort median could emit `target_value=0` buys; fill logic then treated `qty=0` as the +90k **1-share** exception whenever Open ≤ 90,000 KRW (dashboard sub-100k fills). Now: skip BUY when `tv<=0` at order gen; unheld admits require `tv>0`; engine refuses `target_value<=0` buys. Positive budget +90k 1-share path unchanged.

### Verification (harness)
- `python -m pytest tests/test_zero_budget_buy.py -q`
- Full isolation suite: `python -m pytest tests/ -q`

## [v1.13.11] - 2026-11-16

### Changed
- **Strategy (Hard Stop)**: Threshold **−12%** (`avg × 0.88`); was −7% (`× 0.93`). Gap-fill still `min(Open, stop)`.
- **Strategy (Trailing Stop)**: Reference series is **prior-day 3-day Close median** (was prior-day 5d SMA). Activation still +7% vs avg; trigger still −7% vs HWM; half-sell + FIFO avg; HWM reset uses attached median (`reference_3d_median` / `highest_3d_median`), not execution price. Post-trail hard stop uses the same −12% rule.
- **Docs / harness**: `STRATEGY_DESCRIPTION.md`, README, `.cursorrules`, `HARNESS_RULES.md`, `docs/PRODUCTION_BASELINE.md`, `DEVELOPMENT.md`; `tests/test_trailing_stop_hwm.py`, `tests/test_strategy_doc_parity.py`.

### Removed
- Unused `StrategyEngine.calculate_sma` (dead after trailing switched off 5d SMA helpers; trend exit uses rolling SMA inline).

### Verification (harness)
- Stops contract (−12% hard · 3d median trail · HWM attach): `python -m pytest tests/test_trailing_stop_hwm.py -q`
- Doc-parity activation vs stale HWM: `python -m pytest tests/test_strategy_doc_parity.py -q`
- Full isolation suite: `python -m pytest tests/ -q`

## [v1.13.10] - 2026-10-05

### Changed
- **FMS tradeability (Momentum v5.0.12 parity)**: Repeated downside disqualification now uses `(low / SMA5(close)_t) - 1 < -7%` (≥4 of last 20), not `(low / prev_close)`. Fatal TR/prev_close >30% in 63d unchanged. `TRADEABILITY_VERSION` → `tr_v2_tr30_sma5_dd07x4`.
- **Docs**: `STRATEGY_DESCRIPTION.md` FMS penalty wording; `docs/PRODUCTION_BASELINE.md`.

### Verification (harness)
- `python -m pytest tests/test_tradeability_sma5.py -q` (SMA5 DQ · mild pass · prev_close-only non-DQ · FMS=-999)
- Full suite: `python -m pytest tests/ -q`

### Audit note (other FMS parity)
Compared Momentum `core/tradeability.py` + CHANGELOG v5.0.11/12 against BackTest: only the downside denominator differed. TR rule, H/L=0 glitch fix, 63d gate, and thresholds matched. Scoring formula/params (`alive_pullback_v5`) not changed in this sync.

## [v1.13.9] - 2026-10-05

### Changed
- **Strategy (daily accumulation budget)**: ACCUMULATING-cohort FMS **bottom half** (below median, incl. -999) daily buy → **0 KRW** (no BUY; remain `ACCUMULATING`). Top-10 → 300k and cohort top half → 200k unchanged.
- **Strategy (liquidity Group 2)**: After midpoint Group 1, force-liquidate from FMS bottom-half ACCUM ordered by **Day-T mark KRW** (`shares × Close × FX`) ascending (≤10/day with Group 1). Replaces worst 1-month return sort; pool is not limited to `potential_buys`.
- **Docs / harness**: `STRATEGY_DESCRIPTION.md`, `docs/PRODUCTION_BASELINE.md`, `.cursorrules`, `DEVELOPMENT.md`, `HARNESS_RULES.md`; `tests/test_accum_budget_tiers.py`; new `tests/test_force_liquidate_group2.py`.

### Verification (harness)
- Budget contract: `python -m pytest tests/test_accum_budget_tiers.py -q`
- Group 2 mark-KRW order + top-half exclusion: `python -m pytest tests/test_force_liquidate_group2.py -q`
- Full isolation suite + mock smoke: `python -m pytest tests/ -q` then `python scripts/run_harness_smoke.py`

## [v1.13.8] - 2026-09-22

### Changed
- **Strategy (daily accumulation budget)**: Reverted tier ranks to **FMS** (universe top-10 → 300k; ACCUMULATING-cohort median → 200k/100k). **Naive Kelly** sizing (v1.13.7) was **NO-GO** after backtest — no material benefit; module removed.
- **Docs / harness**: `STRATEGY_DESCRIPTION.md`, `docs/PRODUCTION_BASELINE.md` (Naive Kelly listed under rejected experiments), `.cursorrules`, `DEVELOPMENT.md`, `HARNESS_RULES.md`; `tests/test_accum_budget_tiers.py` restored to FMS contract.

### Removed
- `src/logic/naive_kelly.py` (experiment withdrawn from production).

## [v1.13.7] - 2026-09-22

### Changed
- **Strategy (daily accumulation budget)**: Tier ranks use **Naive Kelly** `mean(r_{1..20}) / var(r_{1..20})` instead of FMS (amounts unchanged: universe top-10 → 300k; ACCUMULATING-cohort top half → 200k; bottom half / invalid → 100k). Entry admit and cash buy priority remain FMS.
- **Docs / harness**: `STRATEGY_DESCRIPTION.md`, `docs/PRODUCTION_BASELINE.md`, `.cursorrules`; `src/logic/naive_kelly.py`; `tests/test_accum_budget_tiers.py`.

### Removed (prior cleanup on main, same baseline era)
- **Strategy Reset R1–R3 injectables** (`new_entry_rank_limit`, `bottom_bucket_krw`, `entry_cooldown_days`) and their stress scripts/tests after shortlist reject.

### Added (prior cleanup on main, same baseline era)
- **`docs/PRODUCTION_BASELINE.md`**: live vs lab checklist (FMS L1/L2 NO-GO recorded; no production promote).
- **Entry autopsy** (`scripts/fms_entry_autopsy.py` + harness): hard≤30d vs survivor feature deltas → optional soft priors for L1 sampling.
- **FMS lab strategy gate**: default entry gate is production `gate_vol_cap` (was `gate_none`); seeds VOO/QQQ/IAU/102110.KS; Gate BT snapshots off by default.

## [v1.13.6] - 2026-08-12

### Added
- **Entry survival gate (Score B):** After Top20 FMS admit, reject new entries with `Vol20_Ann > 0.45` (`gate_vol_cap`). PRODUCTION FMS (`alive_pullback_v5`) unchanged for ranking/sizing (Naive Kelly sizing was tried in v1.13.7 then reverted in v1.13.8).
- **EQ lab:** `docs/ENTRY_QUALITY_EXHAUSTIVE.md`, aligned UniverseSimulator panel, gate harness (`src/logic/entry_gate.py`).
- Session `eq_t2_gate` Gate C holdout: hard-rate 3.16%→2.48%, return −3.73%→−2.32% vs ungated aligned baseline.

### Changed
- Default `StrategyEngine` / `Backtester` use production entry gate (pass `EntryGateConfig(gate_id="gate_none")` to disable).

## [v1.13.5] - 2026-08-12

### Changed
- **Strategy (daily accumulation budget)**: Outside universe FMS top-10, size by **ACCUMULATING-cohort FMS median** (top half → 200k KRW, bottom half incl. -999 → 100k) instead of `FMS > 0`.
- **Docs / harness**: `STRATEGY_DESCRIPTION.md`; `tests/test_accum_budget_tiers.py`.

## [v1.13.4] - 2026-08-11

### Changed
- **Strategy (new entry)**: Admit a non-`ACCUMULATING` name only if it ranks in the **top 20 by FMS** among current `ACCUMULATING` + same-day admits + itself (candidates reviewed in FMS order; free slots still capped at 100). Replaces “top 20 of the non-accumulating pool alone”.
- **Docs / harness**: `STRATEGY_DESCRIPTION.md`, README; `tests/test_new_entry_top20.py`.

## [v1.13.3] - 2026-08-11

### Changed
- **Strategy (Priority-2 trend exit)**: ACCUMULATING → LIQUIDATING now requires Day-T close < **EMA20** and the last **5** closes (incl. Day T) each below that day’s SMA20 (was EMA50 + 3 days).
- **Strategy (new entry)**: New entries come from up to **20** highest-FMS names that are **not** currently `ACCUMULATING` (unheld or `LIQUIDATING` restart), limited by free slots (was global FMS top-50 unheld only). Rescue (top-50 ∩ close≥EMA50) is unchanged.
- **Docs**: `STRATEGY_DESCRIPTION.md`, README strategy blurb.
- **Harness**: `tests/test_trend_exit_gate.py`, `tests/test_new_entry_top20.py`.

## [v1.13.2] - 2026-08-10

### Fixed
- **Strategy/Engine (doc parity)**: Aligned trading rules with `STRATEGY_DESCRIPTION.md` SSOT:
  - Trailing activation uses **prior-day** 5d SMA (not sticky HWM alone); HWM updates from prior-day SMA.
  - Rescue is a dedicated top-50 ∩ close≥EMA50 pass (finite EMA required), **not** slot-gated; same-day `newly_liquidating` names are not rescued.
  - Liquidation size mode frozen at `liquidation_start_total_val`; large lots use `max(1, ceil(start_shares/20))`.
  - No liquidation slice scheduled without a session bar; pending next-open orders **dedupe** per ticker+signal.
  - Buys above budget+90,000 KRW skip that day without inflating liquidity `buy_capital_needed`.
- **Harness**: `tests/test_strategy_doc_parity.py`.

## [v1.13.1] - 2026-08-10

### Changed
- **Strategy (Priority-2 trend exit)**: ACCUMULATING → LIQUIDATING now requires Day-T close < EMA50 **and** the last 3 closes (incl. Day T) each below that day’s SMA20 (was close < EMA50 alone).
- **Docs**: `STRATEGY_DESCRIPTION.md`, README strategy blurb.
- **Harness**: `tests/test_trend_exit_gate.py`.

## [v1.13.0] - 2026-08-09

### Fixed
- **Currency**: Cash, seed/target sizing, liquidation thresholds, and equity marks convert US/JP/HK prices via FX to KRW; stop avg/OHLC stay in listing currency.
- **Accounting**: Day-T history is recorded before next-open fills; pending open orders execute at the start of a later session.
- **Holidays**: FMS and include/exclude decisions still run on as-of data; intraday stops and open fills only when that ticker has a real bar (otherwise defer).
- **Strategy**: Same-day slot refill after force-liquidate; subtract freed names from `buy_capital_needed`; include hard/trailing proceeds in liquidity projection; block same-ticker BUY after trailing half-stop; increment `liquidation_days_passed` on small-lot sells; `newly_liquidating` event flag.
- **Docs**: Midpoint rule uses Day-T close; small-lot “매수” typo → 매도; Adj Close (FMS) vs OHLC (risk/execution) noted.

### Added
- `src/logic/currency.py` FX/session helpers; harness `tests/test_backtest_validity.py`.

## [v1.12.0] - 2026-08-09

### Changed
- **FMS**: Replaced legacy relative Z / R6M scorer with Momentum **v5.0.0 `alive_pullback`** absolute nonlinear formula (`src/logic/fms_features.py`, `src/logic/fms_indicators.py`, `FMSCalculator` in `analysis.py`). Watchlist/`ACCUMULATING` reference Z no longer affects scores.
- **FMS panel wiring**: Use `harmonize_calendar` (not intersection `dropna`); FX `ffill` only (no `bfill`); tradeability aligned with Momentum OHLC dropna / `prev_close` divide.
- **Universe**: Perf Quarter/Half strict `>`; SMA/Price `>=` like Momentum local; leverage `*X` name-gated (no FLEX/IMAX false positive).
- **Hong Kong**: `universe/hongkong_universe.csv` in master list; `.HK` screen bypass; `HKDKRW` FX path; region `HKG`.
- **Native as-of**: FMS panels via `harmonize_calendar` (column `last_valid` clip); harness `tests/test_hk_and_native_asof.py`.
- **Docs**: `.cursorrules`, `STRATEGY_DESCRIPTION.md` updated for v5 FMS, HK, and calendar parity.

### Added
- Harness: `tests/test_fms_alive_pullback.py` (frozen params, synthetic golden, fixture-panel parity, reference-invariance).
- Harness: `tests/test_trailing_stop_hwm.py` (v1.11.2 5d-SMA watermark attach / reset contract).
- Harness: `tests/test_momentum_parity_audit.py` (leverage/SMA/FX/calendar traps).
- Harness: universe Perf Half `== 0` rejection case.

## [v1.11.2] - 2026-04-05

### Fixed
- **Strategy (Risk Management)**: Corrected the High Watermark reset logic after a Trailing Stop (50% Market Sell) execution. The logic now accurately calculates and attaches the most recent 5-day SMA (`reference_5d_ma`) to the execution order instead of falling back to the execution price. After partial liquidation, the new surviving position properly compares this newly reset 5-day SMA against its new FIFO-based average price to determine if the trailing stop lock should remain active or deactivate.

## [v1.11.1] - 2026-04-05

### Changed
- **Config**: Increased the default `initial_capital` baseline configuration from 100,000,000 KRW to 300,000,000 KRW across the backtester, Monte Carlo engine parameters, and the UI anchor.
- **Strategy (Liquidation)**: Enhanced the forced liquidation rule to actively trigger when the `ACCUMULATING` portfolio reaches its structural limit (100 positions limit). It proactively transitions lagging stocks to `LIQUIDATING` to free up slots for stronger momentum candidates, even if cash is otherwise sufficient.

## [v1.11.0] - 2026-04-05

### Changed
- **Strategy (Accumulation)**: Replaced the "force 1 share" minimum buy rule with a maximum price cap constraint. If the target stock's price exceeds its daily budget allocation by more than 90,000 KRW, the initial buy or further accumulation is skipped for the day while maintaining its `ACCUMULATING` status instead of forcing a market buy.
- **Strategy (Liquidation)**: Overhauled the liquidity forced liquidation priority. Instead of selecting the lowest FMS stocks first, cash shortages now trigger a 2-step liquidation: 
    1) Transition stocks breaking below the `(EMA50 + EMA20) / 2` midpoint. 
    2) If still short on cash (up to 10 limit), transition the lowest 1-month return stocks unconditionally without exceptions for FMS=-999 penalties.

## [v1.10.1] - 2026-04-04

### Fixed
- **Dashboard**: Fixed a calculation logic bug where the Return curve baseline (Base 100) anchored against the 1st Day snapshotted asset value, artificially skewing the reported ROI due to immediate cash deductions for next-day Execution Orders. The UI now anchors explicitly to `initial_capital` registered in metadata.
- **Engine**: Implemented explicitly defined 'Liquidation Rescue' rule logic. Stocks that are actively distributing ('Liquidating') are successfully rescued and restored to 'Accumulating' status instantly if they re-enter the Top 50 Momentum FMS universe and break back above EMA50, halting further liquidation commands and adding them back into the day's accumulation queue.

## [v1.10.0] - 2026-04-04

### Added
- **Engine**: Injected Initial Seed Position feature. The backtester now forces a Day 1 purchase of 10M KRW worth of `VOO`, `QQQ`, `IAU`, and `102110.KS` to prevent "100% Cash / No Action" dry runs caused by empty dynamic universes. These seed tickers follow the default strategy liquidation rules from Day 2 onwards. (`main.py`, `backtester.py`)

## [v1.9.0] - 2026-04-04

### Changed
- **Strategy**: Modified Trailing Stop logic to use the Prior Day's 5-day Simple Moving Average (SMA) instead of Prior Day's Close to define the high watermark. This prevents premature stops from temporary price overshoots. (`strategy.py`, `backtester.py`)

## [v1.8.5] - 2026-03-28

### Added
- `src/metadata.py` (`APP_VERSION`): single release version for CLI log line, Streamlit title, README badge, and docs.
- `logs/README.md` (tracked): explains runtime log outputs while `logs/*` stays gitignored.
- `DEVELOPMENT.md`, `TODO.md`, `BUG_REPORTS.md`: short maintainer signposts (issue tracker preferred for real work).

### Changed
- `.gitignore`: `logs/*` with `!logs/README.md` so the logs folder stays documented without committing run artifacts.
- `README.md`: project tree and overview de-staled; developer pointer to `DEVELOPMENT.md` / `.cursorrules`.

### Removed
- Dead code: unused `run_simulation()` and `signal` import in `src/dashboard/app.py`; unused `timedelta` import in `backtester.py`; unused `pandas` import in `main.py`.
- Misleading comment in `strategy.py` (liquidity rule referenced “max 1” per day; actual cap is 10).

## [v1.8.4] - 2026-03-28

### Changed
- **FMS z-scores**: Main FMS terms now use **ACCUMULATING-only** holdings as the reference distribution (Momentum `reference_prices_krw` / `z_ref` analogue); **LIQUIDATING** positions are excluded. If fewer than two reference symbols qualify that day, fall back to universe-wide `_z`. EMA-shape / streak terms remain universe `_z` per Momentum’s reference branch.

## [v1.8.3] - 2026-03-28

### Added
- `src/data/us_listed_universe.py` and `build_universe.bat`: build `universe/screened_universe.csv` from NASDAQ Trader `nasdaqlisted.txt` + `otherlisted.txt` (Test Issue `Y` excluded) for a broad US-listed master pool aligned with “filter inside the simulation” intent.
- `src/data/fx_loader.py`: cached `KRW=X` / `JPY=X` series so FMS for US and `.T` symbols uses KRW-scaled prices like the Momentum project’s `calculate_fms_for_batch` path without watchlist reference.

### Changed
- `FMSCalculator.calculate_fms` applies FX scaling for USA/JPN tickers; documentation updated (`README.md`, `STRATEGY_DESCRIPTION.md`).
- Regenerated `universe/screened_universe.csv` via the new script (~12k+ symbols).

### Fixed
- `backtester.py`: removed duplicate `record_state` call in the daily loop.

## [v1.8.2] - 2026-03-28

### Added
- VIX Index dynamic overlay on the Dashboard's Growth Curve chart. Implemented `yfinance` real-time fetching logic directly inside `app.py` to display the VIX correlation against strategy returns during flash crashes.

## [v1.8.1] - 2026-03-28

### Fixed
* **Dashboard (`app.py`)**: Fixed the Portfolio Composition (Cumulative Area) graph to correctly represent the daily evaluation value of all holdings (both Accumulating and Liquidating) and accurately stack the remaining Cash balance so the total height perfectly matches the Total Equity curve.

## [v1.8.0] - 2026-03-26

### Changed
* **Order Execution Sequence (`backtester.py`, `strategy.py`)**: Completely refactored the order generation and engine execution sequence. All SELL orders (liquidating) are rigorously processed BEFORE BUY orders (accumulating). This ensures that cash generated from today's liquidations is immediately available to fund today's buys, preventing false 'insufficient cash' failures.
* **Strategy (`strategy.py`)**: Increased the maximum daily limit of forced liquidating stocks from 1 to 10 when cash is insufficient.

## [v1.7.1] - 2026-03-25

### Fixed (Hotfixes)
* **KOSPI/KOSDAQ Universe Screener Fix**: Bypassed strict US-centric Finviz numerical screens (price > $10, 300k volume) for Korean stocks, correctly injecting them directly into the daily FMS evaluation.
* **Insufficient Cash Rule (`strategy.py`)**: Modified the daily order generation system to sort potential buy candidates (both new and currently accumulating) by FMS rank natively, ensuring cash is always allocated to the highest momentum stocks first.
* **Accumulation Limit Clarification**: Corrected the `max_positions` restriction logic to solely bound the number of `ACCUMULATING` stocks to 100, effectively freeing up slots previously incorrectly filled by `LIQUIDATING` (selling) positions.
* **Data Cleansing**: Cleaned up parsing anomalies and malformed whitespace in `korean_universe.csv` which was blocking Pandas imports.

## [v1.7.0] - 2026-03-25
### Added
- Feature: **FMS Logic v3** integrated from base Momentum project. Now includes 14+ non-linear indicators (EMA shapes, Drawdown penalties).
- Feature: KOSPI (`.KS`) and KOSDAQ (`.KQ`) universe formally included via updated `korean_universe.csv`.
- Feature: Dynamic position pyramiding tiers (30만/20만/10만 원) according to FMS ranks.
- Feature: Strict 100-position limit cap injected into execution engine.

### Changed
- Strategy: FMS Penalty disqualification (-999) now supports continuing daily minimal accumulation until EMA trend breaks, preventing abrupt washouts.
- Docs: Overhauled `STRATEGY_DESCRIPTION.md` to reflect advanced logic variables and sizing behaviors.

## [v1.6.0] - 2025-12-16
- Feature: **FIFO Accounting** for Position Cost Basis (Buy Lots).
- Feature: Minimum Buy Rule (Force 1 share minimum even if price > daily budget).

### Changed
- Strategy: Reverted Risk Thresholds (Stop Loss, Trailing Stop Trigger, FMS Penalty) from -10% back to **-7%** per user request.
- Strategy: Trailing Stop Activation reverted from +10% back to **+7%**.
- Strategy: FMS Disqualification "Downside Risk" threshold increased from -7% to **-10%**. (Superseded by Reversion) -> **Reverted to -7%**.
- Strategy: Trailing Stop no longer resets average price; it preserves original cost basis of remaining shares.
- Documentation: Updated strategy description to clarify Accumulation vs Liquidation rules.

## [v1.5.0] - 2025-12-16
### Added
- Feature: Exclude Korean stocks (`.KS`, `.T`) from Universe to focus on US/Global momentum.
- Feature: Explicit "Max 1 Liquidation per Day" rule to prevent cascading sell-offs.
- Feature: Stop Loss Threshold increased from -7% to **-10%**.
- Feature: Trailing Stop Activation increased from +7% to **+10%**.

### Changed
- Strategy: Liquidity check now includes proceeds from *existing* liquidating positions.
- Strategy: Trailing Stop now triggers at -10% from highest close.
- Cleanup: Removed `watchlist_free.csv` to avoid confusion.

## [v1.4.0] - 2025-12-14
### Added
- Snapshot structure organized by `Simulation_ID/Run_ID`.
- Detailed FMS logic description in docs.

### Fixed
- Fixed bug where cash shortage triggered unlimited liquidations in a single day.

## [v1.3.0]
- Initial Release of Event-Driven Backtesting System.
