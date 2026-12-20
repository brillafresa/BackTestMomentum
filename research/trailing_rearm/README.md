# Trailing rearm Stage 1

Isolated research. Does not modify `src/`. Replays the existing
`logs/fms_lab/stage3_prefilter/cache_pure` FMS cache (`universe_prod`,
`alive_pullback_v5`) with `CachedFmsProvider` and **no** `data_dir`, so
auto-build stays off.

Champion lock: frozen preset `v2.0.0` / `ChampionStrategyEngine` (B0
`W45D_P4_TrailMid`): +10% arm, −7% trigger, 40% sell, `no_rebuy_after_trailing=True`.
The production default is now `v2.1.0` T2; this matrix stays bound to the frozen
B0 engine so B0 cannot silently become T2. Engine fills are fee-free. The report
applies 0.10% / 0.20% / 0.30% one-way costs later; baseline tables use 0.20%.
T2 is promoted in `src/logic/trailing_rearm.py`; T1/T3/T4/T5 and AVG_COST stay here.

## Policies

| ID | Rearm rule |
| :--- | :--- |
| B0 | Current champion. After a partial trail fill, HWM = that day's `prior_3d_median`. Next day arm if `prior_3d_median >= avg * 1.10`. |
| T1 | After the first partial trail fill, lock until shares = 0. Locked: not armed, HWM frozen. |
| T2 | After a fire, keep `prev_hwm` = trigger HWM. Rearm only if `prior_3d_median > prev_hwm` **and** +10% vs avg. Equality is not a breakout. |
| T3 | After a fill, HWM = fill price. Median/HWM window starts at the fill date. Rearm if restricted median `>= fill_price * 1.10`. Missing fill price: never rearm. |
| T4 | Block rearm for 20 trading days after a fill; keep tracking HWM. Day 21 uses the +10% rule. |
| T5a | T2 + max 2 trail fills per position. Second fill with shares left locks like T1. |
| T5b | T3 + max 2 trail fills per position. |

Cost bases: `FIFO` (production lots) and `AVG_COST` (partial sell keeps `avg_price`; collapsed lot keeps the original first entry date).

Daily order is unchanged: prior fills, `get_orders` trail decision, immediate fill, HWM reset after the decision. No same-day rearm. `is_active` uses `prior_3d_median`, never HWM.

## Commands

```text
python -m pytest research/trailing_rearm/tests -q
python -m research.trailing_rearm.run_matrix --cache-dir logs/fms_lab/stage3_prefilter/cache_pure --start 2018-01-01 --end 2026-12-07 --workers 4
python -m research.trailing_rearm.report
```

Outputs: `logs/trailing_rearm/runs/{policy}__{FIFO|AVG_COST}/` and
`logs/trailing_rearm/reports/summary.md`.
