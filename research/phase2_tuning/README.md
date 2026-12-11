# Phase 2 Tuning (research archive)

This directory is the **research archive** for the Phase 2 tuning waves. It is not production code.
Production runs `src/`. The champion has been ported into `src/` as the v2.0.0 default.

## Frozen champion: `W45D_P4_TrailMid`

Promoted to production in **v2.0.0** (see `CHANGELOG.md`). Source of truth for the port: the wave45 run artifacts.

| Knob | Value |
| :--- | :--- |
| Market exclusion | `.HK` excluded from new buys and breadth denominator |
| Rebuy after trailing | blocked (`no_rebuy_after_trailing=True`) |
| Per-position cost cap | `max(9,000,000 KRW, equity × 4.5%)` |
| Regime brake | `breadth_trend`: MA5 vs MA60 cooling, floor 3% ratio / 15 names |
| Index gate | VOO (KRW) for USA, `102110.KS` for KOR, SMA50 / SMA100 tiers |
| Dynamic budget | high `max(900k, equity × 0.40%)`, mid `max(600k, equity × 0.27%)` |
| Trailing | arm `+10%`, trigger `HWM × 0.93` (Low), sell `40%` |
| Hard stop | `Close <= avg × 0.88` → next-open full exit |
| Max positions | 25, `force_liq_on_cap=True` |

Reference artifacts (gitignored, under `logs/`):
- `logs/phase2_tuning/wave45/runs/full__W45D_P4_TrailMid/` (champion, full period)
- `logs/phase2_tuning/wave45/reports/summary.md` (scorecard, all candidates)
- `logs/final_gate_v113_vs_v125/runs/full__v125_prod/` (legacy v1.25.0 baseline)

### Full-period scorecard (2018-01-01 .. 2026-12-07, 300M KRW, 0.20% one-way cost)

| Strategy | Net CAGR | Net MDD | Net Sharpe | vs VOO |
| :--- | ---: | ---: | ---: | ---: |
| `v125_prod` (v1.25.0 baseline) | +9.64% | -22.79% | 0.65 | -6.55% |
| `W45D_P4_TrailMid` (promoted, v2.0.0) | +20.61% | -23.52% | 0.99 | +4.42% |

## Reproduction and parity

Production parity gate (bit-exact, `check_exact=True` on equity curve, fills, and status events):

```powershell
python scripts/verify_v2_parity.py --workers 2
python scripts/verify_v2_parity.py --compare-only
```

- `v2.0.0` preset is compared against `logs/phase2_tuning/wave45/runs/full__W45D_P4_TrailMid`.
- `legacy_v125` preset is compared against `logs/final_gate_v113_vs_v125/runs/full__v125_prod`.
- Report: `logs/v2_parity/parity_report.json`. Any mismatch exits with code 1.

## Contents

| Path | Purpose |
| :--- | :--- |
| `strategy_tuning.py` | Research `TuningStrategyEngine` and `TuningConfig` knobs. Default config = v1.25.0 behavior. Production port lives in `src/logic/champion_engine.py`. |
| `run_wave.py` | Wave runner. Pinned to `strategy_preset="legacy_v125"` so historical baselines do not silently change. |
| `report_wave.py` | Permanent scorecard generator (`summary.md` / `summary.csv` / `summary.json`). |
| `tests/` | Isolated research tests (`python -m pytest research/phase2_tuning/tests -q`). |

Rejected or off-by-default knobs in the research engine (front-load buys, KRW-denominated stops, FX US slot cap, confirm-day hysteresis, replace-FMS buffer, min-hold, ATR stop, FMS vol rank / damping, bi-daily cadence, overheat / vol entry guards) are **not** ported to v2.0.0.

## Harness boundaries

- Research code must not change `src/` behavior. Runners that need v1.25.0 semantics pass `strategy_preset="legacy_v125"` explicitly.
- Production verification remains in `tests/` (isolated Mock fixtures; no live data).
