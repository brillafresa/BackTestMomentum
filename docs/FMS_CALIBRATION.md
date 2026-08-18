# FMS Calibration Protocol

SSOT for FMS quality tuning in **BackTestMomentum**. Strategy entry/exit/budget rules stay frozen during L1–L3 FMS work. **Momentum upstream repo sources must never be edited in this epic** — only `exports/fms_handoff/` packages are produced for a later Momentum-side session.

Related code: `src/logic/fms_features.py`, `src/logic/analysis.py`, `src/logic/fms_fingerprint.py`, `src/logic/fms_lab/`, `scripts/calibrate_fms_l1.py`, `scripts/fms_entry_autopsy.py`, `scripts/purge_obsolete_backtests.py`.

---

## 1. Fixed vs free axes

| Layer | Fixed | Free |
|-------|-------|------|
| **L1 weights** | Feature defs, `alive_pullback` skeleton, tradeability (−999), strategy (Top20 / stops / Priority-2 / budgets) | 13 floats in alive_pullback params |
| **L2 formula** | Features, tradeability, strategy, protocol | ≤3 documented nonlinear recombinations of same features |
| **L3 features** | Strategy, protocol | New features + formula + weights |

Do **not** retune `PRODUCTION_ALIVE_PULLBACK_PARAMS` in place. Promote winners as a new `fms_session_id` + versioned constants.

Current production baseline: `alive_pullback_v5` / session `cal_fms_20260730_190637`. This epic optimizes **Rank IC / Top20 forward excess + frozen-strategy entry quality**, not the prior MC objective. **Live vs lab checklist:** [`docs/PRODUCTION_BASELINE.md`](PRODUCTION_BASELINE.md).

---

## 2. Objectives (hybrid)

1. **Search (ranking lab):** Rank IC at +20d / +60d; Top20 − rest forward excess.
2. **Promotion gate (frozen strategy BT):** 30d hard-stop rate on dynamic buys; survive vs early-stop +20d; excess vs VOO.
3. **Observe only:** `total_return` / MDD on final smoke (not trial loss).

Auxiliary label `hit_m7_30d` (close path) is **not** identical to strategy hard-stop vs average cost — use it only as a soft ranking check.

Minimum val margins vs baseline (Gate B):

- RankIC_20 improvement ≥ **+0.01**, **or** Top20−Rest_20 ≥ **+0.5%p**
- **and** Top20 `hit_m7_30d` worsening ≤ **+1%p**

Gate C (strategy BT): hard-stop rate worsening ≤ **+2%p**, and (hard-rate ↓ **or** excess ↑).

---

## 3. Sealed fold calendar

Integrity (FX / coverage) must pass before use. Bad spans are **excluded**, not papered over.

| Fold | Dates | Role |
|------|-------|------|
| Train | 2018-01-01 → 2020-12-31 | Search fit |
| Val | 2021-01-01 → 2021-12-31 | Shortlist (purge ≥60 sessions after train) |
| Stress | 2022-01-01 → 2022-06-30 | Observe only; simultaneous collapse → drop |
| Holdout | 2022-07-01 → 2023-06-30 | Gate C only; **no** retune after open |
| Excluded | FX-bad spans (e.g. US `fx≈1.0` stickiness such as 2016-class bugs) | No panel / no BT |

**Fold seal hash** (protocol version): `fold_seal_v1_2018-2023_holdout_2022H2`

If data cannot cover sealed folds → **Gate A NO-GO** (do not shrink Phase 2 ad hoc).

As-of sampling: **weekly** (default: Wednesday, else prior business day). Feature panel built **once per lab session** then cached; trials only re-score.

---

## 4. Compute budgets (hard caps)

| Kind | Cap per L1 session |
|------|-------------------|
| Ranking trials | ≤ **150**; early-stop after **40** val non-improving trials |
| Strategy-gate BT | ≤ **8** (baseline 1 + ≤5 candidates + ≤2 holdout) |
| Production MC | **0** before promote; **1(+1)** after Gate E |
| Panel rebuild | **1** feature cache build / session |

Scripts must refuse to exceed caps (`session_state.json` counters).

---

## 5. Prerequisites P0–P7

| ID | Done when |
|----|-----------|
| P0 | This document + fold seal present |
| P1 | `calculate_fms(..., params=)` + tests; PRODUCTION untouched during search |
| P2 | Panel+label builder; fixture smoke; as-of universe path |
| P3 | Coverage + FX integrity report; bad spans flagged |
| P4 | Baseline v5 ranking report under `logs/fms_lab/` |
| P5 | Budget counters hard-stop |
| P6 | Fingerprints on artifacts; purge dry-run OK |
| P7 | `exports/fms_handoff/_template/` skeleton |

---

## 6. Gates A–F

- **A Lab ready:** P0–P7, harness green, baseline file, FX exclude list, fingerprint+purge dry-run, one timed weekly panel build.
- **B Shortlist:** val margins + early-stop/max trials; else L1 fail + retrospective.
- **C Strategy/holdout:** ≤8 BT; holdout once; no retune after fail.
- **D Move to L2/L3:** L1 finished + retrospective + ≤3 hypotheses + **new** session budget.
- **E Promote in BackTestMomentum:** versioned constants, goldens, CHANGELOG, purge obsolete fingerprints, then MC 1(+1). Analyzer accepts **current production fingerprint** only for MC alpha.
- **F Upstream handoff:** fill `exports/fms_handoff/<session>/` (README, APPLY prompt, code, golden, COMPAT). **Never edit Momentum repo here.**

---

## 7. Fingerprints & artifact lifetime

- `scorer_fingerprint`: hash of formula_id + params + tradeability version (what scored this run).
- `production_fingerprint`: hash of code default PRODUCTION params.
- Record both on snapshots / state / reports / lab JSON with `app_version`, `fms_session_id`.

| Artifact | Action |
|----------|--------|
| Losing gate BT | Purge at session end |
| Old production MC/snapshots/state/old alpha_analysis | Archive then remove from active `logs/` at Gate E |
| `logs/archive/*` | Keep ≤ **2** fingerprints; delete older |
| Keep | `data/`, fixtures, baseline JSON, retrospectives, handoff exports |

Tool: `python scripts/purge_obsolete_backtests.py` (dry-run default; `--execute` to apply).

---

## 8. Momentum handoff (Gate F) — no direct upstream edits

Package under `exports/fms_handoff/<fms_session_id>/`:

1. `README_HANDOFF.md`
2. `APPLY_IN_MOMENTUM.md` (paste into a **Momentum-only** agent session)
3. `code/` + `params.json` + `formula_manifest.json`
4. `golden/`
5. `COMPAT.md`

Hard ban: open/edit/commit/test/cache-clear inside any Momentum checkout during this epic.

---

## 9. Commands (BackTestMomentum root)

```text
python -m pytest tests/test_fms_alive_pullback.py tests/test_fms_params_inject.py tests/test_fms_lab_smoke.py tests/test_fms_entry_autopsy.py -q
python scripts/purge_obsolete_backtests.py
python scripts/fms_lab_baseline.py
python scripts/fms_entry_autopsy.py --help
python scripts/calibrate_fms_l1.py --help
python scripts/fms_lab_strategy_gate.py --help
```

Live production checklist (what is actually shipped): [`docs/PRODUCTION_BASELINE.md`](PRODUCTION_BASELINE.md).

See also `HARNESS_RULES.md` and `.cursorrules`.
