# Entry Quality Exhaustive Protocol (Post L1–L3)

SSOT for the **entry-quality** epic after FMS L1–L3 failed to promote.
Does **not** replace [`docs/FMS_CALIBRATION.md`](FMS_CALIBRATION.md); that doc remains SSOT for FMS-only weight/formula/feature search.
**Live axes (what is shipped):** [`docs/PRODUCTION_BASELINE.md`](PRODUCTION_BASELINE.md) — as of **v1.16.0**, production Score B is **`gate_none`** (EQ T2 `gate_vol_cap` remains lab/handoff only).

Related code: `src/logic/entry_gate.py`, `src/logic/strategy.py`, `src/logic/fms_lab/`, `scripts/eq_*.py`.

---

## 0. Fixed decisions

| Axis | Policy |
|------|--------|
| PRODUCTION FMS | `alive_pullback_v5` kept as Score A (rank / Top20 / sizing) |
| PRODUCTION entry gate | **`gate_none`** (v1.16.0). Historical EQ T2 winner `gate_vol_cap` / `Vol20_Ann>0.45` is lab-injectable only — see `exports/fms_handoff/eq_t2_gate/` |
| Top20 / −12% hard / Priority-2 / budgets | **Frozen** (v1.20.0 stable baseline: budgets 300k/200k, exit 1.5, liquidation 200k / 1/20 — restored from v1.15.x after the v1.16.0–v1.19.0 experiments) |
| Free | Entry survival gate (lab), lab universe alignment, dual-score admit, new feature families (T3–T4) |
| Forbidden | L1–L3 retry as-is; stop/budget/TopK grid search; `PRODUCTION_*` in-place overwrite; Momentum upstream edits |
| Fold seal | `fold_seal_v1_2018-2023_holdout_2022H2` (same as FMS lab) |

Promote winners as versioned constants + fingerprints. Gate C spirit unchanged:

- hard-stop rate worsen ≤ **+2%p**
- **and** (hard-rate ↓ **or** excess ↑)
- holdout opened **once**; no retune after fail

---

## 1. Tracks and budgets (per session)

| Track | Session id pattern | Free axis | Cap |
|-------|-------------------|-----------|-----|
| T1 Universe | `eq_t1_align` | eligible policy only | panel 1 + baseline remeasure; BT ≤4 (baseline stress+holdout) |
| T2 Entry gate | `eq_t2_gate` | ≤8 documented gates; τ grid ≤20 | BT ≤8 |
| T3 Dual/objective | `eq_t3_dual` | ≤3 hypotheses | ranking ≤80; BT ≤8 |
| T4 Features | `eq_t4_features` | ≤3 families | panel 1 + ranking ≤80; BT ≤8 |

Fingerprint payload: `production_fingerprint` + `entry_gate_id` + gate params + tradeability version.

---

## 2. T2 Gate B' (lab, aligned panel)

On weekly val as-ofs, score PRODUCTION FMS, take Top20, apply gate:

- **hit_m7 improve** ≥ **+1%p** vs aligned ungated Top20
- **and** Top20∩pass mean `y_20` worsen ≤ **0.5%p** (cand − base ≥ −0.005)
- **and** mean Top20∩pass count ≥ **5** (vacuous empty gates rejected)

Shortlist only if Gate B' holds. Then stress (observe) → holdout Gate C.

---

## 3. Documented T2 gates (fixed order)

1. `gate_tail` — `DOWNSIDE_RMS_10D`, `WORST_LOG_RETURN_20D`
2. `gate_extension` — `EXT_FROM_HIGH_21`, `NEG_DAY_FRAC_10D`
3. `gate_chop` — `CHOP_RATIO`
4. `gate_tail_and_ext` — (1) ∧ (2)
5. `gate_soft_score` — linear risk ≤ τ
6. `gate_hit_proxy` — same risk score, separate τ grid
7. `gate_vol_cap` — `Vol20_Ann`
8. `gate_stale_jump` — `STALE_AFTER_RUN` + `RECENT_JUMP_SHARE_5D`

Hook: `_append_new_entries` after Top20 rank pass, before price-cap.

---

## 4. Flow

T1 aligned baseline → T2 → (fail) T3 → (fail) T4 → promote or stop retrospective.
No fold shrink. FX-bad spans excluded. MC = 0 before promote.
