# Entry gate handoff (`eq_t2_gate`)

BackTestMomentum promoted **entry survival gate** only. PRODUCTION FMS `alive_pullback_v5` is unchanged.

## What to apply (Momentum / live)

After Top20 FMS admit, before price-cap / order emit:

```text
if Vol20_Ann > 0.45: skip new entry
```

Constants:

- `entry_gate_id`: `gate_vol_cap`
- `max_vol20`: `0.45`
- fingerprint: `147cd4400f643b29`
- session: `eq_t2_gate`
- BackTestMomentum version: `v1.13.6`

Hook reference: `StrategyEngine._append_new_entries` after rank≤20 check.

Do **not** fold this into FMS score (L3 showed that kills RankIC).

## Evidence
See `logs/fms_lab/retrospective_eq_epic.md` (holdout hard-rate 3.16%→2.48%, return −3.73%→−2.32%).
