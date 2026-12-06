# Entry gate handoff (`eq_t2_gate`)

Historical EQ T2 winner (`gate_vol_cap`, `Vol20_Ann > 0.45`). **BackTestMomentum production no longer applies this gate (v1.16.0 → `gate_none`).** Keep this handoff for Momentum / lab experiments only.

## Lab / Momentum optional apply

After Top20 FMS admit, before price-cap / order emit:

```text
if Vol20_Ann > 0.45: skip new entry
```

Constants (lab inject):

- `entry_gate_id`: `gate_vol_cap`
- `max_vol20`: `0.45`
- fingerprint (when active): `147cd4400f643b29`
- session: `eq_t2_gate`
- First promoted in BackTestMomentum: `v1.13.6`; **production off since `v1.16.0`**

Hook reference: `StrategyEngine._append_new_entries` after rank≤20 check — pass
`EntryGateConfig(gate_id=GATE_VOL_CAP, params={"max_vol20": 0.45})` to re-enable in lab.

Do **not** fold this into FMS score (L3 showed that kills RankIC).

## Evidence
See `logs/fms_lab/retrospective_eq_epic.md` (holdout hard-rate 3.16%→2.48%, return −3.73%→−2.32%).
