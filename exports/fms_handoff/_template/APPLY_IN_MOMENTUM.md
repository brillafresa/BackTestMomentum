# APPLY_IN_MOMENTUM (template)

**Paste this into an agent session whose workspace is the Momentum repository root only.**

Hard constraints:
- Modify **only** the Momentum repo in that session.
- Do **not** change BackTestMomentum from that session.
- Port **FMS scoring / features / params / goldens** only — do not port BackTest engine or strategy.

## Goal

Replace Momentum's production FMS (`alive_pullback` family) so scores match BackTest package:

- `formula_id`: `<FILL>`
- `fms_session_id`: `<FILL>`
- `scorer_fingerprint`: `<FILL>`
- `params`: see `code/params.json`

## Steps

1. Locate current FMS feature/score modules (search `alive_pullback`, `PRODUCTION_ALIVE`, FMS).
2. Apply `code/` snapshots or diffs; update frozen params to `params.json`.
3. Add/update golden test from `golden/`.
4. Confirm live/batch paths call the new formula_id.
5. Invalidate any stale FMS caches if the app has them.
6. Run Momentum unit tests for FMS.

## Done when

- [ ] Golden scalar matches within tolerance
- [ ] Manifest fingerprint documented in Momentum changelog/version notes
- [ ] No BackTest-only modules imported
