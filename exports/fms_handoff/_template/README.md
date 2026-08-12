# FMS handoff package template

This directory is a **skeleton** for Gate F. When a calibration session promotes a new FMS in BackTestMomentum, copy this tree to:

`exports/fms_handoff/<fms_session_id>/`

and fill every file. **Do not edit the Momentum upstream repository from the BackTest epic** — hand the filled package to a separate Momentum-only session via `APPLY_IN_MOMENTUM.md`.

## Required files

| File | Purpose |
|------|---------|
| `README_HANDOFF.md` | Korean summary: fingerprint, metrics, gates, touch-file hints |
| `APPLY_IN_MOMENTUM.md` | Paste-ready agent prompt (Momentum repo root only) |
| `COMPAT.md` | Shared assumptions (Adj Close, FX, calendar, tradeability) |
| `code/params.json` | Alive-pullback param floats |
| `code/formula_manifest.json` | formula_id, session_id, fingerprints |
| `code/` source snapshots or unified diffs for portable FMS modules |
| `golden/` | Synthetic feature row + expected FMS + pytest sketch |

See `docs/FMS_CALIBRATION.md` §8.
