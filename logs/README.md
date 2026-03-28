# logs/

Local runtime output from simulations and the Streamlit dashboard. **Not committed** (except this file): see `.gitignore`.

Typical contents after a run:

| Path | Role |
|------|------|
| `simulation_state.json` | Latest serialized history for the dashboard |
| `snapshots/<simulation_id>/run_*/snapshot_*.json` | Optional per-day event dumps |
| `simulation_report_dry.csv` / `simulation_report_full.csv` | Monte Carlo CSV outputs (when enabled) |

A fresh clone has an empty or absent `logs/` directory until you run `run_simulation.bat` or `python -m src.main`.
