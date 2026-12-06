# logs/

Local runtime output from simulations and the Streamlit dashboard. **Not committed** (except this file): see `.gitignore`.

Typical contents after a run:

| Path | Role |
|------|------|
| `simulation_state.json` | Latest serialized history for the dashboard (includes FMS fingerprints when present) |
| `snapshots/<simulation_id>/run_*/snapshot_*.json` | Optional per-day event dumps (FMS `scorer_fingerprint` / `production_fingerprint`) |
| `chart_snapshots/<simulation_id>/run_*/growth.png` (+ `.html`) | **End-of-run** growth curve (Base 100 log) for overnight review |
| `chart_snapshots/<simulation_id>/run_*/portfolio.png` (+ `.html`) | **End-of-run** portfolio stacked area; HTML always written, PNG needs `kaleido` |
| `simulation_report_dry.csv` / `simulation_report_full.csv` / `simulation_report_fixed.csv` | Monte Carlo / fixed-date CSV outputs (with `run_mode` column since v1.18.0) |
| `snapshots/<simulation_id>/run_*/run_manifest.json` | Per-run manifest written before the loop: `run_mode`, requested / applied period, app version, fingerprints (v1.18.0) |
| `run_registry.csv` | One row per finished run (random and fixed) for A/B comparison across sessions (v1.18.0) |
| `sim.pid` | PID of the running `src.main`; the dashboard uses it to stop only that process (v1.18.0) |
| `fms_lab/` | FMS / EQ lab (**local only**). Keep baselines, coverage/FX reports, hypotheses, and `RETROSPECTIVE.md` / `gate_c_summary.json`. Purge bulky `candidates/`, caches, and Gate BT dumps after the session closes (`docs/FMS_CALIBRATION.md` §7). Live vs lab: `docs/PRODUCTION_BASELINE.md`. |
| `observe_*/` | Ad-hoc observation BTs (local only) |
| `archive/<fingerprint>/` | Obsolete BT artifacts moved by `scripts/purge_obsolete_backtests.py` (keep ≤2 fingerprints) |

Snapshots / state may include `entry_gate_id` / `entry_gate_fingerprint` alongside FMS fingerprints (v1.13.6+).

Isolation harnesses never write here: pytest runs each test from its own temp dir (`tests/conftest.py`) and the smoke script writes `tests/fixtures/logs/`.

A fresh clone has an empty or absent `logs/` directory until you run `run_simulation.bat` or `python -m src.main`.

**Fingerprint / purge:** After an FMS production promote, archive or delete runs whose fingerprint ≠ current production (`python scripts/purge_obsolete_backtests.py --legacy-as-obsolete`). Dry-run is default; pass `--execute` to apply. Never delete `data/` or `tests/fixtures/`.

---

### 로그 디렉토리 권장 사항 (KR)
* **주의**: 이 디렉토리 내 임시 파일들은 백테스터 재구동 시 자동으로 덮어씌워지고 용량이 매우 커질 수 있습니다. 
* 특정 시뮬레이션 결과를 보존하고 싶다면 파일명이나 디렉토리명을 백업 또는 복사해 두시기 바랍니다. 스냅샷은 특정 일자의 오류 디버깅 시 진입/체결 단가를 분석하는 데 필수적입니다.
