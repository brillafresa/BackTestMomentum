# logs/

Local runtime output from simulations and the Streamlit dashboard. **Not committed** (except this file): see `.gitignore`.

Typical contents after a run:

| Path | Role |
|------|------|
| `simulation_state.json` | Latest serialized history for the dashboard |
| `snapshots/<simulation_id>/run_*/snapshot_*.json` | Optional per-day event dumps |
| `simulation_report_dry.csv` / `simulation_report_full.csv` | Monte Carlo CSV outputs (when enabled) |

A fresh clone has an empty or absent `logs/` directory until you run `run_simulation.bat` or `python -m src.main`.

---

### 로그 디렉토리 권장 사항 (KR)
* **주의**: 이 디렉토리 내 임시 파일들은 백테스터 재구동 시 자동으로 덮어씌워지고 용량이 매우 커질 수 있습니다. 
* 특정 시뮬레이션 결과를 보존하고 싶다면 파일명이나 디렉토리명을 백업 또는 복사해 두시기 바랍니다. 스냅샷은 특정 일자의 오류 디버깅 시 진입/체결 단가를 분석하는 데 필수적입니다.
