"""Lab session state, budgets, and hard-stop gates."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

from src.logic.fms_fingerprint import fingerprint_metadata, production_fingerprint

ROOT = Path(__file__).resolve().parents[3]
LAB_DIR = ROOT / "logs" / "fms_lab"
STATE_NAME = "session_state.json"

FOLD_SEAL = "fold_seal_v1_2018-2023_holdout_2022H2"

FOLDS = {
    "train": ("2018-01-01", "2020-12-31"),
    "val": ("2021-01-01", "2021-12-31"),
    "stress": ("2022-01-01", "2022-06-30"),
    "holdout": ("2022-07-01", "2023-06-30"),
}

BUDGETS = {
    "max_ranking_trials": 150,
    "early_stop_no_improve": 40,
    "max_strategy_bt": 8,
    "max_panel_builds": 1,
    "max_mc_before_promote": 0,
    "max_archive_fingerprints": 2,
}

MARGINS = {
    "min_rank_ic_20_delta": 0.01,
    "min_top20_excess_20_delta": 0.005,
    "max_hit_m7_worsen": 0.01,
    "max_hard_rate_worsen_bt": 0.02,
}


class BudgetExceeded(RuntimeError):
    """Raised when a lab budget hard-cap is hit."""


@dataclass
class LabSession:
    session_id: str
    phase: str = "dev"
    last_gate: Optional[str] = None
    gate_go: Dict[str, bool] = field(default_factory=dict)
    trial_count: int = 0
    trials_since_val_improve: int = 0
    bt_count: int = 0
    panel_builds: int = 0
    shortlist: List[str] = field(default_factory=list)
    notes: List[str] = field(default_factory=list)
    production_fingerprint: str = field(default_factory=production_fingerprint)
    fold_seal: str = FOLD_SEAL

    @property
    def path(self) -> Path:
        return LAB_DIR / self.session_id / STATE_NAME

    def save(self) -> None:
        LAB_DIR.mkdir(parents=True, exist_ok=True)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        payload = asdict(self)
        payload["budgets"] = BUDGETS
        payload["margins"] = MARGINS
        payload["folds"] = FOLDS
        payload["fingerprint_meta"] = fingerprint_metadata(
            fms_session_id=self.session_id
        )
        with open(self.path, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, indent=2, ensure_ascii=False)

    @classmethod
    def load(cls, session_id: str) -> "LabSession":
        path = LAB_DIR / session_id / STATE_NAME
        with open(path, encoding="utf-8") as fh:
            raw = json.load(fh)
        keep = {
            k: raw[k]
            for k in (
                "session_id",
                "phase",
                "last_gate",
                "gate_go",
                "trial_count",
                "trials_since_val_improve",
                "bt_count",
                "panel_builds",
                "shortlist",
                "notes",
                "production_fingerprint",
                "fold_seal",
            )
            if k in raw
        }
        return cls(**keep)

    def record_trial(self, *, val_improved: bool) -> None:
        if self.trial_count >= BUDGETS["max_ranking_trials"]:
            raise BudgetExceeded(
                f"ranking trials capped at {BUDGETS['max_ranking_trials']}"
            )
        self.trial_count += 1
        if val_improved:
            self.trials_since_val_improve = 0
        else:
            self.trials_since_val_improve += 1
        if self.trials_since_val_improve >= BUDGETS["early_stop_no_improve"]:
            raise BudgetExceeded(
                f"early-stop: {BUDGETS['early_stop_no_improve']} trials without val improve"
            )
        self.save()

    def record_bt(self) -> None:
        if self.bt_count >= BUDGETS["max_strategy_bt"]:
            raise BudgetExceeded(
                f"strategy-gate BT capped at {BUDGETS['max_strategy_bt']}"
            )
        self.bt_count += 1
        self.save()

    def record_panel_build(self) -> None:
        if self.panel_builds >= BUDGETS["max_panel_builds"]:
            raise BudgetExceeded(
                f"panel builds capped at {BUDGETS['max_panel_builds']} per session"
            )
        self.panel_builds += 1
        self.save()

    def set_gate(self, gate: str, go: bool, note: str = "") -> None:
        self.last_gate = gate
        self.gate_go[gate] = go
        if note:
            self.notes.append(f"{gate}: {note}")
        self.save()

    def require_gate_a(self) -> None:
        if not self.gate_go.get("A"):
            raise RuntimeError("Gate A not GO — ranking search forbidden")


def gate_a_checklist(session: LabSession, extras: Dict[str, bool]) -> Dict[str, Any]:
    """Evaluate Gate A prerequisites (caller supplies booleans)."""
    required = {
        "protocol_doc": extras.get("protocol_doc", False),
        "params_inject_tests": extras.get("params_inject_tests", False),
        "panel_smoke": extras.get("panel_smoke", False),
        "fx_coverage": extras.get("fx_coverage", False),
        "baseline_report": extras.get("baseline_report", False),
        "budget_counters": extras.get("budget_counters", True),
        "fingerprint_purge": extras.get("fingerprint_purge", False),
        "handoff_template": extras.get("handoff_template", False),
        "fold_seal_match": session.fold_seal == FOLD_SEAL,
    }
    go = all(required.values())
    return {"go": go, "checks": required}
