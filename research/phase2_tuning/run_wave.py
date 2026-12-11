"""Parallel Phase 2 tuning wave runner (isolated from production src/).

Usage:
    python -m research.phase2_tuning.run_wave --wave wave1 --workers 4

Reuses immutable ``v125_prod`` baseline runs from
``logs/final_gate_v113_vs_v125/runs/{test}__v125_prod`` when present (auto-runs
fallback only if missing), and executes all wave candidates across
``full``, ``ytd2026_clean``, and ``ytd2026_snapshot`` using shared read-only
``cache_pure`` (`universe_prod`, `alive_pullback_v5`).
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict
import json
import logging
from pathlib import Path
import time
from typing import Any, Dict, List, Tuple

import pandas as pd

from research.final_gate.run_final_gate import (
    DEFAULT_CACHE_DIR,
    DEFAULT_DATA_DIR,
    DEFAULT_SNAPSHOT_PATH,
    TESTS,
    _extract_equity_curve,
)
from research.phase2_tuning.strategy_tuning import TuningConfig, TuningStrategyEngine
from src.data.fx_loader import load_fx_for_fms
from src.data.storage import StorageManager
from src.engine.backtester import Backtester
from src.engine.fms_cache import CachedFmsProvider
from src.logic.fms_features import PRODUCTION_FORMULA_ID

DEFAULT_BASELINE_RUNS_DIR = Path("logs/final_gate_v113_vs_v125/runs")
DEFAULT_PHASE2_ROOT = Path("logs/phase2_tuning")
TEST_ORDER: Tuple[str, ...] = ("full", "ytd2026_clean", "ytd2026_snapshot")

WAVES: Dict[str, Dict[str, TuningConfig]] = {
    "wave1": {
        "W1A_NoHK_NoRebuyTS": TuningConfig(
            exclude_markets=(".HK",),
            no_rebuy_after_trailing=True,
        ),
        "W1B_Cap900": TuningConfig(
            exclude_markets=(".HK",),
            no_rebuy_after_trailing=True,
            max_position_cost_krw=9_000_000.0,
        ),
        "W1C_Front3x_Cap900": TuningConfig(
            exclude_markets=(".HK",),
            no_rebuy_after_trailing=True,
            max_position_cost_krw=9_000_000.0,
            front_load_buy_count=2,
            front_load_high_krw=2_700_000.0,
            front_load_mid_krw=1_800_000.0,
        ),
        "W1D_Lump5x_Cap1000": TuningConfig(
            exclude_markets=(".HK",),
            no_rebuy_after_trailing=True,
            max_position_cost_krw=10_000_000.0,
            front_load_buy_count=1,
            front_load_high_krw=4_500_000.0,
            front_load_mid_krw=3_000_000.0,
        ),
    },
    "wave2": {
        "W2A_KrwStop": TuningConfig(
            exclude_markets=(".HK",),
            no_rebuy_after_trailing=True,
            max_position_cost_krw=9_000_000.0,
            krw_denominated_stops=True,
        ),
        "W2B_RegimeBreadth": TuningConfig(
            exclude_markets=(".HK",),
            no_rebuy_after_trailing=True,
            max_position_cost_krw=9_000_000.0,
            krw_denominated_stops=True,
            regime_brake_mode="breadth_sma",
        ),
        "W2C_Regime_FxCap": TuningConfig(
            exclude_markets=(".HK",),
            no_rebuy_after_trailing=True,
            max_position_cost_krw=9_000_000.0,
            krw_denominated_stops=True,
            regime_brake_mode="breadth_sma",
            fx_us_slot_cap=12,
        ),
        "W2D_Regime_UtilUp": TuningConfig(
            exclude_markets=(".HK",),
            no_rebuy_after_trailing=True,
            max_position_cost_krw=9_000_000.0,
            krw_denominated_stops=True,
            regime_brake_mode="breadth_sma",
            max_positions=35,
            dynamic_cap_equity_pct=0.035,
        ),
    },
    "wave25": {
        "W25A_BreadthTrend": TuningConfig(
            exclude_markets=(".HK",),
            no_rebuy_after_trailing=True,
            max_position_cost_krw=9_000_000.0,
            regime_brake_mode="breadth_trend",
            min_breadth_ratio_floor=0.030,
            min_breadth_count=15,
        ),
        "W25B_IndexGate": TuningConfig(
            exclude_markets=(".HK",),
            no_rebuy_after_trailing=True,
            max_position_cost_krw=9_000_000.0,
            market_index_gate=True,
        ),
        "W25C_HybridGate": TuningConfig(
            exclude_markets=(".HK",),
            no_rebuy_after_trailing=True,
            max_position_cost_krw=9_000_000.0,
            regime_brake_mode="breadth_trend",
            min_breadth_ratio_floor=0.030,
            min_breadth_count=15,
            market_index_gate=True,
        ),
        "W25D_Hybrid_EqScale": TuningConfig(
            exclude_markets=(".HK",),
            no_rebuy_after_trailing=True,
            max_position_cost_krw=9_000_000.0,
            regime_brake_mode="breadth_trend",
            min_breadth_ratio_floor=0.030,
            min_breadth_count=15,
            market_index_gate=True,
            dynamic_budget_equity_pct=(0.0035, 0.0023),
            dynamic_cap_equity_pct=0.040,
            max_positions=25,
        ),
    },
    "wave3": {
        "W3A_RegimeConfirm": TuningConfig(
            exclude_markets=(".HK",),
            no_rebuy_after_trailing=True,
            max_position_cost_krw=9_000_000.0,
            regime_brake_mode="breadth_trend",
            min_breadth_ratio_floor=0.030,
            min_breadth_count=15,
            breadth_ma_short=10,
            regime_confirm_days=3,
            market_index_gate=True,
            dynamic_budget_equity_pct=(0.0035, 0.0023),
            dynamic_cap_equity_pct=0.040,
            max_positions=25,
            force_liq_on_cash_shortage=True,
            replace_fms_buffer=0.0,
            min_holding_days_for_force_liq=0,
            liquidation_days=20,
        ),
        "W3B_ChurnBrake": TuningConfig(
            exclude_markets=(".HK",),
            no_rebuy_after_trailing=True,
            max_position_cost_krw=9_000_000.0,
            regime_brake_mode="breadth_trend",
            min_breadth_ratio_floor=0.030,
            min_breadth_count=15,
            breadth_ma_short=5,
            regime_confirm_days=1,
            market_index_gate=True,
            dynamic_budget_equity_pct=(0.0035, 0.0023),
            dynamic_cap_equity_pct=0.040,
            max_positions=25,
            force_liq_on_cash_shortage=False,
            replace_fms_buffer=2.0,
            min_holding_days_for_force_liq=5,
            liquidation_days=20,
        ),
        "W3C_Confirm_Churn_FastLiq": TuningConfig(
            exclude_markets=(".HK",),
            no_rebuy_after_trailing=True,
            max_position_cost_krw=9_000_000.0,
            regime_brake_mode="breadth_trend",
            min_breadth_ratio_floor=0.030,
            min_breadth_count=15,
            breadth_ma_short=10,
            regime_confirm_days=3,
            market_index_gate=True,
            dynamic_budget_equity_pct=(0.0035, 0.0023),
            dynamic_cap_equity_pct=0.040,
            max_positions=25,
            force_liq_on_cash_shortage=False,
            replace_fms_buffer=2.0,
            min_holding_days_for_force_liq=5,
            liquidation_days=5,
            liquidation_small_daily_krw=1_000_000.0,
        ),
        "W3D_IndexFloor_Churn": TuningConfig(
            exclude_markets=(".HK",),
            no_rebuy_after_trailing=True,
            max_position_cost_krw=9_000_000.0,
            regime_brake_mode="breadth_floor",
            min_breadth_ratio_floor=0.030,
            min_breadth_count=15,
            regime_confirm_days=3,
            market_index_gate=True,
            dynamic_budget_equity_pct=(0.0035, 0.0023),
            dynamic_cap_equity_pct=0.040,
            max_positions=25,
            force_liq_on_cash_shortage=False,
            replace_fms_buffer=2.0,
            min_holding_days_for_force_liq=5,
            liquidation_days=5,
            liquidation_small_daily_krw=1_000_000.0,
        ),
    },
}

_W4_BASE = dict(
    exclude_markets=(".HK",),
    no_rebuy_after_trailing=True,
    max_position_cost_krw=9_000_000.0,
    regime_brake_mode="breadth_trend",
    breadth_ma_short=8,
    breadth_ma_long=80,
    min_breadth_ratio_floor=0.040,
    min_breadth_count=15,
    market_index_gate=True,
    index_gate_smas=(60, 120),
    dynamic_budget_equity_pct=(0.0040, 0.0027),
    dynamic_cap_equity_pct=0.045,
    max_positions=25,
    krw_denominated_stops=False,
)

WAVES["wave4"] = {
    "W4A_P2Slow_P4Scale": TuningConfig(**_W4_BASE),
    "W4B_LetWinnersRun": TuningConfig(
        **{
            **_W4_BASE,
            "trail_activation_pct": 0.10,
            "trail_drop_pct": 0.08,
            "trail_sell_fraction": 0.35,
        }
    ),
    "W4C_OverheatGuard": TuningConfig(
        **{
            **_W4_BASE,
            "max_entry_sma20_ext": 0.15,
            "max_entry_vol20_ann": 0.65,
        }
    ),
    "W4D_AtrHardStop": TuningConfig(
        **{
            **_W4_BASE,
            "atr_hard_stop_mult": 2.5,
            "atr_hard_stop_bounds": (0.08, 0.14),
        }
    ),
}

_W25D_BASE = dict(
    exclude_markets=(".HK",),
    no_rebuy_after_trailing=True,
    max_position_cost_krw=9_000_000.0,
    regime_brake_mode="breadth_trend",
    min_breadth_ratio_floor=0.030,
    min_breadth_count=15,
    breadth_ma_short=5,
    breadth_ma_long=60,
    index_gate_smas=(50, 100),
    market_index_gate=True,
    dynamic_budget_equity_pct=(0.0035, 0.0023),
    dynamic_cap_equity_pct=0.040,
    max_positions=25,
)

WAVES["wave45"] = {
    "W45A_W25D_LetRun": TuningConfig(
        **{
            **_W25D_BASE,
            "krw_denominated_stops": False,
            "trail_activation_pct": 0.10,
            "trail_drop_pct": 0.08,
            "trail_sell_fraction": 0.35,
        }
    ),
    "W45B_P4_LetRun": TuningConfig(
        **{
            **_W25D_BASE,
            "krw_denominated_stops": False,
            "dynamic_budget_equity_pct": (0.0040, 0.0027),
            "dynamic_cap_equity_pct": 0.045,
            "trail_activation_pct": 0.10,
            "trail_drop_pct": 0.08,
            "trail_sell_fraction": 0.35,
        }
    ),
    "W45C_P4_LetRun_AtrHS": TuningConfig(
        **{
            **_W25D_BASE,
            "krw_denominated_stops": False,
            "dynamic_budget_equity_pct": (0.0040, 0.0027),
            "dynamic_cap_equity_pct": 0.045,
            "trail_activation_pct": 0.10,
            "trail_drop_pct": 0.08,
            "trail_sell_fraction": 0.35,
            "atr_hard_stop_mult": 2.5,
            "atr_hard_stop_bounds": (0.08, 0.14),
        }
    ),
    "W45D_P4_TrailMid": TuningConfig(
        **{
            **_W25D_BASE,
            "krw_denominated_stops": False,
            "dynamic_budget_equity_pct": (0.0040, 0.0027),
            "dynamic_cap_equity_pct": 0.045,
            "trail_activation_pct": 0.10,
            "trail_drop_pct": 0.07,
            "trail_sell_fraction": 0.40,
        }
    ),
}

_W5_BASE = dict(
    **_W25D_BASE,
    krw_denominated_stops=False,
    trail_activation_pct=0.10,
    trail_drop_pct=0.07,
    trail_sell_fraction=0.40,
)
_W5_BASE["dynamic_budget_equity_pct"] = (0.0040, 0.0027)
_W5_BASE["dynamic_cap_equity_pct"] = 0.045

WAVES["wave5"] = {
    "W5A_FmsVolRank": TuningConfig(**{**_W5_BASE, "fms_vol_rank_power": 0.5}),
    "W5B_FmsVolDamp": TuningConfig(
        **{**_W5_BASE, "fms_vol_damp_ref": 0.65, "fms_vol_damp_power": 0.5}
    ),
    "W5C_VolTailCap": TuningConfig(**{**_W5_BASE, "max_entry_vol20_ann": 1.00}),
    "W5D_BiDaily_Cadence": TuningConfig(
        **{**_W5_BASE, "rebalance_interval_days": 2, "rebalance_budget_mult": 1.8}
    ),
}

# Wave 3.5 Anti-Overfitting Audit: 12 dedicated runs (LOO + Plateau + Start-Date)
WAVE35_AUDIT_RUNS: List[Tuple[str, str, str, str, TuningConfig]] = [
    # (axis, run_id, start_date, end_date, TuningConfig)
    ("LOO", "A1_LOO_NoBreadth", "2018-01-01", "2026-12-07", TuningConfig(**{**_W25D_BASE, "regime_brake_mode": "none"})),
    ("LOO", "A2_LOO_NoIndexGate", "2018-01-01", "2026-12-07", TuningConfig(**{**_W25D_BASE, "market_index_gate": False})),
    ("LOO", "A3_LOO_NoPosCap", "2018-01-01", "2026-12-07", TuningConfig(**{**_W25D_BASE, "max_position_cost_krw": None, "dynamic_cap_equity_pct": None})),
    ("LOO", "A4_LOO_AllowRebuyTS", "2018-01-01", "2026-12-07", TuningConfig(**{**_W25D_BASE, "no_rebuy_after_trailing": False})),
    ("PLATEAU", "P1_FastRegime", "2018-01-01", "2026-12-07", TuningConfig(**{**_W25D_BASE, "breadth_ma_short": 3, "breadth_ma_long": 40, "min_breadth_ratio_floor": 0.020, "index_gate_smas": (40, 80)})),
    ("PLATEAU", "P2_SlowRegime", "2018-01-01", "2026-12-07", TuningConfig(**{**_W25D_BASE, "breadth_ma_short": 8, "breadth_ma_long": 80, "min_breadth_ratio_floor": 0.040, "index_gate_smas": (60, 120)})),
    ("PLATEAU", "P3_ScaleDown", "2018-01-01", "2026-12-07", TuningConfig(**{**_W25D_BASE, "dynamic_budget_equity_pct": (0.0030, 0.0020), "dynamic_cap_equity_pct": 0.035})),
    ("PLATEAU", "P4_ScaleUp", "2018-01-01", "2026-12-07", TuningConfig(**{**_W25D_BASE, "dynamic_budget_equity_pct": (0.0040, 0.0027), "dynamic_cap_equity_pct": 0.045})),
    ("START", "S1_Start_20180401", "2018-04-01", "2026-12-07", TuningConfig(**_W25D_BASE)),
    ("START", "S2_Start_20180701", "2018-07-01", "2026-12-07", TuningConfig(**_W25D_BASE)),
    ("START", "S3_Start_20190101", "2019-01-01", "2026-12-07", TuningConfig(**_W25D_BASE)),
    ("START", "S4_Start_20200101", "2020-01-01", "2026-12-07", TuningConfig(**_W25D_BASE)),
]

# Wave 5.5 Final Anti-Overfitting Audit on W45D_P4_TrailMid: 12 dedicated runs
WAVE55_FINAL_AUDIT_RUNS: List[Tuple[str, str, str, str, TuningConfig]] = [
    # Axis 1: Final LOO Pruning
    ("LOO", "F1_LOO_NoBreadth", "2018-01-01", "2026-12-07", TuningConfig(**{**_W5_BASE, "regime_brake_mode": "none"})),
    ("LOO", "F2_LOO_NoIndexGate", "2018-01-01", "2026-12-07", TuningConfig(**{**_W5_BASE, "market_index_gate": False})),
    ("LOO", "F3_LOO_OrigTrail", "2018-01-01", "2026-12-07", TuningConfig(**{**_W5_BASE, "trail_activation_pct": 0.07, "trail_drop_pct": 0.07, "trail_sell_fraction": 0.50})),
    ("LOO", "F4_LOO_AllowRebuyTS", "2018-01-01", "2026-12-07", TuningConfig(**{**_W5_BASE, "no_rebuy_after_trailing": False})),
    # Axis 2: Final Parameter Plateau
    ("PLATEAU", "FP1_TrailTight", "2018-01-01", "2026-12-07", TuningConfig(**{**_W5_BASE, "trail_activation_pct": 0.08, "trail_drop_pct": 0.06, "trail_sell_fraction": 0.45})),
    ("PLATEAU", "FP2_TrailLoose", "2018-01-01", "2026-12-07", TuningConfig(**{**_W5_BASE, "trail_activation_pct": 0.12, "trail_drop_pct": 0.08, "trail_sell_fraction": 0.35})),
    ("PLATEAU", "FP3_ScaleDown_W25D", "2018-01-01", "2026-12-07", TuningConfig(**{**_W5_BASE, "dynamic_budget_equity_pct": (0.0035, 0.0023), "dynamic_cap_equity_pct": 0.040})),
    ("PLATEAU", "FP4_SlowRegime", "2018-01-01", "2026-12-07", TuningConfig(**{**_W5_BASE, "breadth_ma_short": 8, "breadth_ma_long": 80, "min_breadth_ratio_floor": 0.040, "index_gate_smas": (60, 120)})),
    # Axis 3: Start-Date Perturbation
    ("START", "FS1_Start_20180401", "2018-04-01", "2026-12-07", TuningConfig(**_W5_BASE)),
    ("START", "FS2_Start_20180701", "2018-07-01", "2026-12-07", TuningConfig(**_W5_BASE)),
    ("START", "FS3_Start_20190101", "2019-01-01", "2026-12-07", TuningConfig(**_W5_BASE)),
    ("START", "FS4_Start_20200101", "2020-01-01", "2026-12-07", TuningConfig(**_W5_BASE)),
]


def _baseline_run_complete(run_dir: Path) -> bool:
    req = ("equity_curve.parquet", "fills.parquet", "status_events.parquet", "run_meta.json")
    return all((run_dir / name).exists() for name in req)


def _run_one_job(job: Dict[str, Any]) -> Dict[str, Any]:
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")
    logging.getLogger("src.engine.backtester").setLevel(logging.WARNING)
    logging.getLogger("src.engine.fms_cache").setLevel(logging.WARNING)
    logging.getLogger("src.logic.initial_snapshot").setLevel(logging.WARNING)

    test_id: str = job["test_id"]
    candidate_id: str = job["candidate_id"]
    tuning_dict: Dict[str, Any] = job["tuning_dict"]
    start_ts = pd.Timestamp(job["start"])
    end_ts = pd.Timestamp(job["end"])
    out_dir = Path(job["out_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    storage = StorageManager(data_dir=job["data_dir"])
    fx_usd = job["fx_usd"]
    fx_jpy = job["fx_jpy"]
    fx_hkd = job["fx_hkd"]

    provider = CachedFmsProvider(
        cache_dir=Path(job["cache_dir"]),
        formula_id=PRODUCTION_FORMULA_ID,
        start=start_ts,
        end=end_ts,
        universe_subdir="universe_prod",
        extra_columns=("Vol20_Ann",),
    )

    bt = Backtester(
        start_date=start_ts,
        end_date=end_ts,
        initial_capital=float(job["initial_capital"]),
        storage=storage,
        simulation_id=f"phase2_{job['wave']}_{test_id}_{candidate_id}",
        run_id=1,
        fx_usdkrw=fx_usd,
        fx_jpykrw=fx_jpy,
        fx_hkdkrw=fx_hkd,
        seed_symbols=[],
        fms_formula_id=PRODUCTION_FORMULA_ID,
        entry_gate=None,
        write_snapshots=False,
        write_state=False,
        fms_provider=provider,
        log_dir=str(out_dir / "bt_logs"),
        initial_snapshot_path=job["initial_snapshot_path"],
        strategy_preset="legacy_v125",
    )

    if candidate_id != "v125_prod":
        dyn_b = tuning_dict.get("dynamic_budget_equity_pct")
        cfg = TuningConfig(
            exclude_markets=tuple(tuning_dict.get("exclude_markets", ())),
            no_rebuy_after_trailing=bool(tuning_dict.get("no_rebuy_after_trailing", False)),
            max_position_cost_krw=tuning_dict.get("max_position_cost_krw"),
            front_load_buy_count=int(tuning_dict.get("front_load_buy_count", 0)),
            front_load_high_krw=float(tuning_dict.get("front_load_high_krw", 900_000.0)),
            front_load_mid_krw=float(tuning_dict.get("front_load_mid_krw", 600_000.0)),
            krw_denominated_stops=bool(tuning_dict.get("krw_denominated_stops", False)),
            regime_brake_mode=str(tuning_dict.get("regime_brake_mode", "none")),
            fx_us_slot_cap=tuning_dict.get("fx_us_slot_cap"),
            dynamic_cap_equity_pct=tuning_dict.get("dynamic_cap_equity_pct"),
            max_positions=int(tuning_dict.get("max_positions", 25)),
            min_breadth_ratio_floor=float(tuning_dict.get("min_breadth_ratio_floor", 0.030)),
            min_breadth_count=int(tuning_dict.get("min_breadth_count", 15)),
            market_index_gate=bool(tuning_dict.get("market_index_gate", False)),
            dynamic_budget_equity_pct=tuple(dyn_b) if dyn_b is not None else None,
            breadth_ma_short=int(tuning_dict.get("breadth_ma_short", 5)),
            breadth_ma_long=int(tuning_dict.get("breadth_ma_long", 60)),
            index_gate_smas=tuple(tuning_dict.get("index_gate_smas", (50, 100))),
            regime_confirm_days=int(tuning_dict.get("regime_confirm_days", 1)),
            force_liq_on_cash_shortage=bool(tuning_dict.get("force_liq_on_cash_shortage", True)),
            replace_fms_buffer=float(tuning_dict.get("replace_fms_buffer", 0.0)),
            min_holding_days_for_force_liq=int(tuning_dict.get("min_holding_days_for_force_liq", 0)),
            liquidation_days=int(tuning_dict.get("liquidation_days", 20)),
            liquidation_small_daily_krw=float(
                tuning_dict.get("liquidation_small_daily_krw", 200_000.0)
            ),
            trail_activation_pct=float(tuning_dict.get("trail_activation_pct", 0.07)),
            trail_drop_pct=float(tuning_dict.get("trail_drop_pct", 0.07)),
            trail_sell_fraction=float(tuning_dict.get("trail_sell_fraction", 0.50)),
            max_entry_sma20_ext=tuning_dict.get("max_entry_sma20_ext"),
            max_entry_vol20_ann=tuning_dict.get("max_entry_vol20_ann"),
            atr_hard_stop_mult=tuning_dict.get("atr_hard_stop_mult"),
            atr_hard_stop_bounds=tuple(tuning_dict.get("atr_hard_stop_bounds", (0.08, 0.14))),
            fms_vol_rank_power=float(tuning_dict.get("fms_vol_rank_power", 0.0)),
            fms_vol_damp_ref=tuning_dict.get("fms_vol_damp_ref"),
            fms_vol_damp_power=float(tuning_dict.get("fms_vol_damp_power", 0.5)),
            rebalance_interval_days=int(tuning_dict.get("rebalance_interval_days", 1)),
            rebalance_budget_mult=float(tuning_dict.get("rebalance_budget_mult", 1.0)),
        )
        bt.strategy = TuningStrategyEngine(
            tuning=cfg,
            initial_snapshot_tickers=list(bt.positions.keys()),
            voo_krw=job.get("voo_krw"),
            kr_idx=job.get("kr_idx"),
        )

    init_cash = float(bt.cash)
    init_cap = float(bt.initial_capital)
    init_pos_count = len(bt.positions)

    bt.run()
    wall_sec = time.perf_counter() - t0

    eq_df = _extract_equity_curve(bt.history)
    eq_df.to_parquet(out_dir / "equity_curve.parquet", index=False)

    fills_df = pd.DataFrame(bt.fills)
    if fills_df.empty:
        fills_df = pd.DataFrame(
            columns=[
                "date",
                "ticker",
                "side",
                "quantity",
                "price",
                "fx",
                "amount_krw",
                "reason",
                "liquidation_reason",
                "position_closed",
            ]
        )
    else:
        fills_df["date"] = pd.to_datetime(fills_df["date"]).dt.normalize()
    fills_df.to_parquet(out_dir / "fills.parquet", index=False)

    events_df = pd.DataFrame(bt.status_events)
    if events_df.empty:
        events_df = pd.DataFrame(
            columns=["date", "ticker", "event", "reason", "shares", "slot", "action"]
        )
    else:
        events_df["date"] = pd.to_datetime(events_df["date"]).dt.normalize()
    events_df.to_parquet(out_dir / "status_events.parquet", index=False)

    final_eq = float(eq_df["equity"].iloc[-1]) if len(eq_df) else init_cap
    tot_ret = ((final_eq / init_cap) - 1.0) * 100.0 if init_cap > 0 else 0.0

    meta = {
        "wave": job["wave"],
        "test_id": test_id,
        "test_label": TESTS[test_id]["label"] if test_id in TESTS else job.get("test_label", test_id),
        "strategy_id": candidate_id,
        "tuning": tuning_dict,
        "start": job["start"],
        "end": job["end"],
        "initial_capital": init_cap,
        "initial_cash_krw": init_cash,
        "initial_holdings_count": init_pos_count,
        "initial_snapshot_path": job["initial_snapshot_path"],
        "n_days": int(len(eq_df)),
        "first_date": str(eq_df["date"].iloc[0].date()) if len(eq_df) else None,
        "last_date": str(eq_df["date"].iloc[-1].date()) if len(eq_df) else None,
        "final_equity": final_eq,
        "total_return_pct": tot_ret,
        "n_fills": int(len(fills_df)),
        "n_status_events": int(len(events_df)),
        "fallback_calls": int(provider.fallback_calls),
        "wall_sec": round(wall_sec, 2),
    }
    (out_dir / "run_meta.json").write_text(
        json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return meta


def build_jobs(
    wave: str,
    *,
    out_root: Path,
    baseline_runs_dir: Path = DEFAULT_BASELINE_RUNS_DIR,
    data_dir: str = DEFAULT_DATA_DIR,
    cache_dir: Path = DEFAULT_CACHE_DIR,
) -> List[Dict[str, Any]]:
    runs_dir = out_root / "runs"

    if wave in ("wave35_audit", "wave55_final_audit"):
        audit_spec = (
            WAVE35_AUDIT_RUNS if wave == "wave35_audit" else WAVE55_FINAL_AUDIT_RUNS
        )
        jobs: List[Dict[str, Any]] = []
        for axis, run_id, start_s, end_s, cfg in audit_spec:
            jobs.append(
                {
                    "wave": wave,
                    "test_id": axis.lower(),
                    "test_label": f"Audit {axis}: {run_id} ({start_s}..{end_s})",
                    "candidate_id": run_id,
                    "tuning_dict": asdict(cfg),
                    "start": start_s,
                    "end": end_s,
                    "initial_capital": 300_000_000.0,
                    "initial_snapshot_path": None,
                    "out_dir": str(runs_dir / run_id),
                    "data_dir": data_dir,
                    "cache_dir": str(cache_dir),
                }
            )
        return jobs

    if wave not in WAVES:
        raise ValueError(f"Unknown wave '{wave}'. Available: {sorted(WAVES)}")

    candidates = WAVES[wave]
    jobs = []

    # Queue full runs first, then ytd2026_snapshot, then ytd2026_clean
    test_priority = ("full", "ytd2026_snapshot", "ytd2026_clean")

    # Fallback: schedule v125_prod only if baseline artifact is missing
    for test_id in test_priority:
        base_dir = baseline_runs_dir / f"{test_id}__v125_prod"
        if not _baseline_run_complete(base_dir):
            tcfg = TESTS[test_id]
            jobs.append(
                {
                    "wave": wave,
                    "test_id": test_id,
                    "candidate_id": "v125_prod",
                    "tuning_dict": {},
                    "start": tcfg["start"],
                    "end": tcfg["end"],
                    "initial_capital": tcfg["initial_capital"],
                    "initial_snapshot_path": tcfg["initial_snapshot_path"],
                    "out_dir": str(runs_dir / f"{test_id}__v125_prod"),
                    "data_dir": data_dir,
                    "cache_dir": str(cache_dir),
                }
            )

    for test_id in test_priority:
        tcfg = TESTS[test_id]
        for cand_id, tuning_cfg in candidates.items():
            jobs.append(
                {
                    "wave": wave,
                    "test_id": test_id,
                    "candidate_id": cand_id,
                    "tuning_dict": asdict(tuning_cfg),
                    "start": tcfg["start"],
                    "end": tcfg["end"],
                    "initial_capital": tcfg["initial_capital"],
                    "initial_snapshot_path": tcfg["initial_snapshot_path"],
                    "out_dir": str(runs_dir / f"{test_id}__{cand_id}"),
                    "data_dir": data_dir,
                    "cache_dir": str(cache_dir),
                }
            )
    return jobs


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Phase 2 tuning wave in parallel.")
    parser.add_argument(
        "--wave",
        default="wave1",
        choices=sorted(list(WAVES.keys()) + ["wave35_audit", "wave55_final_audit"]),
    )
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--data-dir", default=DEFAULT_DATA_DIR)
    parser.add_argument("--cache-dir", default=str(DEFAULT_CACHE_DIR))
    parser.add_argument("--out-root", default=None)
    parser.add_argument("--baseline-runs-dir", default=str(DEFAULT_BASELINE_RUNS_DIR))
    args = parser.parse_args()

    out_root = Path(args.out_root) if args.out_root else (DEFAULT_PHASE2_ROOT / args.wave)
    out_root.mkdir(parents=True, exist_ok=True)
    baseline_dir = Path(args.baseline_runs_dir)

    print(f"[phase2:{args.wave}] Loading FX and index series once...")
    fx_usd, fx_jpy, fx_hkd = load_fx_for_fms()

    # Load VOO_KRW and 102110.KS index series for market_index_gate
    data_path = Path(args.data_dir)
    voo_df = pd.read_parquet(data_path / "VOO.parquet")
    voo_df.index = pd.to_datetime(voo_df.index).normalize()
    col_v = "Adj Close" if "Adj Close" in voo_df.columns else "Close"
    voo_s = voo_df[col_v].astype(float).sort_index()
    voo_krw = (voo_s * fx_usd.reindex(voo_s.index, method="ffill")).dropna()

    kr_df = pd.read_parquet(data_path / "102110.KS.parquet")
    kr_df.index = pd.to_datetime(kr_df.index).normalize()
    col_k = "Adj Close" if "Adj Close" in kr_df.columns else "Close"
    kr_idx = kr_df[col_k].astype(float).sort_index().dropna()

    jobs = build_jobs(
        args.wave,
        out_root=out_root,
        baseline_runs_dir=baseline_dir,
        data_dir=args.data_dir,
        cache_dir=Path(args.cache_dir),
    )
    for j in jobs:
        j["fx_usd"] = fx_usd
        j["fx_jpy"] = fx_jpy
        j["fx_hkd"] = fx_hkd
        j["voo_krw"] = voo_krw
        j["kr_idx"] = kr_idx

    print(
        f"[phase2:{args.wave}] Launching {len(jobs)} runs with workers={args.workers} "
        f"(baseline reuse dir: {baseline_dir})"
    )
    t_all = time.perf_counter()
    results: List[Dict[str, Any]] = []

    if args.workers <= 1:
        for j in jobs:
            meta = _run_one_job(j)
            results.append(meta)
            print(
                f"  DONE {meta['test_id']:17s} | {meta['strategy_id']:20s} | "
                f"ret={meta['total_return_pct']:+8.2f}% | fills={meta['n_fills']:5d} | "
                f"fb={meta['fallback_calls']} | {meta['wall_sec']:.1f}s"
            )
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            fut_map = {pool.submit(_run_one_job, j): j for j in jobs}
            for fut in as_completed(fut_map):
                meta = fut.result()
                results.append(meta)
                print(
                    f"  DONE {meta['test_id']:17s} | {meta['strategy_id']:20s} | "
                    f"ret={meta['total_return_pct']:+8.2f}% | fills={meta['n_fills']:5d} | "
                    f"fb={meta['fallback_calls']} | {meta['wall_sec']:.1f}s"
                )

    total_wall = time.perf_counter() - t_all
    manifest = {
        "wave": args.wave,
        "total_wall_sec": round(total_wall, 2),
        "workers": args.workers,
        "baseline_runs_dir": str(baseline_dir),
        "runs": sorted(results, key=lambda r: (r["test_id"], r["strategy_id"])),
    }
    (out_root / "run_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"[phase2:{args.wave}] Completed {len(results)} runs in {total_wall:.1f}s.")


if __name__ == "__main__":
    main()
