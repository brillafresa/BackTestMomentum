"""Tests for Train/Val/Test split seal (--unlock-test), tied-zero deciles, and CSV schemas."""

from __future__ import annotations

import numpy as np
import pandas as pd

from research.fms_lab.evaluate_formulas import (
    assign_split_and_seal,
    evaluate_panel,
    main as evaluate_main,
)
from src.logic.fms_features import LEGACY_SPARSE_FMS_COLUMNS, PRODUCTION_FMS_COLUMNS


def _synthetic_research_panel() -> pd.DataFrame:
    rng = np.random.default_rng(99)
    dates = [
        pd.Timestamp("2019-06-07"),
        pd.Timestamp("2020-06-05"),
        pd.Timestamp("2021-06-04"),
        pd.Timestamp("2022-06-03"),
        pd.Timestamp("2023-06-02"),  # OOS Test
        pd.Timestamp("2024-06-07"),  # OOS Test
    ]
    rows = []
    for d in dates:
        is_test = d >= pd.Timestamp("2023-01-01")
        for i in range(45):
            # Force >40% negative R_3M so max(R_3M, 0)*R2_3M has heavy ties at 0.0
            r3m = -0.10 if i < 20 else float(rng.uniform(0.01, 0.60))
            r2 = float(rng.uniform(0.2, 0.98))
            row = {
                "asof": d,
                "ticker": f"SYM_{i:03d}",
                "tradeable": bool(i < 40),  # 40 tradeable, 5 non-tradeable
                "filter_status": "정상" if i < 40 else "치명적 변동성",
                "R_1M": r3m / 3.0,
                "R_3M": r3m,
                "R_4M": r3m * 1.2,
                "R_6M": r3m * 1.6,
                "R2_3M": r2,
                "R2_4M": r2,
                "R2_6M": r2,
                "Vol20_Ann": float(rng.uniform(0.15, 0.55)),
                "Vol60_Ann": float(rng.uniform(0.12, 0.50)),
                "SEG_RET_0_5": float(rng.uniform(-0.03, 0.08)),
                "SEG_RET_5_21": float(rng.uniform(-0.05, 0.12)),
                "SEG_RET_21_63": max(r3m * 0.5, -0.10),
                "PRIOR_SUPPORT_SIGN": 1.0 if r3m > 0 else 0.0,
                "MID_DIP_RECOVERY": float(rng.uniform(0.0, 0.02)),
                "STALE_AFTER_RUN": float(rng.uniform(0.0, 0.01)),
                "RECENT_UP_DAYS_5D": float(rng.integers(0, 6)),
                "RECENT_JUMP_SHARE_5D": float(rng.uniform(0.1, 0.7)),
                "TREND_EFFICIENCY_REWARD_15D": float(rng.uniform(0.0, 0.6)),
                "DD_RECOVERY": float(rng.uniform(0.1, 1.0)),
                "TREND_QUALITY_21D": float(rng.uniform(-0.01, 0.03)),
                "JUMP_DISCONTINUITY_3M": float(rng.uniform(0.0, 0.2)),
                "UNDER_EMA20_DAYS": float(rng.integers(0, 20)),
                "STALE_AGE": float(rng.uniform(0.0, 0.5)),
                "UP_STREAK_5D": float(rng.integers(0, 5)),
                "RANGE_COMPRESSION_20D": float(rng.uniform(0.4, 1.6)),
                # Make OOS Test returns absurdly huge (999.0) so any leak is unmistakable
                "fwd_ret_10d": 999.0 if is_test else float(0.02 + 0.1 * r3m),
                "fwd_ret_20d": 999.0 if is_test else float(0.03 + 0.2 * r3m + rng.normal(0, 0.03)),
                "fwd_ret_40d": 999.0 if is_test else float(0.05 + 0.3 * r3m + rng.normal(0, 0.04)),
                "fwd_ret_60d": 999.0 if is_test else float(0.06 + 0.4 * r3m + rng.normal(0, 0.05)),
                "fwd_alpha_20d": 999.0 if is_test else float(0.01 + 0.2 * r3m),
                "fwd_alpha_40d": 999.0 if is_test else float(0.02 + 0.3 * r3m),
                "fwd_alpha_60d": 999.0 if is_test else float(0.03 + 0.4 * r3m),
                "mae_low_20d": -0.05,
                "mae_low_60d": -0.15 if i % 5 == 0 else -0.06,
                "hit_hs12_20d": False,
                "hit_hs12_60d": bool(i % 5 == 0),
                "mfe_60d": 0.22,
                "sustained_gain_60d": bool((not is_test) and (i >= 25) and (i % 5 != 0)),
            }
            for c in (*PRODUCTION_FMS_COLUMNS, *LEGACY_SPARSE_FMS_COLUMNS):
                assert c in row
            rows.append(row)
    return pd.DataFrame(rows)


def test_test_split_is_sealed_by_default_and_unlocked_only_with_flag(tmp_path, capsys):
    panel = _synthetic_research_panel()
    panel_path = tmp_path / "research_panel.parquet"
    out_dir = tmp_path / "out_locked"
    panel.to_parquet(panel_path)

    sealed = assign_split_and_seal(panel, unlock_test=False)
    assert set(sealed["split"].unique()) == {"train", "val"}
    assert (sealed["asof"] < pd.Timestamp("2023-01-01")).all()

    rc = evaluate_main(["--panel", str(panel_path), "--output-dir", str(out_dir)])
    assert rc == 0
    captured = capsys.readouterr().out
    assert "999." not in captured

    summary = pd.read_csv(out_dir / "step1_baseline_summary.csv")
    deciles = pd.read_csv(out_dir / "step1_decile_monotonicity.csv")
    bands = pd.read_csv(out_dir / "step1_prod_band_breakdown.csv")

    assert set(summary["split"].unique()) == {"train", "val"}
    assert set(deciles["split"].unique()) == {"train", "val"}
    assert set(bands["split"].unique()) == {"train", "val"}

    # Even with >40% tied zeros in base_r3m_x_r2, all 10 deciles D1..D10 exist
    r3m_deciles = deciles[
        (deciles["formula"] == "base_r3m_x_r2") & (deciles["split"] == "train")
    ]
    assert list(r3m_deciles["decile"]) == [f"D{k}" for k in range(1, 11)]

    # Required bands exist in prod_band_breakdown
    assert set(bands["band"]).issubset({"<1.5", "1.5~4.5", "4.5~7.5", "7.5~12", ">=12"})

    # Now explicitly pass --unlock-test -> test fold appears and audit log written
    out_unlocked = tmp_path / "out_unlocked"
    res_unlocked = evaluate_panel(panel, unlock_test=True, output_dir=out_unlocked)
    assert "test" in set(res_unlocked["summary"]["split"].unique())
    assert (out_unlocked / "test_unlock_audit.jsonl").exists()
