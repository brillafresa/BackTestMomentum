"""Step 2 harness: formula safety/direction, engine parity vs Step 1, health metrics, Test seal."""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
import pytest

from research.fms_lab import formulas as step1_formulas
from research.fms_lab.evaluate_formulas import _evaluate_split_fast
from research.fms_lab.evaluate_step2 import feature_columns, main as step2_main
from research.fms_lab.step2_engine import add_derived_targets, evaluate_matrix, submit_matrix
from research.fms_lab.step2_formulas import (
    ANCHOR_FORMULAS,
    CANDIDATE_FORMULAS,
    STEP2_FORMULAS,
    score_step2_formulas,
)
from src.logic.fms_features import PRODUCTION_FMS_COLUMNS

STEP2_INPUTS = (
    "R_3M",
    "R_6M",
    "R2_3M",
    "R2_6M",
    "Vol60_Ann",
    "MaxDD_3M",
    "MaxDD_6M",
    "DOWNSIDE_RMS_20D",
    "VOL_ASYMMETRY_20D",
    "CHOP_RATIO",
    "EXT_FROM_HIGH_21",
    "AboveEMA50",
    "SEG_RET_0_5",
    "SEG_RET_5_21",
    "RECENT_JUMP_SHARE_5D",
    "STALE_AFTER_RUN",
    "TREND_EFFICIENCY_REWARD_15D",
    "PRIOR_SUPPORT_SIGN",
)


def _base_row(**overrides) -> dict:
    row = {
        "R_3M": 0.12,
        "R_6M": 0.25,
        "R2_3M": 0.6,
        "R2_6M": 0.7,
        "Vol60_Ann": 0.30,
        "MaxDD_3M": -10.0,
        "MaxDD_6M": -15.0,
        "DOWNSIDE_RMS_20D": 0.17,
        "VOL_ASYMMETRY_20D": 0.02,
        "CHOP_RATIO": 1.5,
        "EXT_FROM_HIGH_21": 0.03,
        "AboveEMA50": 0.04,
        "SEG_RET_0_5": 0.01,
        "SEG_RET_5_21": 0.03,
        "RECENT_JUMP_SHARE_5D": 0.6,
        "STALE_AFTER_RUN": 0.0,
        "TREND_EFFICIENCY_REWARD_15D": 0.2,
        "PRIOR_SUPPORT_SIGN": 1.0,
        "SEG_RET_21_63": 0.08,
        "MID_DIP_RECOVERY": 0.0,
        "RECENT_UP_DAYS_5D": 3.0,
    }
    row.update(overrides)
    return row


def test_candidate_registry_has_18_formulas_with_three_anchors():
    assert len(STEP2_FORMULAS) == 18
    assert list(ANCHOR_FORMULAS) == ["prod_alive_pullback_v5", "base_sharpe_3m", "base_sharpe_6m"]
    assert len(CANDIDATE_FORMULAS) == 15


def test_candidates_finite_under_nan_inf_extremes_and_missing_columns():
    rows = [
        _base_row(),
        _base_row(R_6M=22.0, R_3M=5.8),
        _base_row(Vol60_Ann=0.0, DOWNSIDE_RMS_20D=0.0),
        _base_row(MaxDD_3M=-91.0, MaxDD_6M=-91.0),
        _base_row(R2_6M=np.nan, R_6M=np.nan, MaxDD_6M=np.nan),
        _base_row(R_3M=np.inf, Vol60_Ann=-np.inf, CHOP_RATIO=np.inf),
        _base_row(**{c: np.nan for c in STEP2_INPUTS}),
        _base_row(R_3M=-0.69, R_6M=-0.89, R2_3M=0.0, R2_6M=0.0),
        _base_row(STALE_AFTER_RUN=0.78, RECENT_JUMP_SHARE_5D=np.nan, SEG_RET_0_5=1.08),
    ]
    df = pd.DataFrame(rows)
    scores = score_step2_formulas(df, list(CANDIDATE_FORMULAS))
    for name, s in scores.items():
        assert np.isfinite(s.to_numpy()).all(), f"{name} produced non-finite values"

    missing = pd.DataFrame(rows).drop(
        columns=["R_6M", "R2_6M", "MaxDD_6M", "CHOP_RATIO", "EXT_FROM_HIGH_21", "VOL_ASYMMETRY_20D"]
    )
    for name, s in score_step2_formulas(missing, list(CANDIDATE_FORMULAS)).items():
        assert np.isfinite(s.to_numpy()).all(), f"{name} non-finite with missing columns"


def test_6m_missing_falls_back_to_3m_values():
    a = _base_row(R_6M=np.nan, R2_6M=np.nan, MaxDD_6M=np.nan)
    b = _base_row(R_6M=0.12, R2_6M=0.6, MaxDD_6M=-10.0)
    df = pd.DataFrame([a, b])
    for name, s in score_step2_formulas(df, list(CANDIDATE_FORMULAS)).items():
        assert s.iloc[0] == pytest.approx(s.iloc[1], rel=0, abs=1e-15), name


def test_direction_vol_stale_and_downside_asymmetry():
    vols = [0.2, 0.4, 0.8]
    df = pd.DataFrame([_base_row(Vol60_Ann=v) for v in vols])
    vol_scaled = [n for n in CANDIDATE_FORMULAS if n[0] in "ABCDE"]
    for name, s in score_step2_formulas(df, vol_scaled).items():
        arr = s.to_numpy()
        assert arr[0] > arr[1] > arr[2], f"{name} not decreasing in Vol60_Ann: {arr}"

    stale = pd.DataFrame([_base_row(STALE_AFTER_RUN=x) for x in (0.0, 0.01, 0.05)])
    arr = STEP2_FORMULAS["D2_stale_guard"](stale).to_numpy()
    assert arr[0] > arr[1] > arr[2]

    asym = pd.DataFrame([_base_row(VOL_ASYMMETRY_20D=x) for x in (0.3, 0.0, -0.3)])
    arr = STEP2_FORMULAS["B3_asym_vol"](asym).to_numpy()
    assert arr[0] > arr[1] > arr[2]


def test_anchors_bit_identical_to_step1():
    df = pd.DataFrame(
        [_base_row(), _base_row(R_6M=np.nan), _base_row(Vol60_Ann=0.05, R_3M=-0.2)]
    )
    for c in PRODUCTION_FMS_COLUMNS:
        if c not in df.columns:
            df[c] = 0.1
    pairs = {
        "prod_alive_pullback_v5": step1_formulas.score_prod_alive_pullback_v5,
        "base_sharpe_3m": step1_formulas.score_base_sharpe_3m,
        "base_sharpe_6m": step1_formulas.score_base_sharpe_6m,
    }
    for name, fn in pairs.items():
        got = STEP2_FORMULAS[name](df).to_numpy()
        ref = fn(df).to_numpy()
        assert np.array_equal(got, ref, equal_nan=True), name


def _synthetic_eval_frame(seed: int = 7, n_days: int = 6, n: int = 37) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    dates = pd.date_range("2019-01-04", periods=n_days, freq="W-FRI")
    regions = ["USA", "KOR", "HKG", "JPN"]
    for d in dates:
        for i in range(n):
            r60 = float(rng.normal(0.02, 0.1))
            rows.append(
                {
                    "asof": d,
                    "ticker": f"T{i:03d}",
                    "region": regions[i % 4],
                    "Vol60_Ann": float(rng.uniform(0.1, 0.6)),
                    "fwd_ret_20d": float(rng.normal(0.01, 0.05)) if i != 3 else np.nan,
                    "fwd_ret_40d": float(rng.normal(0.015, 0.07)),
                    "fwd_ret_60d": r60 if i != 5 else np.nan,
                    "fwd_alpha_60d": r60 - 0.01 if i != 7 else np.nan,
                    "mae_low_60d": float(-abs(rng.normal(0.08, 0.05))),
                    "hit_hs12_60d": bool(rng.random() < 0.3),
                    "sustained_gain_60d": bool(r60 >= 0.1),
                }
            )
    return pd.DataFrame(rows).sort_values(["asof", "ticker"]).reset_index(drop=True)


def test_engine_parity_with_step1_split_evaluator():
    df = add_derived_targets(_synthetic_eval_frame())
    rng = np.random.default_rng(11)
    s_cont = rng.normal(size=len(df))
    s_ties = np.round(rng.normal(size=len(df)), 1)
    s_nan = rng.normal(size=len(df))
    s_nan[rng.random(len(df)) < 0.15] = np.nan
    X = np.column_stack([s_cont, s_ties, s_nan])
    names = ["cont", "ties", "with_nan"]
    df["split"] = "train"

    summary, deciles = evaluate_matrix(df, X, names, ["train"], with_topk=True)
    summary = summary.set_index("name")
    for j, name in enumerate(names):
        sub = df.copy()
        sub["score"] = X[:, j]
        ref_row, ref_dec = _evaluate_split_fast(name, "train", sub)
        for key, ref_val in ref_row.items():
            if key in ("formula", "split"):
                continue
            got_val = summary.loc[name, key]
            if isinstance(ref_val, float) and np.isnan(ref_val):
                assert np.isnan(got_val), (name, key)
            else:
                assert got_val == pytest.approx(ref_val, rel=1e-9, abs=1e-12), (name, key, got_val, ref_val)
        got_dec = deciles[deciles["name"] == name].reset_index(drop=True)
        assert list(got_dec["decile"]) == list(ref_dec["decile"])
        for col in ref_dec.columns:
            if col in ("formula", "split", "decile"):
                continue
            np.testing.assert_allclose(
                got_dec[col].to_numpy(dtype=float),
                ref_dec[col].to_numpy(dtype=float),
                rtol=1e-9,
                atol=1e-12,
                err_msg=f"{name}.{col}",
            )


def test_edge_decile_mode_matches_full_mode_d1_d10():
    df = add_derived_targets(_synthetic_eval_frame(seed=3))
    df["split"] = "train"
    rng = np.random.default_rng(5)
    X = rng.normal(size=(len(df), 2))
    X[rng.random(len(df)) < 0.2, 1] = np.nan
    full_s, full_d = evaluate_matrix(df, X, ["a", "b"], ["train"], with_topk=False)
    edge_s, edge_d = evaluate_matrix(
        df, X, ["a", "b"], ["train"], with_topk=False, full_deciles=False
    )
    assert set(edge_d["decile"]) == {"D1", "D10"}
    ref = full_d[full_d["decile"].isin(["D1", "D10"])].reset_index(drop=True)
    cols = [c for c in ref.columns if c != "fwd_ret_60d_median"]
    pd.testing.assert_frame_equal(edge_d[cols].reset_index(drop=True), ref[cols])
    np.testing.assert_allclose(
        edge_s["d10_minus_d1_ret_60d"], full_s["d10_minus_d1_ret_60d"], rtol=0, atol=0
    )
    np.testing.assert_allclose(edge_s["ic_60d_mean"], full_s["ic_60d_mean"], rtol=0, atol=0)


def test_column_chunks_and_process_pool_identical_to_single_pass():
    df = add_derived_targets(_synthetic_eval_frame(seed=9))
    df["split"] = "train"
    rng = np.random.default_rng(1)
    X = rng.normal(size=(len(df), 5))
    X[rng.random(len(df)) < 0.1, 2] = np.nan
    names = [f"c{i}" for i in range(5)]
    s1, d1 = evaluate_matrix(df, X, names, ["train"], with_topk=True)
    s3, d3 = submit_matrix(None, df, X, names, ["train"], with_topk=True, n_chunks=3)()
    pd.testing.assert_frame_equal(s1, s3)
    pd.testing.assert_frame_equal(d1, d3)
    with ProcessPoolExecutor(max_workers=2) as pool:
        sp_, dp_ = submit_matrix(pool, df, X, names, ["train"], with_topk=True, n_chunks=2)()
    pd.testing.assert_frame_equal(s1, sp_)
    pd.testing.assert_frame_equal(d1, dp_)


def test_health_metrics_turnover_vol_and_market_mix_exact():
    dates = pd.date_range("2019-01-04", periods=3, freq="W-FRI")
    rows = []
    for w, d in enumerate(dates):
        for i in range(25):
            if i < 10:
                region = "USA"
            elif i < 20:
                region = "KOR"
            elif i < 23:
                region = "HKG"
            else:
                region = "JPN"
            vol = 0.1 if i < 5 else (0.3 if i < 20 else 0.5)
            rows.append(
                {
                    "asof": d,
                    "ticker": f"T{i:02d}",
                    "region": region,
                    "Vol60_Ann": vol,
                    "score": float(100 - i) if w == 0 else float(i),
                    "fwd_ret_20d": 0.01 * i,
                    "fwd_ret_40d": 0.01 * i,
                    "fwd_ret_60d": 0.01 * i,
                    "fwd_alpha_60d": 0.0,
                    "mae_low_60d": -0.05,
                    "hit_hs12_60d": False,
                    "sustained_gain_60d": False,
                }
            )
    df = add_derived_targets(pd.DataFrame(rows))
    df["split"] = "train"
    summary, _ = evaluate_matrix(
        df, df[["score"]].to_numpy(dtype=float), ["score"], ["train"], with_topk=True
    )
    row = summary.iloc[0]
    assert row["top20_weekly_turnover"] == pytest.approx(0.125)
    assert row["top20_avg_vol60"] == pytest.approx((0.25 + 0.35 + 0.35) / 3.0)
    assert row["top20_us_pct"] == pytest.approx((0.5 + 0.25 + 0.25) / 3.0)
    assert row["top20_kr_pct"] == pytest.approx(0.5)
    assert row["top20_hk_pct"] == pytest.approx(0.1)
    assert row["top20_other_pct"] == pytest.approx((0.0 + 0.1 + 0.1) / 3.0)


def _synthetic_step2_panel() -> pd.DataFrame:
    rng = np.random.default_rng(2026)
    dates = list(pd.date_range("2019-03-01", periods=3, freq="W-FRI"))
    dates += list(pd.date_range("2021-03-05", periods=3, freq="W-FRI"))
    dates += list(pd.date_range("2023-03-03", periods=3, freq="W-FRI"))
    rows = []
    for d in dates:
        is_test = d >= pd.Timestamp("2023-01-01")
        for i in range(40):
            r3 = float(rng.normal(0.08, 0.2))
            row = _base_row(
                R_3M=r3,
                R_6M=float(r3 * 1.5 + rng.normal(0, 0.05)),
                R2_3M=float(rng.uniform(0.05, 0.95)),
                R2_6M=float(rng.uniform(0.05, 0.95)),
                Vol60_Ann=float(rng.uniform(0.05, 0.7)),
                MaxDD_3M=float(-rng.uniform(1, 40)),
                MaxDD_6M=float(-rng.uniform(1, 55)),
                SEG_RET_0_5=float(rng.normal(0.005, 0.04)),
                STALE_AFTER_RUN=float(max(rng.normal(0, 0.005), 0)),
            )
            for c in PRODUCTION_FMS_COLUMNS:
                row.setdefault(c, float(rng.normal(0, 0.1)))
            ret = 999.0 if is_test else float(0.02 + 0.2 * r3 + rng.normal(0, 0.05))
            row.update(
                {
                    "asof": d,
                    "ticker": f"S{i:03d}",
                    "region": ["USA", "KOR", "HKG"][i % 3],
                    "tradeable": bool(i < 36),
                    "filter_status": "정상",
                    "fwd_ret_10d": ret,
                    "fwd_ret_20d": ret,
                    "fwd_ret_40d": ret,
                    "fwd_ret_60d": ret,
                    "fwd_alpha_20d": ret,
                    "fwd_alpha_40d": ret,
                    "fwd_alpha_60d": ret,
                    "mae_low_20d": -0.04,
                    "mae_low_60d": -0.15 if i % 5 == 0 else -0.06,
                    "hit_hs12_20d": False,
                    "hit_hs12_60d": bool(i % 5 == 0),
                    "mfe_60d": 0.2,
                    "sustained_gain_60d": bool((not is_test) and ret >= 0.1 and i % 5 != 0),
                }
            )
            rows.append(row)
    return pd.DataFrame(rows)


def test_feature_diagnostics_exclude_all_forward_targets():
    panel = add_derived_targets(_synthetic_step2_panel())
    feats = feature_columns(panel)
    leaked = {"risk_adj_60d", "win_60d", "hs12_60d_num", "sustained_60d_num"} & set(feats)
    assert not leaked
    assert not [f for f in feats if f.startswith(("fwd_", "mae_", "mfe_", "hit_", "sustained_"))]
    assert "R_3M" in feats and "Vol60_Ann" in feats


def test_step2_main_seals_test_by_default_and_unlocks_only_with_flag(tmp_path, capsys):
    panel_path = tmp_path / "research_panel.parquet"
    _synthetic_step2_panel().to_parquet(panel_path, index=False)

    out = tmp_path / "locked"
    assert step2_main(["--panel", str(panel_path), "--output-dir", str(out)]) == 0
    stdout = capsys.readouterr().out
    assert "999.0" not in stdout
    assert "TEST" not in stdout.upper().replace("TEST: SEALED", "")

    names = (
        "step2_feature_diagnostics.csv",
        "step2_nonlinear_summary.csv",
        "step2_nonlinear_deciles.csv",
    )
    for fname in names:
        frame = pd.read_csv(out / fname)
        assert set(frame["split"].unique()) == {"train", "val"}, fname
        num = frame.select_dtypes("number")
        ret_cols = [c for c in num.columns if "ret" in c or "alpha" in c]
        assert (num[ret_cols].abs() < 100).all().all(), fname
    assert not (out / "test_unlock_audit.jsonl").exists()

    summary = pd.read_csv(out / "step2_nonlinear_summary.csv")
    assert set(summary["formula"]) == set(STEP2_FORMULAS)
    deciles = pd.read_csv(out / "step2_nonlinear_deciles.csv")
    a2 = deciles[(deciles["formula"] == "A2_geom_sharpe_3m6m") & (deciles["split"] == "train")]
    assert list(a2["decile"]) == [f"D{k}" for k in range(1, 11)]

    out_u = tmp_path / "unlocked"
    assert step2_main(
        ["--panel", str(panel_path), "--output-dir", str(out_u), "--unlock-test"]
    ) == 0
    capsys.readouterr()
    summary_u = pd.read_csv(out_u / "step2_nonlinear_summary.csv")
    assert "test" in set(summary_u["split"])
    assert (out_u / "test_unlock_audit.jsonl").exists()
