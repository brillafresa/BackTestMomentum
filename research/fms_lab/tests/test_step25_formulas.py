"""Step 2.5 harness: 0-baseline anti-bond-ETF inversion, modifier monotonicity, 5Y breakdown & OOS seal."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from research.fms_lab import formulas as step1_formulas
from research.fms_lab.evaluate_step25 import main as step25_main
from research.fms_lab.step25_formulas import (
    ANCHOR_FORMULAS,
    CANDIDATE_FORMULAS,
    STEP25_FORMULAS,
    STEP25_INPUT_COLUMNS,
    score_step25_formulas,
)
from src.logic.fms_features import PRODUCTION_FMS_COLUMNS


def _base_row(**overrides) -> dict:
    row = {
        "R_3M": 0.18,
        "R_4M": 0.24,
        "R_6M": 0.32,
        "R2_3M": 0.65,
        "R2_4M": 0.68,
        "R2_6M": 0.72,
        "Vol60_Ann": 0.32,
        "CHOP_RATIO": 1.4,
        "UNDER_EMA20_DAYS": 14.0,
        "POST_SPIKE_STALL": 0.0,
        "DD_RECOVERY": 0.75,
        "SEG_RET_21_63": 0.09,
        # Production v5 columns so anchors can also run on synthetic rows
        "SEG_RET_0_5": 0.01,
        "SEG_RET_5_21": 0.04,
        "PRIOR_SUPPORT_SIGN": 1.0,
        "MID_DIP_RECOVERY": 0.0,
        "STALE_AFTER_RUN": 0.0,
        "RECENT_UP_DAYS_5D": 3.0,
        "RECENT_JUMP_SHARE_5D": 0.55,
        "TREND_EFFICIENCY_REWARD_15D": 0.25,
    }
    row.update(overrides)
    return row


def test_step25_registry_has_13_formulas_with_three_anchors():
    assert len(STEP25_FORMULAS) == 13
    assert list(ANCHOR_FORMULAS) == [
        "prod_alive_pullback_v5",
        "base_sharpe_3m",
        "base_sharpe_6m",
    ]
    assert list(CANDIDATE_FORMULAS) == [
        "M1_clean_blend_3m6m",
        "M2_clean_geom_3m6m",
        "M3_diminish_p75",
        "M4_r3m_r4m_bridge",
        "Q1_chop_guard",
        "Q2_ema20_guard",
        "Q3_stall_and_ddrec",
        "Q4_mid_support",
        "S1_invariant_core",
        "S2_invariant_diminish",
    ]


def test_zero_baseline_and_no_defensive_bond_etf_inversion():
    flat_bond = _base_row(
        R_3M=0.0,
        R_4M=0.0,
        R_6M=0.0,
        SEG_RET_21_63=0.0,
        Vol60_Ann=0.02,
        R2_3M=0.50,
        R2_4M=0.50,
        R2_6M=0.50,
        CHOP_RATIO=0.2,
        UNDER_EMA20_DAYS=0.0,
        POST_SPIKE_STALL=0.0,
        DD_RECOVERY=1.0,
    )
    falling_bond = _base_row(
        R_3M=-0.04,
        R_4M=-0.05,
        R_6M=-0.06,
        SEG_RET_21_63=-0.02,
        Vol60_Ann=0.03,
        R2_3M=0.60,
        R2_4M=0.60,
        R2_6M=0.60,
        CHOP_RATIO=0.3,
        UNDER_EMA20_DAYS=45.0,
        POST_SPIKE_STALL=0.0,
        DD_RECOVERY=0.1,
    )
    tiny_drift_bond = _base_row(
        R_3M=0.005,
        R_4M=0.007,
        R_6M=0.010,
        SEG_RET_21_63=0.003,
        Vol60_Ann=0.03,
        R2_3M=0.50,
        R2_4M=0.50,
        R2_6M=0.50,
        CHOP_RATIO=0.4,
        UNDER_EMA20_DAYS=5.0,
        POST_SPIKE_STALL=0.0,
        DD_RECOVERY=1.0,
    )
    uptrend_leader = _base_row(
        R_3M=0.22,
        R_4M=0.30,
        R_6M=0.45,
        SEG_RET_21_63=0.12,
        Vol60_Ann=0.38,
        R2_3M=0.75,
        R2_4M=0.75,
        R2_6M=0.75,
        CHOP_RATIO=1.2,
        UNDER_EMA20_DAYS=10.0,
        POST_SPIKE_STALL=0.0,
        DD_RECOVERY=0.85,
    )
    df = pd.DataFrame([flat_bond, falling_bond, tiny_drift_bond, uptrend_leader])
    scores = score_step25_formulas(df, list(CANDIDATE_FORMULAS))
    for name, s in scores.items():
        s_flat, s_fall, s_tiny, s_lead = s.to_numpy()
        assert s_flat == pytest.approx(0.0, abs=1e-15), f"{name} non-zero at R=0: {s_flat}"
        assert s_fall <= 0.0, f"{name} positive on falling stock: {s_fall}"
        assert s_lead > 3.0 * s_tiny > 0.0, (
            f"{name} failed anti-inversion check: leader={s_lead}, tiny_bond={s_tiny}"
        )


def test_modifier_monotonic_directions_and_full_60d_domain():
    df_vol = pd.DataFrame([_base_row(Vol60_Ann=v) for v in (0.20, 0.40, 0.70)])
    for name, s in score_step25_formulas(df_vol, list(CANDIDATE_FORMULAS)).items():
        arr = s.to_numpy()
        assert arr[0] > arr[1] > arr[2], f"{name} not decreasing in Vol60_Ann: {arr}"

    df_chop = pd.DataFrame([_base_row(CHOP_RATIO=c) for c in (0.5, 2.5, 5.0)])
    for name in ("Q1_chop_guard", "S1_invariant_core", "S2_invariant_diminish"):
        arr = STEP25_FORMULAS[name](df_chop).to_numpy()
        assert arr[0] > arr[1] > arr[2], f"{name} not decreasing in CHOP_RATIO: {arr}"

    df_u20 = pd.DataFrame([_base_row(UNDER_EMA20_DAYS=u) for u in (0.0, 20.0, 40.0, 60.0)])
    for name in ("Q2_ema20_guard", "S1_invariant_core", "S2_invariant_diminish"):
        arr = STEP25_FORMULAS[name](df_u20).to_numpy()
        assert arr[0] > arr[1] > arr[2] > arr[3], (
            f"{name} saturated or non-monotonic on [0..60] UNDER_EMA20_DAYS: {arr}"
        )

    df_stall = pd.DataFrame([_base_row(POST_SPIKE_STALL=x) for x in (0.0, 0.01, 0.04)])
    for name in ("Q3_stall_and_ddrec", "S1_invariant_core", "S2_invariant_diminish"):
        arr = STEP25_FORMULAS[name](df_stall).to_numpy()
        assert arr[0] > arr[1] > arr[2], f"{name} not decreasing in POST_SPIKE_STALL: {arr}"

    df_dd = pd.DataFrame([_base_row(DD_RECOVERY=d) for d in (0.1, 0.5, 1.0)])
    for name in ("Q3_stall_and_ddrec", "S1_invariant_core", "S2_invariant_diminish"):
        arr = STEP25_FORMULAS[name](df_dd).to_numpy()
        assert arr[0] < arr[1] < arr[2], f"{name} not increasing in DD_RECOVERY: {arr}"


def test_candidates_finite_and_4m_6m_fallbacks_and_anchor_parity():
    rows = [
        _base_row(),
        _base_row(R_6M=22.0, R_4M=12.0, R_3M=5.8),
        _base_row(Vol60_Ann=0.0, CHOP_RATIO=0.0, UNDER_EMA20_DAYS=0.0),
        _base_row(UNDER_EMA20_DAYS=999.0, POST_SPIKE_STALL=5.0, CHOP_RATIO=99.0),
        _base_row(R_4M=np.nan, R2_4M=np.nan, R_6M=np.nan, R2_6M=np.nan),
        _base_row(R_3M=np.inf, Vol60_Ann=-np.inf, POST_SPIKE_STALL=np.inf, DD_RECOVERY=-np.inf),
        _base_row(**{c: np.nan for c in STEP25_INPUT_COLUMNS}),
        _base_row(R_3M=-0.69, R_4M=-0.80, R_6M=-0.89, R2_3M=0.0, R2_4M=0.0, R2_6M=0.0),
    ]
    df = pd.DataFrame(rows)
    for name, s in score_step25_formulas(df, list(CANDIDATE_FORMULAS)).items():
        assert np.isfinite(s.to_numpy()).all(), f"{name} produced non-finite values"

    dropped = df.drop(
        columns=["R_4M", "R2_4M", "R_6M", "R2_6M", "CHOP_RATIO", "UNDER_EMA20_DAYS", "POST_SPIKE_STALL", "DD_RECOVERY"]
    )
    for name, s in score_step25_formulas(dropped, list(CANDIDATE_FORMULAS)).items():
        assert np.isfinite(s.to_numpy()).all(), f"{name} non-finite when columns missing"

    # 4M & 6M missing must fall back cleanly to 3M values
    a = _base_row(R_4M=np.nan, R2_4M=np.nan, R_6M=np.nan, R2_6M=np.nan)
    b = _base_row(R_4M=0.18, R2_4M=0.65, R_6M=0.18, R2_6M=0.65)
    fb_df = pd.DataFrame([a, b])
    for name, s in score_step25_formulas(fb_df, list(CANDIDATE_FORMULAS)).items():
        assert s.iloc[0] == pytest.approx(s.iloc[1], rel=0, abs=1e-15), name

    # Anchor bit-parity with Step 1
    anc_df = pd.DataFrame([_base_row(), _base_row(R_6M=np.nan), _base_row(Vol60_Ann=0.05, R_3M=-0.2)])
    pairs = {
        "prod_alive_pullback_v5": step1_formulas.score_prod_alive_pullback_v5,
        "base_sharpe_3m": step1_formulas.score_base_sharpe_3m,
        "base_sharpe_6m": step1_formulas.score_base_sharpe_6m,
    }
    for name, fn in pairs.items():
        got = STEP25_FORMULAS[name](anc_df).to_numpy()
        ref = fn(anc_df).to_numpy()
        assert np.array_equal(got, ref, equal_nan=True), name


def _synthetic_step25_panel() -> pd.DataFrame:
    rng = np.random.default_rng(2025)
    voo_by_year = {
        2018: 0.01, 2019: 0.03, 2020: 0.04, 2021: 0.05, 2022: -0.02,
        2023: 0.02, 2024: 0.025, 2025: -0.01, 2026: 0.035,
    }
    dates = []
    for yr in sorted(voo_by_year):
        dates.extend(pd.date_range(f"{yr}-03-02", periods=3, freq="W-FRI"))
    rows = []
    for d in dates:
        yr = int(d.year)
        is_test = d >= pd.Timestamp("2023-01-01")
        voo_ret = voo_by_year[yr]
        for i in range(36):
            r3 = float(rng.normal(0.10, 0.18))
            chop = float(rng.uniform(0.5, 4.8))
            u20 = float(rng.integers(0, 56))
            stall = float(max(rng.normal(0.005, 0.015), 0.0))
            ddrec = float(rng.uniform(0.0, 1.0))
            row = _base_row(
                R_3M=r3,
                R_4M=float(r3 * 1.2 + rng.normal(0, 0.03)),
                R_6M=float(r3 * 1.5 + rng.normal(0, 0.05)),
                R2_3M=float(rng.uniform(0.1, 0.95)),
                R2_4M=float(rng.uniform(0.1, 0.95)),
                R2_6M=float(rng.uniform(0.1, 0.95)),
                Vol60_Ann=float(rng.uniform(0.05, 0.65)),
                CHOP_RATIO=chop,
                UNDER_EMA20_DAYS=u20,
                POST_SPIKE_STALL=stall,
                DD_RECOVERY=ddrec,
                SEG_RET_21_63=float(rng.normal(0.04, 0.10)),
            )
            for c in PRODUCTION_FMS_COLUMNS:
                row.setdefault(c, float(rng.normal(0, 0.05)))
            # Test rows carry a 999+ sentinel (leak detector) but a recoverable VOO = ret - alpha.
            ret = (
                999.0 + r3
                if is_test
                else float(0.015 + 0.18 * r3 - 0.01 * chop + rng.normal(0, 0.03))
            )
            row.update(
                {
                    "asof": d,
                    "ticker": f"T{i:03d}",
                    "region": ["USA", "KOR", "HKG"][i % 3],
                    "tradeable": bool(i < 33),
                    "filter_status": "정상",
                    "fwd_ret_20d": ret * 0.4 if not is_test else 999.0,
                    "fwd_ret_40d": ret * 0.7 if not is_test else 999.0,
                    "fwd_ret_60d": ret,
                    "fwd_alpha_60d": ret - voo_ret,
                    "mae_low_60d": -0.14 if i % 4 == 0 else -0.05,
                    "hit_hs12_60d": bool(i % 4 == 0),
                    "sustained_gain_60d": bool((not is_test) and ret >= 0.10 and i % 4 != 0),
                }
            )
            rows.append(row)
    return pd.DataFrame(rows)


def test_step25_yearly_breakdown_and_test_seal_e2e(tmp_path, capsys):
    panel_path = tmp_path / "research_panel.parquet"
    _synthetic_step25_panel().to_parquet(panel_path, index=False)

    out = tmp_path / "locked"
    assert step25_main(["--panel", str(panel_path), "--output-dir", str(out)]) == 0
    stdout = capsys.readouterr().out
    assert "999.0" not in stdout
    assert "TEST" not in stdout.upper().replace("TEST: SEALED", "")
    assert not (out / "test_unlock_audit.jsonl").exists()

    summary = pd.read_csv(out / "step25_nonlinear_summary.csv")
    yearly = pd.read_csv(out / "step25_yearly_breakdown.csv")
    deciles = pd.read_csv(out / "step25_nonlinear_deciles.csv")

    assert set(summary["split"]) == {"train", "val"}
    assert set(deciles["split"]) == {"train", "val"}
    assert set(summary["formula"]) == set(STEP25_FORMULAS)
    assert set(yearly["year"].astype(str)) == {"2018", "2019", "2020", "2021", "2022"}
    assert len(yearly) == 13 * 5

    for frame in (summary, yearly, deciles):
        num = frame.select_dtypes("number")
        ret_cols = [
            c for c in num.columns if ("ret" in c or "alpha" in c) and not c.endswith("_year")
        ]
        assert (num[ret_cols].abs() < 100).all().all()
    assert set(yearly["worst_ret_year"]).issubset({2018, 2019, 2020, 2021, 2022})
    assert set(yearly["worst_ic_year"]).issubset({2018, 2019, 2020, 2021, 2022})

    # Check exact VOO annual returns & 5Y win/worst consistency
    voo_expected = {2018: 0.01, 2019: 0.03, 2020: 0.04, 2021: 0.05, 2022: -0.02}
    for yr, exp_v in voo_expected.items():
        got_v = yearly.loc[yearly["year"] == yr, "voo_ret_60d_mean"].to_numpy()
        np.testing.assert_allclose(got_v, exp_v, rtol=0, atol=1e-12)

    b3 = yearly.loc[yearly["formula"] == "base_sharpe_3m"].iloc[0]
    assert int(b3["years_beat_base3m_ic_radj_5y"]) == 0
    assert int(b3["years_beat_base3m_ret60_5y"]) == 0

    for fname, grp in yearly.groupby("formula"):
        assert int(grp["years_beat_voo_5y"].iloc[0]) == int(grp["beat_voo_ret60"].sum()), fname
        assert grp["worst_year_top20_ret_60d"].iloc[0] == pytest.approx(
            grp["top20_ret_60d_mean"].min()
        ), fname
        assert grp["worst_year_ic_risk_adj_60d"].iloc[0] == pytest.approx(
            grp["ic_risk_adj_60d_mean"].min()
        ), fname

    s1_dec = deciles[(deciles["formula"] == "S1_invariant_core") & (deciles["split"] == "val")]
    assert list(s1_dec["decile"]) == [f"D{k}" for k in range(1, 11)]

    # Unlock check: test split appears, audit log written, 5Y aggregates stay restricted to 2018..2022
    out_u = tmp_path / "unlocked"
    assert step25_main(["--panel", str(panel_path), "--output-dir", str(out_u), "--unlock-test"]) == 0
    capsys.readouterr()
    assert (out_u / "test_unlock_audit.jsonl").exists()
    summary_u = pd.read_csv(out_u / "step25_nonlinear_summary.csv")
    assert "test" in set(summary_u["split"])
    val_locked = summary.loc[summary["split"] == "val"].set_index("formula")
    val_unlocked = summary_u.loc[summary_u["split"] == "val"].set_index("formula")
    np.testing.assert_allclose(
        val_locked["worst_year_top20_ret_60d"],
        val_unlocked["worst_year_top20_ret_60d"],
        rtol=0,
        atol=1e-12,
    )

PRE_CONFIRMED_6 = [
    "M4_r3m_r4m_bridge",
    "base_sharpe_3m",
    "Q4_mid_support",
    "S1_invariant_core",
    "S2_invariant_diminish",
    "prod_alive_pullback_v5",
]
OOS_VOO = {2023: 0.02, 2024: 0.025, 2025: -0.01, 2026: 0.035}


def test_locked_yearly_has_no_oos_rows_or_columns(tmp_path, capsys):
    panel_path = tmp_path / "research_panel.parquet"
    _synthetic_step25_panel().to_parquet(panel_path, index=False)
    out = tmp_path / "locked"
    assert step25_main(["--panel", str(panel_path), "--output-dir", str(out)]) == 0
    capsys.readouterr()
    yearly = pd.read_csv(out / "step25_yearly_breakdown.csv")
    summary = pd.read_csv(out / "step25_nonlinear_summary.csv")
    assert set(yearly["year"]) == {2018, 2019, 2020, 2021, 2022}
    for frame in (yearly, summary):
        assert not [c for c in frame.columns if c.endswith("_oos")]
    assert "is_partial_year" not in yearly.columns


def test_unlock_adds_2023_2026_yearly_rows_with_separate_oos_aggregates(tmp_path, capsys):
    panel_path = tmp_path / "research_panel.parquet"
    _synthetic_step25_panel().to_parquet(panel_path, index=False)
    out_l = tmp_path / "locked"
    out_u = tmp_path / "unlocked"
    assert step25_main(["--panel", str(panel_path), "--output-dir", str(out_l)]) == 0
    assert step25_main(["--panel", str(panel_path), "--output-dir", str(out_u), "--unlock-test"]) == 0
    capsys.readouterr()

    yl = pd.read_csv(out_l / "step25_yearly_breakdown.csv")
    yu = pd.read_csv(out_u / "step25_yearly_breakdown.csv")
    assert set(yu["year"]) == set(range(2018, 2027))
    assert len(yu) == 13 * 9

    # VOO matches the independent per-year value for in-sample and OOS years.
    for yr, exp_v in {**{2018: 0.01, 2019: 0.03, 2020: 0.04, 2021: 0.05, 2022: -0.02}, **OOS_VOO}.items():
        got_v = yu.loc[yu["year"] == yr, "voo_ret_60d_mean"].to_numpy()
        np.testing.assert_allclose(got_v, exp_v, rtol=0, atol=1e-12)

    # Latest (partial) year flagged; others not.
    partial = yu.groupby("year")["is_partial_year"].first()
    assert bool(partial.loc[2026]) is True
    assert not partial.loc[[y for y in partial.index if y != 2026]].any()

    # 5Y aggregates unchanged by unlocking (strictly 2018..2022).
    agg_cols = [
        "years_beat_voo_5y", "years_beat_base3m_ic_radj_5y", "years_beat_base3m_ret60_5y",
        "worst_year_ic_risk_adj_60d", "worst_ic_year", "worst_year_top20_ret_60d",
        "worst_ret_year", "worst_year_top20_alpha_60d",
    ]
    a_l = yl.drop_duplicates("formula").set_index("formula")[agg_cols]
    a_u = yu.drop_duplicates("formula").set_index("formula")[agg_cols].loc[a_l.index]
    pd.testing.assert_frame_equal(a_l, a_u, check_exact=False, atol=1e-12, rtol=0)
    assert set(yu["worst_ret_year"]).issubset({2018, 2019, 2020, 2021, 2022})

    # OOS aggregates computed over 2023..2026 only.
    for fname, grp in yu.groupby("formula"):
        oos = grp.loc[grp["year"] >= 2023]
        assert int(oos["years_beat_voo_oos"].iloc[0]) == int(oos["beat_voo_ret60"].sum()), fname
        assert oos["worst_year_top20_ret_60d_oos"].iloc[0] == pytest.approx(
            oos["top20_ret_60d_mean"].min()
        ), fname
        assert int(oos["worst_ret_year_oos"].iloc[0]) in OOS_VOO

    summary_u = pd.read_csv(out_u / "step25_nonlinear_summary.csv")
    assert "years_beat_voo_oos" in summary_u.columns


def test_formulas_filter_restricts_oos_scoring_and_rejects_unknown(tmp_path, capsys):
    panel_path = tmp_path / "research_panel.parquet"
    _synthetic_step25_panel().to_parquet(panel_path, index=False)
    out = tmp_path / "six"
    argv = [
        "--panel", str(panel_path), "--output-dir", str(out), "--unlock-test",
        "--formulas", ",".join(PRE_CONFIRMED_6),
    ]
    assert step25_main(argv) == 0
    capsys.readouterr()
    summary = pd.read_csv(out / "step25_nonlinear_summary.csv")
    yearly = pd.read_csv(out / "step25_yearly_breakdown.csv")
    deciles = pd.read_csv(out / "step25_nonlinear_deciles.csv")
    for frame in (summary, yearly, deciles):
        assert set(frame["formula"]) == set(PRE_CONFIRMED_6)
    assert "test" in set(summary["split"])
    assert len(yearly) == 6 * 9

    with pytest.raises(ValueError, match="Unknown formula"):
        step25_main(
            ["--panel", str(panel_path), "--output-dir", str(tmp_path / "bad"), "--formulas", "M1_clean_blend_3m6m,nope"]
        )
