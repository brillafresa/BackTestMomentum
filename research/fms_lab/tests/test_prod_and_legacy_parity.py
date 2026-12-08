"""Exact numerical parity against production FMSCalculator, UniverseSimulator, and legacy v4.7."""

from __future__ import annotations

import numpy as np
import pandas as pd

from research.fms_lab.formulas import score_all_formulas
from research.fms_lab.symbol_worker import (
    check_eligibility_at_asofs,
    extract_symbol_panel_rows,
)
from src.data.storage import StorageManager
from src.logic.analysis import FMSCalculator
from src.logic.fms_features import (
    PRODUCTION_FMS_COLUMNS,
    score_legacy_sparse_fms_features,
    score_production_fms_features,
)
from src.logic.universe import UniverseSimulator


def _synthetic_multimarket_world():
    rng = np.random.default_rng(20261207)
    all_bdays = pd.bdate_range("2019-01-02", "2021-06-30")
    fx_usd = pd.Series(1150.0 + np.cumsum(rng.normal(0.05, 3.0, len(all_bdays))), index=all_bdays)
    fx_jpy = pd.Series(10.5 + np.cumsum(rng.normal(0.0, 0.03, len(all_bdays))), index=all_bdays)
    fx_hkd = pd.Series(148.0 + np.cumsum(rng.normal(0.01, 0.4, len(all_bdays))), index=all_bdays)

    # Drop distinct holiday sets for US vs KR vs HK so as-of holiday logic is exercised
    us_holidays = {pd.Timestamp("2020-07-03"), pd.Timestamp("2020-11-26"), pd.Timestamp("2021-01-18")}
    kr_holidays = {pd.Timestamp("2020-09-30"), pd.Timestamp("2020-10-01"), pd.Timestamp("2020-10-02"), pd.Timestamp("2021-02-12")}
    hk_holidays = {pd.Timestamp("2020-10-01"), pd.Timestamp("2020-10-02"), pd.Timestamp("2021-02-12"), pd.Timestamp("2021-02-15")}

    specs = [
        ("US_ALPHA", us_holidays, 45.0, 0.0022, 0.015, 600_000.0),
        ("US_BETA", us_holidays, 8.0, -0.0005, 0.025, 450_000.0),  # fails $10 / perf screen sometimes
        ("US_LOWVOL", us_holidays, 30.0, 0.0018, 0.012, 120_000.0),  # fails 300k vol screen
        ("005930.KS", kr_holidays, 55000.0, 0.0015, 0.018, 1_000_000.0),
        ("035420.KS", kr_holidays, 180000.0, 0.0025, 0.045, 300_000.0),  # high vol -> may trip TR>30%
        ("0700.HK", hk_holidays, 380.0, 0.0019, 0.020, 800_000.0),
    ]
    data_map = {}
    for sym, hols, p0, mu, sig, vol in specs:
        idx = pd.DatetimeIndex([d for d in all_bdays if d not in hols])
        rets = rng.normal(mu, sig, len(idx))
        close = p0 * np.exp(np.cumsum(rets))
        open_p = close * (1.0 + rng.normal(0.0, 0.004, len(idx)))
        high_p = np.maximum(open_p, close) * (1.0 + np.abs(rng.normal(0.006, 0.008, len(idx))))
        low_p = np.minimum(open_p, close) * (1.0 - np.abs(rng.normal(0.006, 0.008, len(idx))))
        if sym == "035420.KS":
            # Inject an extreme >30% TR day to test Tradeable=False parity
            high_p[320] = close[319] * 1.38
        data_map[sym] = pd.DataFrame(
            {
                "Open": open_p,
                "High": high_p,
                "Low": low_p,
                "Close": close,
                "Adj Close": close * 0.995,
                "Volume": np.full(len(idx), vol),
            },
            index=idx,
        )
    return data_map, fx_usd, fx_jpy, fx_hkd


def test_universe_simulator_and_fms_calculator_exact_parity(tmp_path):
    data_map, fx_usd, fx_jpy, fx_hkd = _synthetic_multimarket_world()
    sm = StorageManager(str(tmp_path / "parquet_store"))
    for sym, df in data_map.items():
        sm.save_data(sym, df)
    sim = UniverseSimulator(sm, tracking_labels={}, denylist=[])

    test_dates = [
        pd.Timestamp("2020-10-02"),  # KR & HK on Chuseok/National Day holiday, US open
        pd.Timestamp("2020-11-27"),  # Day after US Thanksgiving
        pd.Timestamp("2021-02-12"),  # Lunar New Year Friday
        pd.Timestamp("2021-03-19"),  # Regular Friday
    ]

    # 1. Exact UniverseSimulator eligibility parity across all dates & symbols
    for sym, df in data_map.items():
        fast_elig = check_eligibility_at_asofs(sym, df, test_dates, is_leveraged_inverse=False)
        for i, d in enumerate(test_dates):
            ref_elig = sym in sim.get_valid_universe(d, [sym])
            assert bool(fast_elig[i]) == ref_elig, f"Eligibility mismatch for {sym} on {d}: {fast_elig[i]} vs {ref_elig}"

    # 2. Exact FMSCalculator feature, Tradeable, and alive_pullback_v5 score parity (< 1e-12)
    panel_parts = []
    for sym, df in data_map.items():
        part = extract_symbol_panel_rows(
            sym,
            df,
            test_dates,
            fx_usdkrw=fx_usd,
            fx_jpykrw=fx_jpy,
            fx_hkdkrw=fx_hkd,
            require_universe_eligible=False,
        )
        panel_parts.append(part)
    panel = pd.concat(panel_parts, ignore_index=True)

    for d in test_dates:
        sub_map = {s: df[df.index <= d] for s, df in data_map.items()}
        ref = FMSCalculator.calculate_fms(
            sub_map, fx_usdkrw=fx_usd, fx_jpykrw=fx_jpy, fx_hkdkrw=fx_hkd
        )
        got = panel[panel["asof"] == d].set_index("ticker")
        assert set(got.index) == set(ref.index)

        got_prod_fms = score_production_fms_features(got)
        for sym in ref.index:
            assert bool(got.loc[sym, "tradeable"]) == bool(ref.loc[sym, "Tradeable"])
            assert str(got.loc[sym, "filter_status"]) == str(ref.loc[sym, "Filter_Status"])
            for col in PRODUCTION_FMS_COLUMNS:
                v_got = float(got.loc[sym, col])
                v_ref = float(ref.loc[sym, col])
                if np.isnan(v_got) and np.isnan(v_ref):
                    continue
                assert abs(v_got - v_ref) < 1e-12, f"Feature {col} mismatch on {d} {sym}: {v_got} vs {v_ref}"
            assert abs(float(got_prod_fms.loc[sym]) - float(ref.loc[sym, "FMS"])) < 1e-12


def test_legacy_sparse_v47_cross_sectional_parity():
    data_map, fx_usd, fx_jpy, fx_hkd = _synthetic_multimarket_world()
    dates = [pd.Timestamp("2020-11-27"), pd.Timestamp("2021-03-19")]
    parts = [
        extract_symbol_panel_rows(
            sym,
            df,
            dates,
            fx_usdkrw=fx_usd,
            fx_jpykrw=fx_jpy,
            fx_hkdkrw=fx_hkd,
            require_universe_eligible=False,
        )
        for sym, df in data_map.items()
    ]
    panel = pd.concat(parts, ignore_index=True)
    trad = panel[panel["tradeable"]].copy().reset_index(drop=True)

    scores = score_all_formulas(trad)
    assert set(scores.keys()) >= {
        "prod_alive_pullback_v5",
        "legacy_sparse_v47",
        "base_r3m_x_r2",
        "base_r4m_x_r2",
        "base_r6m_x_r2",
        "base_sharpe_3m",
        "base_sharpe_6m",
    }

    for d in dates:
        mask = trad["asof"] == d
        sub = trad.loc[mask].set_index("ticker")
        ref_legacy = score_legacy_sparse_fms_features(sub)
        got_legacy = pd.Series(scores["legacy_sparse_v47"].loc[mask].to_numpy(), index=sub.index)
        for sym in sub.index:
            assert abs(float(got_legacy.loc[sym]) - float(ref_legacy.loc[sym])) < 1e-12
