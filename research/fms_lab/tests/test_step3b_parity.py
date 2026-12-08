"""Step 3B parity: research panel features/scores vs ``src`` opt-in Step 2.5 formulas, and k freeze."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from research.fms_lab import DEFAULT_OUTPUT_DIR
from research.fms_lab.calibrate_step3b_k import CANDIDATES, CSV_NAME, JSON_NAME, OUTPUT_SUBDIR, fit_k
from research.fms_lab.step25_formulas import score_step25_formulas
from research.fms_lab.symbol_worker import extract_symbol_panel_rows
from research.fms_lab.tests.test_prod_and_legacy_parity import _synthetic_multimarket_world
from src.logic.analysis import FMSCalculator
from src.logic.fms_lab.formulas_step25 import STEP25_EXTRA_COLUMNS, STEP25_SCALE_K

TEST_DATES = [
    pd.Timestamp("2020-10-02"),
    pd.Timestamp("2020-11-27"),
    pd.Timestamp("2021-02-12"),
    pd.Timestamp("2021-03-19"),
    pd.Timestamp("2021-06-30"),
]


def test_src_step25_scores_and_features_match_research_panel():
    data_map, fx_usd, fx_jpy, fx_hkd = _synthetic_multimarket_world()
    panel = pd.concat(
        [
            extract_symbol_panel_rows(
                sym, df, TEST_DATES,
                fx_usdkrw=fx_usd, fx_jpykrw=fx_jpy, fx_hkdkrw=fx_hkd,
                require_universe_eligible=False,
            )
            for sym, df in data_map.items()
        ],
        ignore_index=True,
    )
    n_checked = 0
    for d in TEST_DATES:
        sub_map = {s: df[df.index <= d] for s, df in data_map.items()}
        got = panel[panel["asof"] == d].set_index("ticker")
        research_scores = score_step25_formulas(got, list(CANDIDATES))
        for rname, fid in CANDIDATES.items():
            ref = FMSCalculator.calculate_fms(
                sub_map, fx_usdkrw=fx_usd, fx_jpykrw=fx_jpy, fx_hkdkrw=fx_hkd, formula_id=fid
            )
            assert set(ref.index) == set(got.index)
            for sym in ref.index:
                for col in STEP25_EXTRA_COLUMNS:
                    v_ref, v_got = float(ref.loc[sym, col]), float(got.loc[sym, col])
                    if np.isnan(v_ref) and np.isnan(v_got):
                        continue
                    assert abs(v_ref - v_got) < 1e-10, (d, sym, col, v_ref, v_got)
                raw_r = float(research_scores[rname].loc[sym])
                assert abs(float(ref.loc[sym, "FMS_RAW"]) - raw_r) < 1e-10, (d, sym, fid)
                assert float(ref.loc[sym, "FMS"]) == pytest.approx(STEP25_SCALE_K[fid] * raw_r, abs=1e-9)
                n_checked += 1
    assert n_checked >= len(TEST_DATES) * 3 * 5


def test_fit_k_recovers_known_scale():
    rng = np.random.default_rng(11)
    prod = np.abs(rng.lognormal(0.0, 1.0, 50_000))
    shares = {c: float((prod >= c).mean()) for c in (1.5, 4.5, 7.5)}
    assert fit_k(prod / 2.5, shares) == pytest.approx(2.5, abs=0.002)


def test_src_constants_match_calibration_output():
    out = DEFAULT_OUTPUT_DIR / OUTPUT_SUBDIR
    jpath = out / JSON_NAME
    if not jpath.exists():
        pytest.skip("run `python -m research.fms_lab.calibrate_step3b_k` first")
    calib = json.loads(jpath.read_text(encoding="utf-8"))
    for fid, k in STEP25_SCALE_K.items():
        assert calib[fid] == pytest.approx(k, abs=5e-4), fid
    table = pd.read_csv(out / CSV_NAME)
    assert pd.Timestamp(table["asof_max"].iloc[0]) < pd.Timestamp("2023-01-01")
