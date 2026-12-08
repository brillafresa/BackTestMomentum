"""
Harness: ``FMSCalculator.calculate_fms_multi`` (v1.21.0) — no network.

- One feature pass, several formulas: each frame equals ``calculate_fms(formula_id=fid)`` exactly.
- Per-ticker independence: scoring a single ticker gives the same row as scoring it inside
  the full multi-market panel (the cached-replay fallback for held names relies on this).

How to run
----------
From repo root::

    python -m pytest tests/test_calculate_fms_multi.py -q
"""

from __future__ import annotations

import pandas as pd
import pytest

from src.logic.analysis import FMSCalculator
from src.logic.fms_features import PRODUCTION_FORMULA_ID
from src.logic.fms_lab.formulas_step25 import STEP25_FORMULA_IDS
from tests.harness.step3b_world import build_trend_world

ALL_FIDS = (PRODUCTION_FORMULA_ID, *STEP25_FORMULA_IDS)
ASOFS = ("2024-03-15", "2024-06-06", "2024-06-14", "2024-07-31")


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    return build_trend_world(tmp_path_factory.mktemp("world"))


def _map(storage, syms, asof):
    ts = pd.Timestamp(asof)
    return {s: storage.load_data(s)[lambda d: d.index <= ts] for s in syms}


@pytest.mark.parametrize("asof", ASOFS)
def test_multi_equals_single_formula_calls(world, asof):
    storage, syms, (usd, jpy, hkd) = world
    fx = {"fx_usdkrw": usd, "fx_jpykrw": jpy, "fx_hkdkrw": hkd}
    dm = _map(storage, syms, asof)
    multi = FMSCalculator.calculate_fms_multi(dm, formula_ids=ALL_FIDS, **fx)
    assert list(multi) == list(ALL_FIDS)
    for fid in ALL_FIDS:
        single = FMSCalculator.calculate_fms(dm, formula_id=fid, **fx)
        pd.testing.assert_frame_equal(multi[fid], single, check_exact=True)


@pytest.mark.parametrize("asof", ASOFS)
def test_single_ticker_rows_match_full_panel(world, asof):
    storage, syms, (usd, jpy, hkd) = world
    fx = {"fx_usdkrw": usd, "fx_jpykrw": jpy, "fx_hkdkrw": hkd}
    dm = _map(storage, syms, asof)
    full = FMSCalculator.calculate_fms_multi(dm, formula_ids=ALL_FIDS, **fx)
    for sym in syms:
        alone = FMSCalculator.calculate_fms_multi({sym: dm[sym]}, formula_ids=ALL_FIDS, **fx)
        for fid in ALL_FIDS:
            a = alone[fid]
            f = full[fid]
            assert (sym in a.index) == (sym in f.index), (fid, sym)
            if sym not in f.index:
                continue
            assert a.loc[sym, "FMS"] == f.loc[sym, "FMS"], (fid, sym)
            assert bool(a.loc[sym, "Tradeable"]) == bool(f.loc[sym, "Tradeable"])
            assert a.loc[sym, "Filter_Status"] == f.loc[sym, "Filter_Status"]
