"""
Harness: ``src.main --fms-formula`` (v1.21.0).

- Default is the production ``alive_pullback_v5`` scorer and no Backtester override is passed.
- Step 2.5 ids are accepted and forwarded as ``fms_formula_id``.
- Unknown ids exit with code 2 (argparse).

How to run
----------
From repo root::

    python -m pytest tests/test_main_fms_formula_arg.py -q
"""

from __future__ import annotations

import pytest

from src.logic.fms_features import PRODUCTION_FORMULA_ID
from src.logic.fms_lab.formulas_step25 import STEP25_FORMULA_IDS
from src.main import backtester_kwargs_for, parse_run_args


def test_default_formula_is_production_and_no_override():
    args = parse_run_args(["--start-date", "2021-03-04"])
    assert args.fms_formula == PRODUCTION_FORMULA_ID
    assert backtester_kwargs_for(args) is None


@pytest.mark.parametrize("fid", STEP25_FORMULA_IDS)
def test_step25_formula_is_forwarded(fid):
    args = parse_run_args(["--start-date", "2021-03-04", "--fms-formula", fid])
    assert args.fms_formula == fid
    assert backtester_kwargs_for(args) == {"fms_formula_id": fid}


def test_unknown_formula_exits_2():
    with pytest.raises(SystemExit) as exc:
        parse_run_args(["--fms-formula", "M1_clean_blend_3m6m"])
    assert exc.value.code == 2
