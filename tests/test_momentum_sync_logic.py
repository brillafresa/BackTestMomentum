"""
Harness: ``scripts/check_momentum_sync.py`` comparison logic (v1.20.0).

Purpose
-------
Verify the two-section sync checker without a Momentum checkout:

- ``[Policy & Universe Sync]``: Momentum HEAD policy files must equal the
  pinned copies (``policy_head_drift``; CSVs compared after CRLF -> LF).
- ``[FMS Logic Sync]``: static score-contract comparison
  (``compare_fms_sources``). Constants and the scorer closure must match;
  BackTest lab-only additions are append-only; the ``harmonize_calendar``
  coverage policy is reported as a known intentional difference.

The checker no longer reads Momentum ``config.FMS_ACTION_CUT_*`` (removed in
Momentum v5.3.0).

How to run
----------
From repo root (synthetic sources only; no git / network)::

    python -m pytest tests/test_momentum_sync_logic.py -q
"""

from __future__ import annotations

from pathlib import Path

from scripts import check_momentum_sync as sync

M_FEATURES = '''
from typing import Dict

PRODUCTION_FORMULA_ID = "f1"
PRODUCTION_SESSION_ID = "s1"
PRODUCTION_SNAPSHOT_ID = "n1"
PRODUCTION_ALIVE_PULLBACK_PARAMS: Dict[str, float] = {"a": 1.0, "b": 2.0}
PRODUCTION_FMS_COLUMNS = ("SEG_A", "SEG_B")
UI_ONLY_ORDER = ("SEG_B", "SEG_A")


def _helper(x):
    return x * 2


def score_alive_pullback_from_params(features, params):
    """Momentum docstring."""
    return _helper(features["SEG_A"]) * params["a"] + params["b"]


def _seg(series):
    return series.sum()


def _symbol_features(series, *, window_days):
    out = {}
    out["SEG_A"] = _seg(series)
    return out


def build_symbol_feature_frame(prices, *, window_days=63):
    return {c: _symbol_features(prices[c], window_days=window_days) for c in prices}


def build_panel_feature_frame(prices, *, symbols=None):
    out = build_symbol_feature_frame(prices)
    out["SEG_B"] = 1.0
    return out


def score_production_fms_features(features, *, reference_features=None):
    del reference_features
    score = score_alive_pullback_from_params(features, PRODUCTION_ALIVE_PULLBACK_PARAMS)
    return score.rename("FMS")


FEATURE_DIRECTION = {"SEG_A": 1, "SEG_B": 1}


def ui_only_columns(frame):
    return list(frame)
'''

BT_FEATURES_LAB = '''
from typing import Dict, Mapping, Optional

PRODUCTION_FORMULA_ID = "f1"
PRODUCTION_SESSION_ID = "s1"
PRODUCTION_SNAPSHOT_ID = "n1"
PRODUCTION_ALIVE_PULLBACK_PARAMS: Dict[str, float] = {"a": 1.0, "b": 2.0}
PRODUCTION_FMS_COLUMNS = ("SEG_A", "SEG_B")


def _helper(x):
    return x * 2


def score_alive_pullback_from_params(features, params):
    """BackTest docstring may differ."""
    return _helper(features["SEG_A"]) * params["a"] + params["b"]


def _seg(series):
    return series.sum()


def _symbol_features(series, *, window_days):
    out = {}
    out["SEG_A"] = _seg(series)
    # lab-only feature (ignored by the production scorer)
    out["LAB_X"] = 0.0
    return out


def build_symbol_feature_frame(prices, *, window_days=63):
    return {c: _symbol_features(prices[c], window_days=window_days) for c in prices}


def build_panel_feature_frame(prices, *, symbols=None):
    out = build_symbol_feature_frame(prices)
    out["SEG_B"] = 1.0
    out["LAB_CHOP"] = 2.0
    return out


def score_production_fms_features(
    features, *, reference_features=None, params: Optional[Mapping[str, float]] = None
):
    del reference_features
    use_params = PRODUCTION_ALIVE_PULLBACK_PARAMS if params is None else params
    score = score_alive_pullback_from_params(features, use_params)
    return score.rename("FMS")


FEATURE_DIRECTION = {"SEG_A": 1, "SEG_B": 1, "LAB_X": -1, "LAB_CHOP": -1}
'''

M_IND = '''
def ema(s, span):
    return s.ewm(span=span, adjust=False).mean()


def _native_span_coverage(df):
    return df.notna().mean()


def harmonize_calendar(df, coverage=0.9):
    keep = _native_span_coverage(df) >= coverage
    return df.loc[:, keep].ffill()
'''

BT_IND = '''
def ema(s, span):
    return s.ewm(span=span, adjust=False).mean()


def harmonize_calendar(df, coverage=None):
    df = df.dropna(axis=1, how="all")
    return df.ffill()


def ytd_return(s):
    return s.iloc[-1] / s.iloc[0] - 1
'''


def _compare(m_feat=M_FEATURES, bt_feat=M_FEATURES, m_ind=M_IND, bt_ind=M_IND):
    return sync.compare_fms_sources(m_feat, bt_feat, m_ind, bt_ind)


# --- FMS Logic Sync ---


def test_identical_sources_in_sync() -> None:
    report = _compare()
    assert report.in_sync, report.diverged
    assert report.verdict == "IN SYNC"
    assert not report.info


def test_backtest_lab_additions_are_in_sync() -> None:
    report = _compare(bt_feat=BT_FEATURES_LAB, bt_ind=BT_IND)
    assert report.in_sync, report.diverged
    assert report.verdict == "IN SYNC"


def test_params_change_diverges() -> None:
    changed = BT_FEATURES_LAB.replace('{"a": 1.0, "b": 2.0}', '{"a": 1.5, "b": 2.0}')
    report = _compare(bt_feat=changed)
    assert not report.in_sync
    assert report.verdict == "DIVERGED (experimental)"
    assert any("PRODUCTION_ALIVE_PULLBACK_PARAMS" in d for d in report.diverged)


def test_identity_constant_change_diverges() -> None:
    changed = BT_FEATURES_LAB.replace('PRODUCTION_FORMULA_ID = "f1"', 'PRODUCTION_FORMULA_ID = "f2"')
    report = _compare(bt_feat=changed)
    assert any("PRODUCTION_FORMULA_ID" in d for d in report.diverged)


def test_scorer_formula_change_diverges() -> None:
    changed = BT_FEATURES_LAB.replace('* params["a"] + params["b"]', '* params["a"] - params["b"]')
    report = _compare(bt_feat=changed)
    assert any("score_alive_pullback_from_params" in d for d in report.diverged)


def test_scorer_closure_helper_change_diverges() -> None:
    changed = BT_FEATURES_LAB.replace("return x * 2", "return x * 3")
    report = _compare(bt_feat=changed)
    assert any("_helper" in d for d in report.diverged)


def test_feature_helper_change_diverges() -> None:
    changed = BT_FEATURES_LAB.replace("return series.sum()", "return series.mean()")
    report = _compare(bt_feat=changed)
    assert any("_seg" in d for d in report.diverged)


def test_modified_production_feature_statement_diverges() -> None:
    changed = BT_FEATURES_LAB.replace('out["SEG_A"] = _seg(series)', 'out["SEG_A"] = _seg(series) * 2')
    report = _compare(bt_feat=changed)
    assert any("_symbol_features" in d for d in report.diverged)


def test_modified_panel_statement_diverges() -> None:
    changed = BT_FEATURES_LAB.replace('out["SEG_B"] = 1.0', 'out["SEG_B"] = 0.5')
    report = _compare(bt_feat=changed)
    assert any("build_panel_feature_frame" in d for d in report.diverged)


def test_feature_direction_must_be_superset() -> None:
    changed = BT_FEATURES_LAB.replace('"SEG_B": 1, "LAB_X"', '"SEG_B": -1, "LAB_X"')
    report = _compare(bt_feat=changed)
    assert any("FEATURE_DIRECTION" in d for d in report.diverged)


def test_missing_closure_function_diverges() -> None:
    removed = BT_FEATURES_LAB.replace("def _helper(x):\n    return x * 2\n", "")
    report = _compare(bt_feat=removed)
    assert any("_helper" in d for d in report.diverged)


def test_production_default_path_must_use_production_params() -> None:
    changed = BT_FEATURES_LAB.replace(
        "use_params = PRODUCTION_ALIVE_PULLBACK_PARAMS if params is None else params",
        "use_params = params",
    )
    report = _compare(bt_feat=changed)
    assert any("score_production_fms_features" in d for d in report.diverged)


def test_harmonize_calendar_difference_is_info_only() -> None:
    report = _compare(bt_ind=BT_IND)
    assert report.in_sync, report.diverged
    assert any("known intentional difference (v1.13.16)" in i for i in report.info)


def test_other_indicator_change_diverges() -> None:
    changed = BT_IND.replace("adjust=False", "adjust=True")
    report = _compare(bt_ind=changed)
    assert any("ema" in d for d in report.diverged)


def test_momentum_only_indicator_outside_harmonize_diverges() -> None:
    m_ind = M_IND + "\n\ndef new_indicator(s):\n    return s.diff()\n"
    report = _compare(m_ind=m_ind, bt_ind=BT_IND)
    assert any("new_indicator" in d for d in report.diverged)


def test_unparseable_source_diverges_without_raising() -> None:
    report = _compare(bt_feat="def broken(:\n")
    assert not report.in_sync


# --- Policy & Universe Sync ---


def test_policy_head_identical_no_drift() -> None:
    pinned = {"src/logic/universe_policy.py": b"X = 1\n", "universe/k.csv": b"a,b\n1,2\n"}
    assert sync.policy_head_drift(pinned, dict(pinned), "HEAD") == []


def test_policy_head_csv_line_endings_ignored() -> None:
    pinned = {"universe/k.csv": b"a,b\n1,2\n"}
    head = {"universe/k.csv": b"a,b\r\n1,2\r\n"}
    assert sync.policy_head_drift(pinned, head, "HEAD") == []


def test_policy_head_change_is_mismatch() -> None:
    pinned = {"src/logic/universe_policy.py": b"X = 1\n"}
    head = {"src/logic/universe_policy.py": b"X = 2\n"}
    problems = sync.policy_head_drift(pinned, head, "HEAD")
    assert len(problems) == 1
    assert "src/logic/universe_policy.py" in problems[0]


def test_policy_head_missing_file_is_mismatch() -> None:
    pinned = {"universe/k.csv": b"a\n"}
    problems = sync.policy_head_drift(pinned, {"universe/k.csv": None}, "HEAD")
    assert len(problems) == 1


def test_py_line_endings_are_not_normalised() -> None:
    pinned = {"src/logic/universe_policy.py": b"X = 1\n"}
    head = {"src/logic/universe_policy.py": b"X = 1\r\n"}
    assert sync.policy_head_drift(pinned, head, "HEAD")


# --- removed comparisons / CLI ---


def test_checker_no_longer_reads_fms_action_cut_or_strategy() -> None:
    src = Path(sync.__file__).read_text(encoding="utf-8")
    assert "FMS_ACTION_CUT" not in src
    assert "StrategyEngine" not in src


def test_missing_momentum_repo_exits_2(tmp_path: Path) -> None:
    assert sync.main(["--momentum", str(tmp_path / "nope")]) == 2
