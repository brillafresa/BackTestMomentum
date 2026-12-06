"""
Harness: Momentum leveraged / inverse ETF policy (v1.17.0, sync from Momentum 228710f = v5.2.1).

Covers
------
- 57 historical US L&I tickers are curated; CHAU / CWEB / SJB (v5.2.1) are curated.
- BackTest-observed US L&I purchases are blocked; ordinary-stock false positives pass.
- KRX TrackingLabel, Korean name keywords, HKEX code ranges, denylist (fail-open).
- SymbolLoader drops L&I rows from the master list (injected labels / denylist).
- UniverseSimulator uses the policy (no legacy heuristic) and memoizes per ticker.

Isolation: no network, no DataFetcher. Mock parquet from ``tests/harness``.

How to run
----------
From repo root::

    python -m pytest tests/test_leveraged_inverse_policy.py -q
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from src.data.loader import SymbolLoader
from src.data.policy_snapshot import (
    KRX_TRACKING_SNAPSHOT_PATH,
    load_krx_tracking_labels,
    load_us_leveraged_inverse_denylist,
)
from src.logic import universe as universe_mod
from src.logic.universe import UniverseSimulator
from src.logic.universe_policy import (
    CURATED_US_LEVERAGED_INVERSE,
    filter_leveraged_or_inverse,
    is_leveraged_or_inverse_etf,
)
from tests.harness import mock_master_list, mock_storage

REPO_ROOT = Path(__file__).resolve().parents[1]

# User-supplied list of 57 historical US L&I tickers (must all be curated).
REQUIRED_US_LI_57 = (
    "GUSH DRIP TZA TNA SRTY URTY LABD LABU DXD DDM UVXY SVXY BOIL KOLD YANG YINN "
    "ERX ERY FAS FAZ TECL TECS FNGU FNGD WEBL WEBS NAIL DPST JNUG JDST NUGT DUST "
    "SCO UCO AGQ ZSL TMF TMV TBT QID QLD SDS SSO SH PSQ DOG RWM DIG DUG USD SSG "
    "ROM DRN TVIX XIV UGAZ DGAZ"
).split()

# v5.2.1 additions (Momentum commit 228710f).
V521_ADDITIONS = ("CHAU", "CWEB", "SJB")

# US L&I tickers that BackTest actually bought in past runs (v1.16.x audit).
OBSERVED_US_LI_BOUGHT = (
    "AGQ DIG DRN DXD ERX FAS GDXU GUSH JNUG KOLD LABD NAIL NUGT PSQ QID QLD RETL "
    "ROM SRTY SVIX TBF TBT TECL TWM TZA UCO USD"
).split()

# Ordinary stocks that the legacy substring heuristic wrongly excluded.
ORDINARY_FALSE_POSITIVES = ("INVH", "LEVI", "GPRO", "PROK", "FLEX", "IMAX")

# Korean alphanumeric listings that must not be mistaken for L&I by code shape.
KR_ALPHANUMERIC_ORDINARY = ("0112X0.KS", "0102X0.KS")


def test_required_57_us_li_tickers_are_curated():
    assert len(REQUIRED_US_LI_57) == 57
    missing = sorted(set(REQUIRED_US_LI_57) - CURATED_US_LEVERAGED_INVERSE)
    assert missing == [], f"missing from curated list: {missing}"


@pytest.mark.parametrize("ticker", V521_ADDITIONS)
def test_v521_additions_are_curated(ticker):
    assert ticker in CURATED_US_LEVERAGED_INVERSE


@pytest.mark.parametrize("ticker", list(OBSERVED_US_LI_BOUGHT) + list(V521_ADDITIONS) + ["TQQQ"])
def test_us_li_blocked_by_curated_list(ticker):
    assert is_leveraged_or_inverse_etf(ticker, "") is True


@pytest.mark.parametrize("ticker", ORDINARY_FALSE_POSITIVES + KR_ALPHANUMERIC_ORDINARY)
def test_ordinary_names_not_flagged(ticker):
    assert is_leveraged_or_inverse_etf(ticker, "") is False


def test_krx_tracking_label_blocks_114800():
    labels = load_krx_tracking_labels(str(REPO_ROOT / KRX_TRACKING_SNAPSHOT_PATH))
    assert labels.get("114800.KS") == "1X 인버스"
    assert is_leveraged_or_inverse_etf("114800.KS", "", tracking_label=labels["114800.KS"]) is True


def test_krx_plain_label_not_flagged():
    labels = load_krx_tracking_labels(str(REPO_ROOT / KRX_TRACKING_SNAPSHOT_PATH))
    assert labels.get("005930.KS", "일반") == "일반"
    assert is_leveraged_or_inverse_etf("005930.KS", "삼성전자", tracking_label="일반") is False


@pytest.mark.parametrize("name", ["KODEX 레버리지", "KODEX 인버스", "KODEX 곱버스", "TIGER 숏"])
def test_korean_keyword_names_blocked(name):
    assert is_leveraged_or_inverse_etf("000000.KS", name) is True


def test_hkex_reserved_code_range_blocked_and_regular_code_passes():
    assert is_leveraged_or_inverse_etf("7300.HK", "") is True
    assert is_leveraged_or_inverse_etf("0700.HK", "") is False


def test_denylist_missing_file_fails_open(tmp_path):
    assert load_us_leveraged_inverse_denylist(str(tmp_path / "absent.csv")) == frozenset()


def test_denylist_injected_ticker_blocked(tmp_path):
    path = tmp_path / "us_leveraged_inverse_etfs.csv"
    path.write_text("Symbol\nZZZL\n", encoding="utf-8")
    deny = load_us_leveraged_inverse_denylist(str(path))
    assert "ZZZL" in deny
    assert is_leveraged_or_inverse_etf("ZZZL", "", denylist=deny) is True


def test_filter_drops_li_rows_and_keeps_order():
    df = pd.DataFrame(
        {
            "Symbol": ["AAPL", "TECL", "114800.KS", "005930.KS"],
            "Name": ["Apple", "", "KODEX 인버스", "삼성전자"],
        }
    )
    labels = load_krx_tracking_labels(str(REPO_ROOT / KRX_TRACKING_SNAPSHOT_PATH))
    kept, excluded = filter_leveraged_or_inverse(df, tracking_labels=labels)
    assert list(kept["Symbol"]) == ["AAPL", "005930.KS"]
    assert sorted(excluded) == ["114800.KS", "TECL"]


def _write_universe(base: Path) -> None:
    (base / "universe").mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"Symbol": ["TECL", "AAPL"]}).to_csv(
        base / "universe" / "screened_universe.csv", index=False
    )
    pd.DataFrame(
        {"Symbol": ["114800.KS", "005930.KS"], "Name": ["KODEX 인버스", "삼성전자"]}
    ).to_csv(base / "universe" / "korean_universe.csv", index=False)
    pd.DataFrame({"Symbol": ["7300.HK", "0700.HK"], "Name": ["X", "Tencent"]}).to_csv(
        base / "universe" / "hongkong_universe.csv", index=False
    )


def test_symbol_loader_master_list_excludes_li(tmp_path):
    _write_universe(tmp_path)
    loader = SymbolLoader(base_path=str(tmp_path), tracking_labels={}, denylist=frozenset())
    master = loader.get_master_list()
    assert master == sorted(["0700.HK", "005930.KS", "AAPL"])
    assert sorted(loader.excluded) == ["114800.KS", "7300.HK", "TECL"]


def test_universe_simulator_has_no_legacy_heuristic_for_ordinary_names():
    sim = UniverseSimulator(mock_storage(), tracking_labels={}, denylist=frozenset())
    assert sim.is_leveraged_or_inverse("INVH") is False
    assert sim.is_leveraged_or_inverse("LEVI") is False
    assert sim.is_leveraged_or_inverse("TQQQ") is True


def test_universe_simulator_policy_called_once_per_ticker(monkeypatch):
    calls: list = []
    real = universe_mod.is_leveraged_or_inverse_etf

    def spy(ticker, name="", **kwargs):
        calls.append(ticker)
        return real(ticker, name, **kwargs)

    monkeypatch.setattr(universe_mod, "is_leveraged_or_inverse_etf", spy)
    sim = UniverseSimulator(mock_storage(), tracking_labels={}, denylist=frozenset())
    for _ in range(3):
        sim.is_leveraged_or_inverse("MOCKA")
    assert calls.count("MOCKA") == 1


def test_mock_master_valid_universe_excludes_tqqq():
    sim = UniverseSimulator(mock_storage(), tracking_labels={}, denylist=frozenset())
    sample = mock_storage().load_data("MOCKA")
    date = pd.Timestamp(sample.index[-1])
    valid = sim.get_valid_universe(date, mock_master_list())
    assert "TQQQ" not in valid
