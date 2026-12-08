"""End-to-end isolated test of symbol discovery (delisted + L&I filter) and panel build."""

from __future__ import annotations

import numpy as np
import pandas as pd

from research.fms_lab.build_panel import (
    build_research_panel,
    discover_non_li_symbols,
)


def _write_mock_parquet(path, dates: pd.DatetimeIndex, start_px: float, drift: float = 0.002):
    rng = np.random.default_rng(abs(hash(str(path))) % (2**31))
    close = start_px * np.exp(np.cumsum(rng.normal(drift, 0.012, len(dates))))
    df = pd.DataFrame(
        {
            "Open": close * 0.999,
            "High": close * 1.01,
            "Low": close * 0.99,
            "Close": close,
            "Adj Close": close,
            "Volume": np.full(len(dates), 600_000.0),
        },
        index=dates,
    )
    df.to_parquet(path)


def test_discover_non_li_includes_delisted_parquets_and_excludes_li(tmp_path):
    data_dir = tmp_path / "data"
    uni_dir = tmp_path / "universe"
    pol_dir = tmp_path / "policy_data"
    data_dir.mkdir()
    uni_dir.mkdir()
    pol_dir.mkdir()

    dates_full = pd.bdate_range("2017-01-02", "2023-12-29")
    dates_delist = pd.bdate_range("2017-01-02", "2020-08-14")

    # 1. Active US stock in universe CSV
    _write_mock_parquet(data_dir / "AAPL.parquet", dates_full, 40.0)
    # 2. Delisted US stock ONLY in data/ (not in universe CSV!)
    _write_mock_parquet(data_dir / "DELIST_CO.parquet", dates_delist, 35.0)
    # 3. Leveraged US ETF (TQQQ - curated L&I) in data/
    _write_mock_parquet(data_dir / "TQQQ.parquet", dates_full, 25.0)
    # 4. Inverse KR ETF in data/ flagged via krx_etf_tracking_multiple.csv
    _write_mock_parquet(data_dir / "114800.KS.parquet", dates_full, 7000.0)
    # 5. Active KR stock + VOO benchmark
    _write_mock_parquet(data_dir / "005930.KS.parquet", dates_full, 50000.0)
    _write_mock_parquet(data_dir / "VOO.parquet", dates_full, 250.0, drift=0.0005)

    pd.DataFrame({"Symbol": ["AAPL", "TQQQ", "VOO"], "Name": ["Apple", "ProShares UltraPro QQQ", "Vanguard S&P 500"]}).to_csv(
        uni_dir / "screened_universe.csv", index=False
    )
    pd.DataFrame({"Symbol": ["005930.KS"], "Name": ["Samsung Electronics"]}).to_csv(
        uni_dir / "korean_universe.csv", index=False
    )
    pd.DataFrame({"Symbol": [], "Name": []}).to_csv(
        uni_dir / "hongkong_universe.csv", index=False
    )
    pd.DataFrame({"Symbol": ["114800.KS"], "Name": ["KODEX 인버스"], "TrackingLabel": ["인버스"]}).to_csv(
        pol_dir / "krx_etf_tracking_multiple.csv", index=False
    )
    pd.DataFrame({"Symbol": ["TQQQ"]}).to_csv(
        pol_dir / "us_leveraged_inverse_etfs.csv", index=False
    )

    symbols, meta = discover_non_li_symbols(data_dir=data_dir, repo_root=tmp_path)
    assert "AAPL" in symbols
    assert "DELIST_CO" in symbols  # Delisted parquet preserved!
    assert "005930.KS" in symbols
    assert "TQQQ" not in symbols  # US L&I excluded!
    assert "114800.KS" not in symbols  # KR L&I excluded!
    assert meta["excluded_li_count"] == 2
    assert meta["delisted_or_extra_count"] >= 1

    # Also build mini panel end-to-end offline using injected FX cache
    fx_path = tmp_path / "fx_cache.parquet"
    pd.DataFrame(
        {"usdkrw": 1200.0, "jpykrw": 10.0, "hkdkrw": 150.0}, index=dates_full
    ).to_parquet(fx_path)

    out_panel = tmp_path / "logs" / "fms_lab" / "research_panel.parquet"
    written = build_research_panel(
        data_dir=data_dir,
        repo_root=tmp_path,
        output_path=out_panel,
        fx_cache_path=fx_path,
        allow_fx_fetch=False,
        workers=1,
    )
    assert written == out_panel and out_panel.exists()
    df_panel = pd.read_parquet(out_panel)
    assert "DELIST_CO" in set(df_panel["ticker"].unique())
    assert "TQQQ" not in set(df_panel["ticker"].unique())
    assert "114800.KS" not in set(df_panel["ticker"].unique())
