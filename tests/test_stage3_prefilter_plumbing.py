"""
Harness: Stage 3 US prefilter superset cache + CachedFmsProvider extensions (no network).

Verifies:
1. ``check_us_prefilter_masks`` exact Pure vs Relaxed vs Production US filter rules.
2. ``build_stage3_superset_cache`` matches live ``FMSCalculator.calculate_fms_multi``
   (< 1e-8 on FMS & Vol20_Ann; exact Tradeable) across all 3 formulas.
3. ``CachedFmsProvider(universe_subdir="universe_relaxed", extra_columns=("Vol20_Ann",))``
   replays strictly the relaxed universe subset (plus held positions) from the Pure superset.
4. ``Backtester(fms_provider=..., entry_gate=EntryGateConfig(GATE_VOL_CAP, ...))`` works
   when ``extra_columns`` provides ``Vol20_Ann`` and raises ValueError when absent.

    python -m pytest tests/test_stage3_prefilter_plumbing.py -q
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from research.fms_lab.build_stage3_prefilter_cache import (
    STAGE3_EXTRA_COLUMNS,
    UNIVERSE_RELAXED_DIR,
    build_stage3_superset_cache,
    check_us_prefilter_masks,
    verify_cache_parity,
)
from src.data.storage import StorageManager
from src.engine.backtester import Backtester
from src.engine.fms_cache import CachedFmsProvider
from src.logic.entry_gate import GATE_TAIL, GATE_VOL_CAP, EntryGateConfig
from src.logic.fms_features import PRODUCTION_FORMULA_ID
from src.logic.fms_lab.formulas_step25 import STEP25_Q4
from tests.harness.step3b_world import BT_END, BT_START, build_trend_world


def _make_ohlcv(closes: list[float], vol: float = 500_000.0, start: str = "2023-01-02") -> pd.DataFrame:
    idx = pd.bdate_range(start, periods=len(closes))
    arr = np.array(closes, dtype=float)
    return pd.DataFrame(
        {
            "Open": arr,
            "High": arr * 1.01,
            "Low": arr * 0.99,
            "Close": arr,
            "Adj Close": arr,
            "Volume": np.full(len(arr), vol, dtype=float),
        },
        index=idx,
    )


def test_us_prefilter_masks_pure_vs_relaxed():
    # Construct 210 bars: first 140 bars at $100, then dip to $50, then rebound to $75.
    # At the last bar:
    # - Close = $75 >= $10, AvgVol63 = 500k >= 300k -> Pure = True
    # - 63d ago was $50 -> Perf_Q = +50% > 0; SMA50 ~ $65 -> Close >= SMA50 -> Relaxed = True
    # - 126d ago was $100 -> Perf_H = -25% < 0; SMA200 ~ $88 -> Close < SMA200 -> Prod = False
    closes = [100.0] * 140 + [50.0] * 35 + list(np.linspace(55.0, 75.0, 35))
    df = _make_ohlcv(closes, vol=500_000.0)
    day = df.index[-1]

    pure, relaxed = check_us_prefilter_masks("REBOUND", df, [day])
    assert bool(pure[0]) is True
    assert bool(relaxed[0]) is True

    # Falling US stock ($100 -> $40) still >= $10 & >= 300k vol:
    # Pure = True, Relaxed = False (Perf_Q < 0 and Close < SMA50).
    falling = _make_ohlcv(list(np.linspace(100.0, 40.0, 120)), vol=500_000.0)
    p2, r2 = check_us_prefilter_masks("FALLING", falling, [falling.index[-1]])
    assert bool(p2[0]) is True
    assert bool(r2[0]) is False

    # Low-price ($5) or low-volume (100k) fails both Pure and Relaxed.
    penny = _make_ohlcv([5.0] * 120, vol=500_000.0)
    p3, r3 = check_us_prefilter_masks("PENNY", penny, [penny.index[-1]])
    assert bool(p3[0]) is False and bool(r3[0]) is False

    illiquid = _make_ohlcv([50.0] * 120, vol=100_000.0)
    p4, r4 = check_us_prefilter_masks("ILLIQ", illiquid, [illiquid.index[-1]])
    assert bool(p4[0]) is False and bool(r4[0]) is False

    # Non-US (.KS) bypasses US numeric screens (only needs >= 63 bars).
    kr = _make_ohlcv([5.0] * 70, vol=1_000.0)
    p5, r5 = check_us_prefilter_masks("005930.KS", kr, [kr.index[-1]])
    assert bool(p5[0]) is True and bool(r5[0]) is True


def test_superset_cache_parity_and_entry_gate_replay(tmp_path):
    world_dir = tmp_path / "world"
    storage, syms, fx = build_trend_world(world_dir)
    usd, jpy, hkd = fx
    cache_dir = tmp_path / "cache_pure"

    manifest = build_stage3_superset_cache(
        data_dir=str(world_dir),
        master_list=syms,
        start=BT_START,
        end=BT_END,
        out_dir=cache_dir,
        fx_usdkrw=usd,
        fx_jpykrw=jpy,
        fx_hkdkrw=hkd,
        n_workers=1,
        chunk_days=15,
        batch_size=5,
    )
    assert manifest["status"] == "complete"
    assert manifest["extra_columns"] == list(STAGE3_EXTRA_COLUMNS)

    # Live parity check across all 3 formulas + Vol20_Ann + Tradeable
    bdays = pd.bdate_range(BT_START, BT_END)
    parity = verify_cache_parity(
        cache_dir,
        data_dir=str(world_dir),
        fx_usdkrw=usd,
        fx_jpykrw=jpy,
        fx_hkdkrw=hkd,
        sample_dates=[bdays[0], bdays[len(bdays) // 2], bdays[-1]],
        tol=1e-8,
    )
    assert parity["ok"] is True
    assert parity["checked_rows"] > 0

    # Relaxed universe must be a subset of Pure universe every day
    prov_pure = CachedFmsProvider(
        cache_dir,
        PRODUCTION_FORMULA_ID,
        start=BT_START,
        end=BT_END,
        extra_columns=STAGE3_EXTRA_COLUMNS,
        auto_build=False,
    )
    prov_rel = CachedFmsProvider(
        cache_dir,
        PRODUCTION_FORMULA_ID,
        start=BT_START,
        end=BT_END,
        universe_subdir=UNIVERSE_RELAXED_DIR,
        extra_columns=STAGE3_EXTRA_COLUMNS,
        auto_build=False,
    )
    for d in bdays[:10]:
        u_pure = set(prov_pure.universe(d))
        u_rel = set(prov_rel.universe(d))
        assert u_rel.issubset(u_pure)

    # EntryGate support: Vol20_Ann loaded -> GATE_VOL_CAP allowed, GATE_TAIL rejected
    assert prov_pure.supports_entry_gate(GATE_VOL_CAP) is True
    assert prov_pure.supports_entry_gate(GATE_TAIL) is False

    # Without extra_columns, GATE_VOL_CAP is rejected
    prov_plain = CachedFmsProvider(
        cache_dir,
        PRODUCTION_FORMULA_ID,
        start=BT_START,
        end=BT_END,
        auto_build=False,
    )
    assert prov_plain.supports_entry_gate(GATE_VOL_CAP) is False
    with pytest.raises(ValueError, match="entry gate"):
        Backtester(
            BT_START,
            BT_END,
            storage=StorageManager(data_dir=str(world_dir)),
            fx_usdkrw=usd,
            fx_jpykrw=jpy,
            fx_hkdkrw=hkd,
            entry_gate=EntryGateConfig(GATE_VOL_CAP, {"max_vol20": 0.45}),
            fms_provider=prov_plain,
            write_snapshots=False,
            write_state=False,
            log_dir=str(tmp_path / "logs_fail"),
            strategy_preset="legacy_v125",
        )

    # Full Backtester run with GATE_VOL_CAP + Relaxed + Q4 all succeed cleanly
    bt_gate = Backtester(
        BT_START,
        BT_END,
        storage=StorageManager(data_dir=str(world_dir)),
        fx_usdkrw=usd,
        fx_jpykrw=jpy,
        fx_hkdkrw=hkd,
        entry_gate=EntryGateConfig(GATE_VOL_CAP, {"max_vol20": 0.45}),
        fms_provider=prov_pure,
        write_snapshots=False,
        write_state=False,
        log_dir=str(tmp_path / "logs_gate"),
        strategy_preset="legacy_v125",
    )
    bt_gate.set_master_list(syms)
    bt_gate.run()
    assert len(bt_gate.history) == len(bdays)

    prov_q4 = CachedFmsProvider(
        cache_dir,
        STEP25_Q4,
        start=BT_START,
        end=BT_END,
        auto_build=False,
    )
    bt_q4 = Backtester(
        BT_START,
        BT_END,
        storage=StorageManager(data_dir=str(world_dir)),
        fx_usdkrw=usd,
        fx_jpykrw=jpy,
        fx_hkdkrw=hkd,
        fms_formula_id=STEP25_Q4,
        fms_provider=prov_q4,
        write_snapshots=False,
        write_state=False,
        log_dir=str(tmp_path / "logs_q4"),
        strategy_preset="legacy_v125",
    )
    bt_q4.set_master_list(syms)
    bt_q4.run()
    assert len(bt_q4.history) == len(bdays)


def test_subset_universe_skips_fallback_for_unscored_in_universe_ticker(tmp_path, monkeypatch):
    """In-universe tickers omitted during superset cache build (e.g. non-positive Adj Close)
    must not be re-sent to live FMSCalculator when replaying a subset universe_subdir."""
    from src.engine.fms_cache import CHUNKS_DIR, MANIFEST_NAME, UNIVERSE_DIR
    import json

    cache_dir = tmp_path / "mini_cache"
    for sub in (CHUNKS_DIR, UNIVERSE_DIR, "universe_prod", PRODUCTION_FORMULA_ID):
        (cache_dir / sub).mkdir(parents=True, exist_ok=True)

    day = pd.Timestamp("2026-04-29")
    (cache_dir / MANIFEST_NAME).write_text(
        json.dumps({"start": "2026-04-29", "end": "2026-04-29", "formula_ids": [PRODUCTION_FORMULA_ID]}),
        encoding="utf-8",
    )
    (cache_dir / CHUNKS_DIR / "chunk_20260429_20260429.json").write_text(
        json.dumps({"dates": ["2026-04-29"]}), encoding="utf-8"
    )
    pd.DataFrame({"date": [day, day], "ticker": ["GOOD", "BAD_IN_UNI"]}).to_parquet(
        cache_dir / "universe_prod" / "chunk_20260429_20260429.parquet", index=False
    )
    pd.DataFrame(
        {
            "date": [day],
            "ticker": ["GOOD"],
            "FMS": [10.0],
            "FMS_RAW": [10.0],
            "Tradeable": [True],
            "Filter_Status": ["PASS"],
        }
    ).to_parquet(
        cache_dir / PRODUCTION_FORMULA_ID / "chunk_20260429_20260429.parquet", index=False
    )

    prov = CachedFmsProvider(
        cache_dir,
        PRODUCTION_FORMULA_ID,
        start=day,
        end=day,
        universe_subdir="universe_prod",
        auto_build=False,
    )

    called_with = []

    def _spy_calc(data_map, **kwargs):
        called_with.append(sorted(data_map.keys()))
        return pd.DataFrame(
            {"FMS": [5.0], "FMS_RAW": [5.0], "Tradeable": [True], "Filter_Status": ["PASS"]},
            index=list(data_map.keys())[:1],
        )

    monkeypatch.setattr("src.engine.fms_cache.FMSCalculator.calculate_fms", _spy_calc)

    dummy_df = _make_ohlcv([10.0] * 10)
    # 1) BAD_IN_UNI is in universe_prod but absent from scored frame -> NO fallback
    res = prov.fms_frame(day, {"GOOD": dummy_df, "BAD_IN_UNI": dummy_df})
    assert list(res.index) == ["GOOD"]
    assert prov.fallback_calls == 0
    assert called_with == []

    # 2) HELD_OUTSIDE is NOT in universe_prod and NOT in cache -> fallback triggers only for HELD_OUTSIDE
    res2 = prov.fms_frame(
        day, {"GOOD": dummy_df, "BAD_IN_UNI": dummy_df, "HELD_OUTSIDE": dummy_df}
    )
    assert set(res2.index) == {"GOOD", "HELD_OUTSIDE"}
    assert prov.fallback_calls == 1
    assert called_with == [["HELD_OUTSIDE"]]

