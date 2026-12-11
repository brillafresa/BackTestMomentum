"""
Harness: cached FMS / universe replay == live engine (v1.21.0) — no network.

``build_fms_cache`` memoizes the live ``UniverseSimulator`` + ``calculate_fms_multi`` per
business day; ``CachedFmsProvider`` replays them. Held names that drop out of the cached
universe are scored live. The replayed Backtester must match the live Backtester exactly
(history, cash, holdings, fills, status events) for production and a Step 2.5 candidate.

How to run
----------
From repo root::

    python -m pytest tests/test_fms_cache_replay.py -q
"""

from __future__ import annotations

import pandas as pd
import pytest

from src.data.storage import StorageManager
from src.engine.backtester import Backtester
from src.engine.fms_cache import CachedFmsProvider, build_fms_cache, ensure_fms_cache_coverage
from src.logic.fms_features import PRODUCTION_FORMULA_ID
from src.logic.fms_lab.formulas_step25 import STEP25_M4
from tests.harness.step3b_world import BT_END, BT_START, build_trend_world

FIDS = (PRODUCTION_FORMULA_ID, STEP25_M4)


@pytest.fixture(scope="module")
def world_and_cache(tmp_path_factory):
    root = tmp_path_factory.mktemp("replay")
    world_dir = root / "world"
    storage, syms, fx = build_trend_world(world_dir)
    usd, jpy, hkd = fx
    cache_dir = root / "cache"
    manifest = build_fms_cache(
        data_dir=str(world_dir),
        master_list=syms,
        start=BT_START,
        end=BT_END,
        formula_ids=FIDS,
        out_dir=cache_dir,
        fx_usdkrw=usd,
        fx_jpykrw=jpy,
        fx_hkdkrw=hkd,
        n_workers=1,
        chunk_days=15,
    )
    return root, world_dir, syms, fx, cache_dir, manifest


def _run(world_dir, syms, fx, log_dir, fid, provider=None) -> Backtester:
    usd, jpy, hkd = fx
    bt = Backtester(
        BT_START,
        BT_END,
        storage=StorageManager(data_dir=str(world_dir)),
        fx_usdkrw=usd,
        fx_jpykrw=jpy,
        fx_hkdkrw=hkd,
        fms_formula_id=None if fid == PRODUCTION_FORMULA_ID else fid,
        fms_provider=provider,
        write_snapshots=False,
        write_state=False,
        log_dir=str(log_dir),
        strategy_preset="legacy_v125",
    )
    bt.set_master_list(syms)
    bt.run()
    return bt


def _history_view(bt: Backtester):
    return [
        (
            pd.Timestamp(r["date"]),
            r["cash"],
            r["equity"],
            r["positions"],
            tuple((h["ticker"], h["shares"], h["avg_price"], h["status"]) for h in r["holdings"]),
            tuple(sorted(e["ticker"] for e in r["events"]["new_buys"])),
            tuple(sorted(r["events"]["hard_stops"])),
        )
        for r in bt.history
    ]


def test_cache_manifest_and_resume(world_and_cache):
    _, world_dir, syms, fx, cache_dir, manifest = world_and_cache
    assert manifest["formula_ids"] == list(FIDS)
    assert manifest["n_dates"] == len(pd.bdate_range(BT_START, BT_END))
    usd, jpy, hkd = fx
    again = build_fms_cache(
        data_dir=str(world_dir),
        master_list=syms,
        start=BT_START,
        end=BT_END,
        formula_ids=FIDS,
        out_dir=cache_dir,
        fx_usdkrw=usd,
        fx_jpykrw=jpy,
        fx_hkdkrw=hkd,
        n_workers=1,
        chunk_days=15,
    )
    assert again["chunks_built"] == 0
    assert again["chunks_skipped"] == manifest["chunks_built"]


def test_provider_rejects_formula_mismatch(world_and_cache):
    root, world_dir, syms, fx, cache_dir, _ = world_and_cache
    provider = CachedFmsProvider(cache_dir, STEP25_M4)
    with pytest.raises(ValueError, match="formula"):
        _run(world_dir, syms, fx, root / "mismatch", PRODUCTION_FORMULA_ID, provider=provider)


def test_provider_auto_extends_missing_tail(world_and_cache):
    """Short cache + longer want_end → ensure builds the gap; no KeyError."""
    root, world_dir, syms, fx, cache_dir, _ = world_and_cache
    usd, jpy, hkd = fx
    short_end = BT_START + pd.Timedelta(days=20)
    # Rebuild a truncated view by ensuring only the short window into a fresh dir.
    short_dir = root / "cache_short"
    build_fms_cache(
        data_dir=str(world_dir),
        master_list=syms,
        start=BT_START,
        end=short_end,
        formula_ids=FIDS,
        out_dir=short_dir,
        fx_usdkrw=usd,
        fx_jpykrw=jpy,
        fx_hkdkrw=hkd,
        n_workers=1,
        chunk_days=10,
    )
    late = short_end + pd.Timedelta(days=14)
    # Normalize to a business day inside BT_END.
    late = pd.Timestamp(pd.bdate_range(late, periods=1)[0])
    assert late <= BT_END
    provider = CachedFmsProvider(
        short_dir,
        PRODUCTION_FORMULA_ID,
        start=BT_START,
        end=BT_END,
        data_dir=str(world_dir),
        master_list=syms,
        fx_usdkrw=usd,
        fx_jpykrw=jpy,
        fx_hkdkrw=hkd,
        n_workers=1,
        chunk_days=10,
    )
    assert provider.extend_builds >= 1
    uni = provider.universe(late)
    assert isinstance(uni, list)
    # Mid-run miss path: drop a date from memory then ask again.
    miss = late
    provider._dates.discard(miss.normalize())
    provider._universe.pop(miss.normalize(), None)
    provider._frames.pop(miss.normalize(), None)
    again = provider.universe(miss)
    assert isinstance(again, list)
    assert ensure_fms_cache_coverage(
        short_dir,
        data_dir=str(world_dir),
        master_list=syms,
        start=BT_START,
        end=BT_END,
        fx_usdkrw=usd,
        fx_jpykrw=jpy,
        fx_hkdkrw=hkd,
        n_workers=1,
    )["chunks_built"] == 0


@pytest.mark.parametrize("fid", FIDS)
def test_replay_matches_live_exactly(world_and_cache, fid):
    root, world_dir, syms, fx, cache_dir, _ = world_and_cache
    live = _run(world_dir, syms, fx, root / f"live_{fid}", fid)
    provider = CachedFmsProvider(cache_dir, fid)
    replay = _run(world_dir, syms, fx, root / f"replay_{fid}", fid, provider=provider)

    assert _history_view(replay) == _history_view(live)
    assert replay.fills == live.fills
    assert replay.status_events == live.status_events
    assert len(live.fills) > 4  # beyond the four seed buys
    if fid == STEP25_M4:
        # Exercise the live fallback for held names outside the cached universe.
        assert provider.fallback_calls > 0
