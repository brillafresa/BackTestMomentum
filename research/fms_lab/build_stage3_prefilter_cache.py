"""Stage 3: symbol-parallel superset FMS cache builder (US prefilter removed / relaxed).

Builds ``logs/fms_lab/stage3_prefilter/cache_pure/`` from local OHLCV Parquet files in
``data/`` (zero network I/O) using ``workers=4`` per-symbol pure-NumPy extraction
(reusing ``research.fms_lab.symbol_worker`` helpers for < 1e-10 live parity).

A single build emits:
- ``universe/``: ``NoPrefilter_Pure`` (US drops Perf_Q, Perf_H, SMA50, SMA200, MIN_BARS_US=200;
  keeps Close >= $10, AvgVol63 >= 300k, bars >= 63, L&I exclusion; KR/HK/JP unchanged).
- ``universe_relaxed/``: ``NoPrefilter_Relaxed`` (subset of Pure; drops only SMA200, Perf_H,
  MIN_BARS_US=200; keeps Perf_Q > 0 and Close >= SMA50).
- Formula chunks for ``alive_pullback_v5``, ``step25_q4_mid_support``, and
  ``step25_m4_r3m_r4m_bridge`` with ``Vol20_Ann`` included for ``GATE_VOL_CAP`` replay.

    python -m research.fms_lab.build_stage3_prefilter_cache --workers 4
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import shutil
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from research.fms_lab.build_step3b_cache import FULL_START, resolve_end
from research.fms_lab.profile_step3b import load_master_list
from research.fms_lab.symbol_worker import (
    _FIVE_DAYS_NS,
    _compute_features_from_bday_prefix,
    _prepare_bday_krw,
    _repair_zero_hl,
    _select_region_fx,
)
from src.data.fx_loader import load_fx_for_fms
from src.data.storage import StorageManager
from src.engine.fms_cache import (
    CHUNKS_DIR,
    MANIFEST_NAME,
    UNIVERSE_DIR,
    _chunk_id,
    _master_list_sha,
    _safe_dir,
)
from src.logic.analysis import FMSCalculator
from src.logic.fms_features import PRODUCTION_FORMULA_ID, score_production_fms_features
from src.logic.fms_lab.formulas_step25 import (
    STEP25_M4,
    STEP25_Q4,
    STEP25_SCALE_K,
    score_step25_raw,
)
from src.logic.universe import MIN_BARS_BYPASS_MARKETS, UniverseSimulator

logger = logging.getLogger(__name__)

STAGE3_OUT_DIR = Path("logs/fms_lab/stage3_prefilter")
STAGE3_CACHE_DIR = STAGE3_OUT_DIR / "cache_pure"
UNIVERSE_RELAXED_DIR = "universe_relaxed"
UNIVERSE_PROD_DIR = "universe_prod"
STAGE3_FORMULAS: Tuple[str, ...] = (
    PRODUCTION_FORMULA_ID,
    STEP25_Q4,
    STEP25_M4,
)
STAGE3_EXTRA_COLUMNS: Tuple[str, ...] = ("Vol20_Ann",)


def check_us_prefilter_masks(
    ticker: str,
    df: pd.DataFrame,
    asofs: Sequence[pd.Timestamp],
    *,
    is_leveraged_inverse: bool = False,
) -> Tuple[np.ndarray, np.ndarray]:
    """Return ``(pure_mask, relaxed_mask)`` boolean arrays over ``asofs``.

    - Non-US (``.KS``, ``.KQ``, ``.HK``, ``.T``): both masks equal production
      (fresh bar within 5d & ``loc + 1 >= 63``).
    - US ``pure_mask``: fresh bar within 5d & ``loc + 1 >= 63`` & ``Close >= $10``
      & ``AvgVol63 >= 300,000`` (all 4 trend gates removed).
    - US ``relaxed_mask``: subset of ``pure_mask`` & ``loc >= 63`` & ``Perf_Q > 0``
      & ``Close >= SMA50`` (only long-lag ``SMA200`` / ``Perf_H`` / ``200-bar`` removed).
    """
    n_asofs = len(asofs)
    pure = np.zeros(n_asofs, dtype=bool)
    relaxed = np.zeros(n_asofs, dtype=bool)
    if is_leveraged_inverse or df is None or df.empty or n_asofs == 0:
        return pure, relaxed

    df_s = df.sort_index()
    idx_ns = df_s.index.asi8
    asof_ns = pd.DatetimeIndex(asofs).asi8

    locs = np.searchsorted(idx_ns, asof_ns, side="right") - 1
    valid_loc = locs >= 0
    if not valid_loc.any():
        return pure, relaxed

    found_ns = idx_ns[np.maximum(locs, 0)]
    cand = valid_loc & ((asof_ns - found_ns) <= _FIVE_DAYS_NS)
    if not cand.any():
        return pure, relaxed

    u = str(ticker).upper().strip()
    if u.endswith((".KS", ".KQ", ".HK", ".T")):
        ok = cand & ((locs + 1) >= MIN_BARS_BYPASS_MARKETS)
        return ok, ok.copy()

    # US: minimum 63 bars (needed for 63d AvgVol + FMS 63-bar floor)
    cand &= (locs + 1) >= MIN_BARS_BYPASS_MARKETS
    if not cand.any():
        return pure, relaxed

    closes = df_s["Close"].to_numpy(dtype=np.float64)
    vols = df_s["Volume"].to_numpy(dtype=np.float64)
    has_nan = bool(np.isnan(closes).any() or np.isnan(vols).any())
    if not has_nan:
        csum_c = np.concatenate(([0.0], np.cumsum(closes)))
        csum_v = np.concatenate(([0.0], np.cumsum(vols)))

    for i in np.flatnonzero(cand):
        loc = int(locs[i])
        cp = float(closes[loc])
        if not (cp >= 10.0):
            continue
        if not has_nan:
            avg_vol = (csum_v[loc + 1] - csum_v[loc - 62]) / 63.0
        else:
            avg_vol = float(np.mean(vols[loc - 62 : loc + 1]))
        if not (avg_vol >= 300_000.0):
            continue

        pure[i] = True

        # Relaxed: add Perf_Q > 0 and Close >= SMA50 (still dropping SMA200 & Perf_H)
        if loc < 63:
            continue
        pq = float(closes[loc - 63])
        if pq == 0.0 or not ((cp / pq - 1.0) > 0.0):
            continue
        if not has_nan:
            sma50 = (csum_c[loc + 1] - csum_c[loc - 49]) / 50.0
        else:
            sma50 = float(np.mean(closes[loc - 49 : loc + 1]))
        if cp < sma50:
            continue
        relaxed[i] = True

    return pure, relaxed


def extract_symbol_stage3(
    ticker: str,
    df: pd.DataFrame,
    asofs: pd.DatetimeIndex,
    *,
    fx_usdkrw: Optional[pd.Series] = None,
    fx_jpykrw: Optional[pd.Series] = None,
    fx_hkdkrw: Optional[pd.Series] = None,
    is_leveraged_inverse: bool = False,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Extract ``(uni_df, scored_df)`` for one symbol across ``asofs``.

    - ``uni_df`` columns: ``date_idx`` (int32), ``ticker`` (str), ``in_relaxed`` (bool)
    - ``scored_df`` columns: ``date_idx``, ``ticker``, ``Tradeable``, ``Filter_Status``,
      ``Vol20_Ann``, ``fms_prod``, ``fms_q4``, ``raw_q4``, ``fms_m4``, ``raw_m4``
    """
    empty_uni = pd.DataFrame(columns=["date_idx", "ticker", "in_relaxed"])
    empty_sc = pd.DataFrame(
        columns=[
            "date_idx",
            "ticker",
            "Tradeable",
            "Filter_Status",
            "Vol20_Ann",
            "fms_prod",
            "fms_q4",
            "raw_q4",
            "fms_m4",
            "raw_m4",
        ]
    )
    if is_leveraged_inverse or df is None or df.empty or len(asofs) == 0:
        return empty_uni, empty_sc

    df_s = df.sort_index()
    if not isinstance(df_s.index, pd.DatetimeIndex):
        df_s = df_s.copy()
        df_s.index = pd.to_datetime(df_s.index)
        df_s = df_s.sort_index()

    pure_mask, relaxed_mask = check_us_prefilter_masks(
        ticker, df_s, asofs, is_leveraged_inverse=False
    )
    cand_indices = np.flatnonzero(pure_mask)
    if len(cand_indices) == 0:
        return empty_uni, empty_sc

    uni_df = pd.DataFrame(
        {
            "date_idx": cand_indices.astype(np.int32),
            "ticker": ticker,
            "in_relaxed": relaxed_mask[cand_indices].astype(bool),
        }
    )

    if not all(c in df_s.columns for c in ("High", "Low", "Close")):
        return uni_df, empty_sc

    df_ns = df_s.index.asi8
    highs = df_s["High"].to_numpy(dtype=np.float64)
    lows = df_s["Low"].to_numpy(dtype=np.float64)
    closes = df_s["Close"].to_numpy(dtype=np.float64)
    high_fix, low_fix = _repair_zero_hl(highs, lows, closes)

    hlc_clean = not (
        np.isnan(highs).any() or np.isnan(lows).any() or np.isnan(closes).any()
    )
    if hlc_clean and len(closes) >= 63:
        prev_c = np.empty_like(closes)
        prev_c[0] = np.nan
        prev_c[1:] = closes[:-1]
        tr = np.maximum(
            high_fix - low_fix,
            np.maximum(np.abs(high_fix - prev_c), np.abs(low_fix - prev_c)),
        )
        with np.errstate(divide="ignore", invalid="ignore"):
            tr_vol = tr / prev_c
        tr_hit = (tr_vol > 0.30).astype(np.int32)
        tr_hit[0] = 0
        csum_tr = np.concatenate(([0], np.cumsum(tr_hit)))

        med3 = (
            pd.Series(closes)
            .rolling(window=3, min_periods=3)
            .median()
            .to_numpy(dtype=np.float64)
        )
        with np.errstate(divide="ignore", invalid="ignore"):
            dd_risk = low_fix / med3 - 1.0
        dd_hit = (dd_risk < -0.07).astype(np.int32)
        dd_hit[:2] = 0
        csum_dd = np.concatenate(([0], np.cumsum(dd_hit)))
    else:
        csum_tr = None
        csum_dd = None

    fx_reg = _select_region_fx(ticker, fx_usdkrw, fx_jpykrw, fx_hkdkrw)
    price_col = "Adj Close" if "Adj Close" in df_s.columns else "Close"
    s_raw = df_s[price_col].dropna().astype(float)
    first_fx_aligned_ts: Optional[pd.Timestamp] = None
    if fx_reg is not None and not fx_reg.empty:
        fx_al = fx_reg.reindex(s_raw.index).ffill()
        if fx_al.notna().any():
            first_fx_aligned_ts = fx_al.first_valid_index()
    work_s, valid_real_ns, bday_ns, bday_vals = _prepare_bday_krw(s_raw, fx_reg)

    asof_ns_all = asofs.asi8
    feat_rows: List[Dict[str, Any]] = []
    meta_rows: List[Tuple[int, bool, str]] = []

    for ci in cand_indices:
        asof_ts = asofs[ci]
        asof_ns = int(asof_ns_all[ci])
        e_idx = int(np.searchsorted(df_ns, asof_ns, side="right"))
        loc_t = e_idx - 1
        if loc_t < 0:
            continue

        use_fallback = (
            first_fx_aligned_ts is not None and asof_ts < first_fx_aligned_ts
        )
        if use_fallback:
            s_sub = FMSCalculator._krw_price_series_for_fms(
                ticker, df_s.iloc[:e_idx], fx_usdkrw, fx_jpykrw, fx_hkdkrw
            )
            if s_sub.empty or len(s_sub.dropna()) < 63:
                continue
            w_sub = s_sub.astype(float).where(lambda x: x > 0.0)
            fv, lv = w_sub.first_valid_index(), w_sub.last_valid_index()
            if fv is None or lv is None:
                continue
            clean_arr = (
                w_sub.loc[fv:lv]
                .reindex(pd.date_range(fv, lv, freq="B"))
                .ffill()
                .to_numpy(dtype=np.float64)
            )
        else:
            if (
                valid_real_ns is None
                or bday_ns is None
                or bday_vals is None
                or work_s is None
            ):
                continue
            n_real_krw = int(np.searchsorted(work_s.index.asi8, asof_ns, side="right"))
            if n_real_krw < 63:
                continue
            pos_real = int(np.searchsorted(valid_real_ns, asof_ns, side="right")) - 1
            if pos_real < 0:
                continue
            lv_ns = int(valid_real_ns[pos_real])
            pos_bday = int(np.searchsorted(bday_ns, lv_ns, side="right")) - 1
            if pos_bday < 62:
                continue
            clean_arr = bday_vals[: pos_bday + 1]

        if csum_tr is not None and csum_dd is not None and (loc_t + 1) >= 63:
            ext_cnt = int(csum_tr[loc_t + 1] - csum_tr[max(0, loc_t + 1 - 63)])
            sev_cnt = int(csum_dd[loc_t + 1] - csum_dd[max(0, loc_t + 1 - 20)])
            reasons = []
            if ext_cnt > 0:
                reasons.append(f"치명적 변동성 ({ext_cnt}일 30% 초과)")
            if sev_cnt >= 4:
                reasons.append(f"반복적 하방리스크 ({sev_cnt}일 MED3대비 -7% 미만)")
            if reasons:
                tradeable = False
                filter_status = "; ".join(reasons)
            else:
                tradeable = True
                filter_status = "정상"
        else:
            is_dq, filter_status = FMSCalculator.evaluate_tradeability(df_s.iloc[:e_idx])
            tradeable = not is_dq

        feat_rows.append(_compute_features_from_bday_prefix(clean_arr, window_days=63))
        meta_rows.append((int(ci), bool(tradeable), filter_status))

    if not feat_rows:
        return uni_df, empty_sc

    feat_df = pd.DataFrame(feat_rows)
    fms_prod = score_production_fms_features(feat_df).to_numpy(dtype=np.float64)
    raw_q4 = score_step25_raw(STEP25_Q4, feat_df).to_numpy(dtype=np.float64)
    fms_q4 = STEP25_SCALE_K[STEP25_Q4] * raw_q4
    raw_m4 = score_step25_raw(STEP25_M4, feat_df).to_numpy(dtype=np.float64)
    fms_m4 = STEP25_SCALE_K[STEP25_M4] * raw_m4
    vol20 = feat_df["Vol20_Ann"].to_numpy(dtype=np.float64)

    scored_df = pd.DataFrame(
        {
            "date_idx": np.array([m[0] for m in meta_rows], dtype=np.int32),
            "ticker": ticker,
            "Tradeable": np.array([m[1] for m in meta_rows], dtype=bool),
            "Filter_Status": [m[2] for m in meta_rows],
            "Vol20_Ann": vol20,
            "fms_prod": fms_prod,
            "fms_q4": fms_q4,
            "raw_q4": raw_q4,
            "fms_m4": fms_m4,
            "raw_m4": raw_m4,
        }
    )
    return uni_df, scored_df


# --- Multiprocessing worker state (Windows spawn-safe) ---
_W_STATE: Dict[str, Any] = {}


def _init_batch_worker(
    data_dir: str,
    asofs: pd.DatetimeIndex,
    fx: Tuple[Optional[pd.Series], Optional[pd.Series], Optional[pd.Series]],
    tmp_dir: str,
) -> None:
    storage = StorageManager(data_dir=data_dir)
    _W_STATE.update(
        storage=storage,
        universe_sim=UniverseSimulator(storage),
        asofs=asofs,
        fx=fx,
        tmp_dir=Path(tmp_dir),
    )


def _run_symbol_batch(batch_id: int, tickers: List[str]) -> Dict[str, Any]:
    t0 = time.perf_counter()
    w = _W_STATE
    storage: StorageManager = w["storage"]
    usim: UniverseSimulator = w["universe_sim"]
    asofs: pd.DatetimeIndex = w["asofs"]
    fx_usd, fx_jpy, fx_hkd = w["fx"]
    tmp_dir: Path = w["tmp_dir"]

    uni_path = tmp_dir / f"uni_{batch_id:04d}.parquet"
    sc_path = tmp_dir / f"sc_{batch_id:04d}.parquet"
    done_path = tmp_dir / f"done_{batch_id:04d}.json"
    if done_path.exists():
        return json.loads(done_path.read_text(encoding="utf-8"))

    uni_parts: List[pd.DataFrame] = []
    sc_parts: List[pd.DataFrame] = []
    n_nonempty = 0

    for ticker in tickers:
        if usim.is_leveraged_or_inverse(ticker):
            continue
        df = storage.load_data(ticker)
        if df is None or df.empty:
            continue
        u_df, s_df = extract_symbol_stage3(
            ticker,
            df,
            asofs,
            fx_usdkrw=fx_usd,
            fx_jpykrw=fx_jpy,
            fx_hkdkrw=fx_hkd,
            is_leveraged_inverse=False,
        )
        if len(u_df):
            uni_parts.append(u_df)
            n_nonempty += 1
        if len(s_df):
            sc_parts.append(s_df)

    uni_all = (
        pd.concat(uni_parts, ignore_index=True)
        if uni_parts
        else pd.DataFrame(columns=["date_idx", "ticker", "in_relaxed"])
    )
    sc_all = (
        pd.concat(sc_parts, ignore_index=True)
        if sc_parts
        else pd.DataFrame(
            columns=[
                "date_idx",
                "ticker",
                "Tradeable",
                "Filter_Status",
                "Vol20_Ann",
                "fms_prod",
                "fms_q4",
                "raw_q4",
                "fms_m4",
                "raw_m4",
            ]
        )
    )
    uni_all.to_parquet(uni_path, index=False)
    sc_all.to_parquet(sc_path, index=False)

    info = {
        "batch_id": batch_id,
        "n_tickers": len(tickers),
        "n_nonempty": n_nonempty,
        "uni_rows": len(uni_all),
        "sc_rows": len(sc_all),
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }
    done_path.write_text(json.dumps(info), encoding="utf-8")
    return info


def _merge_batches_to_chunks(
    tmp_dir: Path,
    out_dir: Path,
    asofs: pd.DatetimeIndex,
    chunk_days: int,
    n_batches: int,
) -> int:
    """Single-process merge of per-symbol batches into date-chunked fms_cache layout."""
    n_dates = len(asofs)
    chunks_idx = [
        (i, min(i + chunk_days, n_dates)) for i in range(0, n_dates, chunk_days)
    ]
    n_chunks = len(chunks_idx)

    # Pre-create output dirs
    for sub in (
        UNIVERSE_DIR,
        UNIVERSE_RELAXED_DIR,
        CHUNKS_DIR,
        *(_safe_dir(f) for f in STAGE3_FORMULAS),
    ):
        (out_dir / sub).mkdir(parents=True, exist_ok=True)

    # Bucket each batch by chunk_id into compact temp chunk-bucket files to keep RAM low.
    # For 234 chunks and ~32 batches, grouping per-chunk in memory across ~8-chunk groups
    # avoids opening 234*32 files while keeping peak RAM small.
    group_size = 30  # ~30 chunks (~300 trading days) per pass -> 8 fast passes over 32 files
    asof_arr = asofs.to_numpy()
    chunks_written = 0

    for g_start in range(0, n_chunks, group_size):
        g_end = min(g_start + group_size, n_chunks)
        d_lo = chunks_idx[g_start][0]
        d_hi = chunks_idx[g_end - 1][1]  # exclusive

        uni_acc: Dict[int, List[pd.DataFrame]] = {k: [] for k in range(g_start, g_end)}
        sc_acc: Dict[int, List[pd.DataFrame]] = {k: [] for k in range(g_start, g_end)}

        for b in range(n_batches):
            u_df = pd.read_parquet(tmp_dir / f"uni_{b:04d}.parquet")
            if len(u_df):
                sub_u = u_df.loc[(u_df["date_idx"] >= d_lo) & (u_df["date_idx"] < d_hi)]
                if len(sub_u):
                    cids = (sub_u["date_idx"].to_numpy() // chunk_days).astype(np.int32)
                    for k, grp in sub_u.groupby(cids, sort=False):
                        uni_acc[int(k)].append(grp)

            s_df = pd.read_parquet(tmp_dir / f"sc_{b:04d}.parquet")
            if len(s_df):
                sub_s = s_df.loc[(s_df["date_idx"] >= d_lo) & (s_df["date_idx"] < d_hi)]
                if len(sub_s):
                    cids = (sub_s["date_idx"].to_numpy() // chunk_days).astype(np.int32)
                    for k, grp in sub_s.groupby(cids, sort=False):
                        sc_acc[int(k)].append(grp)

        for k in range(g_start, g_end):
            c0, c1 = chunks_idx[k]
            chunk_dates = asofs[c0:c1]
            cid = _chunk_id(chunk_dates)

            if uni_acc[k]:
                u_chunk = pd.concat(uni_acc[k], ignore_index=True)
                u_dates = asof_arr[u_chunk["date_idx"].to_numpy()]
                pd.DataFrame({"date": u_dates, "ticker": u_chunk["ticker"].astype(str)}).to_parquet(
                    out_dir / UNIVERSE_DIR / f"chunk_{cid}.parquet", index=False
                )
                rel_mask = u_chunk["in_relaxed"].to_numpy(dtype=bool)
                pd.DataFrame(
                    {
                        "date": u_dates[rel_mask],
                        "ticker": u_chunk["ticker"].to_numpy()[rel_mask].astype(str),
                    }
                ).to_parquet(
                    out_dir / UNIVERSE_RELAXED_DIR / f"chunk_{cid}.parquet", index=False
                )
            else:
                empty_u = pd.DataFrame(
                    {"date": pd.Series(dtype="datetime64[ns]"), "ticker": pd.Series(dtype=str)}
                )
                empty_u.to_parquet(out_dir / UNIVERSE_DIR / f"chunk_{cid}.parquet", index=False)
                empty_u.to_parquet(
                    out_dir / UNIVERSE_RELAXED_DIR / f"chunk_{cid}.parquet", index=False
                )

            if sc_acc[k]:
                s_chunk = pd.concat(sc_acc[k], ignore_index=True)
                s_dates = asof_arr[s_chunk["date_idx"].to_numpy()]
                base_cols = {
                    "date": s_dates,
                    "ticker": s_chunk["ticker"].astype(str).to_numpy(),
                    "Tradeable": s_chunk["Tradeable"].astype(bool).to_numpy(),
                    "Filter_Status": s_chunk["Filter_Status"].astype(str).to_numpy(),
                    "Vol20_Ann": s_chunk["Vol20_Ann"].astype(float).to_numpy(),
                }
                pd.DataFrame(
                    {
                        "date": base_cols["date"],
                        "ticker": base_cols["ticker"],
                        "FMS": s_chunk["fms_prod"].astype(float).to_numpy(),
                        "FMS_RAW": np.full(len(s_chunk), np.nan, dtype=np.float64),
                        "Tradeable": base_cols["Tradeable"],
                        "Filter_Status": base_cols["Filter_Status"],
                        "Vol20_Ann": base_cols["Vol20_Ann"],
                    }
                ).to_parquet(
                    out_dir / _safe_dir(PRODUCTION_FORMULA_ID) / f"chunk_{cid}.parquet",
                    index=False,
                )
                pd.DataFrame(
                    {
                        "date": base_cols["date"],
                        "ticker": base_cols["ticker"],
                        "FMS": s_chunk["fms_q4"].astype(float).to_numpy(),
                        "FMS_RAW": s_chunk["raw_q4"].astype(float).to_numpy(),
                        "Tradeable": base_cols["Tradeable"],
                        "Filter_Status": base_cols["Filter_Status"],
                        "Vol20_Ann": base_cols["Vol20_Ann"],
                    }
                ).to_parquet(
                    out_dir / _safe_dir(STEP25_Q4) / f"chunk_{cid}.parquet", index=False
                )
                pd.DataFrame(
                    {
                        "date": base_cols["date"],
                        "ticker": base_cols["ticker"],
                        "FMS": s_chunk["fms_m4"].astype(float).to_numpy(),
                        "FMS_RAW": s_chunk["raw_m4"].astype(float).to_numpy(),
                        "Tradeable": base_cols["Tradeable"],
                        "Filter_Status": base_cols["Filter_Status"],
                        "Vol20_Ann": base_cols["Vol20_Ann"],
                    }
                ).to_parquet(
                    out_dir / _safe_dir(STEP25_M4) / f"chunk_{cid}.parquet", index=False
                )
            else:
                empty_f = pd.DataFrame(
                    {
                        "date": pd.Series(dtype="datetime64[ns]"),
                        "ticker": pd.Series(dtype=str),
                        "FMS": pd.Series(dtype=float),
                        "FMS_RAW": pd.Series(dtype=float),
                        "Tradeable": pd.Series(dtype=bool),
                        "Filter_Status": pd.Series(dtype=str),
                        "Vol20_Ann": pd.Series(dtype=float),
                    }
                )
                for fid in STAGE3_FORMULAS:
                    empty_f.to_parquet(
                        out_dir / _safe_dir(fid) / f"chunk_{cid}.parquet", index=False
                    )

            (out_dir / CHUNKS_DIR / f"chunk_{cid}.json").write_text(
                json.dumps({"dates": [f"{d:%Y-%m-%d}" for d in chunk_dates]}),
                encoding="utf-8",
            )
            chunks_written += 1

        logger.info("merge progress: %d/%d date chunks written", chunks_written, n_chunks)

    return chunks_written


def build_stage3_superset_cache(
    *,
    data_dir: str,
    master_list: Sequence[str],
    start: pd.Timestamp,
    end: pd.Timestamp,
    out_dir: Path,
    fx_usdkrw: Optional[pd.Series],
    fx_jpykrw: Optional[pd.Series],
    fx_hkdkrw: Optional[pd.Series],
    n_workers: int = 4,
    chunk_days: int = 10,
    batch_size: int = 400,
    keep_tmp: bool = False,
    force: bool = False,
) -> Dict[str, Any]:
    """Build (or resume) the Stage 3 Pure+Relaxed superset FMS cache."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    asofs = pd.bdate_range(pd.Timestamp(start).normalize(), pd.Timestamp(end).normalize())
    sha = _master_list_sha(master_list)
    mpath = out_dir / MANIFEST_NAME

    if mpath.exists() and not force:
        prev = json.loads(mpath.read_text(encoding="utf-8"))
        if (
            prev.get("status") == "complete"
            and prev.get("master_list_sha") == sha
            and prev.get("start") == f"{asofs[0]:%Y-%m-%d}"
            and prev.get("end") == f"{asofs[-1]:%Y-%m-%d}"
            and prev.get("formula_ids") == list(STAGE3_FORMULAS)
        ):
            logger.info("Stage 3 cache already complete at %s — skipping rebuild", out_dir)
            return prev

    t0 = time.perf_counter()
    tickers = list(master_list)
    batches = [tickers[i : i + batch_size] for i in range(0, len(tickers), batch_size)]
    tmp_dir = out_dir / "_tmp_batches"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    fx = (fx_usdkrw, fx_jpykrw, fx_hkdkrw)

    logger.info(
        "Stage 3 superset build start: tickers=%d batches=%d dates=%d workers=%d out=%s",
        len(tickers),
        len(batches),
        len(asofs),
        n_workers,
        out_dir,
    )

    batch_infos: List[Dict[str, Any]] = []
    if n_workers <= 1:
        _init_batch_worker(data_dir, asofs, fx, str(tmp_dir))
        for idx, bt in enumerate(batches):
            info = _run_symbol_batch(idx, bt)
            batch_infos.append(info)
            logger.info(
                "batch %d/%d done: non-empty=%d sc_rows=%d %.1fs",
                idx + 1,
                len(batches),
                info["n_nonempty"],
                info["sc_rows"],
                info["elapsed_sec"],
            )
    else:
        with ProcessPoolExecutor(
            max_workers=n_workers,
            initializer=_init_batch_worker,
            initargs=(data_dir, asofs, fx, str(tmp_dir)),
        ) as ex:
            futs = {
                ex.submit(_run_symbol_batch, idx, bt): idx
                for idx, bt in enumerate(batches)
            }
            done_cnt = 0
            failed: List[Tuple[int, str]] = []
            for f in as_completed(futs):
                bid = futs[f]
                try:
                    info = f.result()
                except Exception as exc:
                    failed.append((bid, repr(exc)))
                    logger.error("batch %d FAILED: %r", bid, exc)
                    continue
                done_cnt += 1
                batch_infos.append(info)
                logger.info(
                    "batch %02d done (%d/%d): non-empty=%d sc_rows=%d %.1fs | wall %.0fs",
                    bid,
                    done_cnt,
                    len(batches),
                    info["n_nonempty"],
                    info["sc_rows"],
                    info["elapsed_sec"],
                    time.perf_counter() - t0,
                )
            if failed:
                raise RuntimeError(f"Stage 3 cache build had {len(failed)} failed batches: {failed[:5]}")

    t_merge = time.perf_counter()
    n_chunks = _merge_batches_to_chunks(tmp_dir, out_dir, asofs, chunk_days, len(batches))
    merge_sec = round(time.perf_counter() - t_merge, 2)

    if not keep_tmp:
        shutil.rmtree(tmp_dir, ignore_errors=True)

    total_uni = sum(b["uni_rows"] for b in batch_infos)
    total_sc = sum(b["sc_rows"] for b in batch_infos)
    manifest = {
        "start": f"{asofs[0]:%Y-%m-%d}",
        "end": f"{asofs[-1]:%Y-%m-%d}",
        "n_dates": len(asofs),
        "formula_ids": list(STAGE3_FORMULAS),
        "extra_columns": list(STAGE3_EXTRA_COLUMNS),
        "universe_subdirs": [UNIVERSE_DIR, UNIVERSE_RELAXED_DIR],
        "us_prefilter_mode": "pure_superset",
        "master_list_size": len(master_list),
        "master_list_sha": sha,
        "data_dir": str(data_dir),
        "chunk_days": chunk_days,
        "chunks_total": n_chunks,
        "total_uni_rows": total_uni,
        "total_scored_rows": total_sc,
        "merge_sec": merge_sec,
        "build_wall_sec": round(time.perf_counter() - t0, 2),
        "status": "complete",
    }
    mpath.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def verify_cache_parity(
    cache_dir: Path,
    *,
    data_dir: str,
    fx_usdkrw: Optional[pd.Series],
    fx_jpykrw: Optional[pd.Series],
    fx_hkdkrw: Optional[pd.Series],
    sample_dates: Sequence[pd.Timestamp],
    sample_tickers_per_date: int = 12,
    tol: float = 1e-8,
) -> Dict[str, Any]:
    """Compare cached Pure frames vs live ``FMSCalculator.calculate_fms_multi``."""
    from src.engine.fms_cache import CachedFmsProvider

    storage = StorageManager(data_dir=data_dir)
    providers = {
        fid: CachedFmsProvider(
            cache_dir,
            fid,
            extra_columns=STAGE3_EXTRA_COLUMNS,
            auto_build=False,
        )
        for fid in STAGE3_FORMULAS
    }
    max_fms_err = 0.0
    max_vol_err = 0.0
    checked_rows = 0
    rng = np.random.default_rng(42)

    for raw_d in sample_dates:
        d = pd.Timestamp(raw_d).normalize()
        uni = providers[PRODUCTION_FORMULA_ID].universe(d)
        if not uni:
            continue
        pick = (
            list(uni)
            if len(uni) <= sample_tickers_per_date
            else list(rng.choice(uni, size=sample_tickers_per_date, replace=False))
        )
        data_map: Dict[str, pd.DataFrame] = {}
        for t in pick:
            df = storage.load_data(t)
            if df is not None:
                sl = df[df.index <= d]
                if not sl.empty:
                    data_map[t] = sl
        live_frames = FMSCalculator.calculate_fms_multi(
            data_map,
            fx_usdkrw=fx_usdkrw,
            fx_jpykrw=fx_jpykrw,
            fx_hkdkrw=fx_hkdkrw,
            formula_ids=STAGE3_FORMULAS,
        )
        for fid in STAGE3_FORMULAS:
            live = live_frames[fid]
            cached = providers[fid]._frames.get(d)
            if live.empty:
                continue
            assert cached is not None, f"missing cached frame on {d.date()} for {fid}"
            for t in live.index:
                assert t in cached.index, f"{t} missing in cached {fid} on {d.date()}"
                err = abs(float(live.loc[t, "FMS"]) - float(cached.loc[t, "FMS"]))
                if err > max_fms_err:
                    max_fms_err = err
                assert err <= tol, f"FMS parity failed {fid} {t} {d.date()}: diff={err}"
                assert bool(live.loc[t, "Tradeable"]) == bool(
                    cached.loc[t, "Tradeable"]
                ), f"Tradeable mismatch {fid} {t} {d.date()}"
                v_live = float(live.loc[t, "Vol20_Ann"])
                v_cache = float(cached.loc[t, "Vol20_Ann"])
                if np.isfinite(v_live) or np.isfinite(v_cache):
                    verr = abs(v_live - v_cache)
                    if verr > max_vol_err:
                        max_vol_err = verr
                    assert verr <= tol, f"Vol20_Ann mismatch {t} {d.date()}: diff={verr}"
                checked_rows += 1

    return {
        "checked_rows": checked_rows,
        "max_fms_err": max_fms_err,
        "max_vol20_err": max_vol_err,
        "tol": tol,
        "ok": True,
    }


def _init_prod_mask_worker(data_dir: str, asofs: pd.DatetimeIndex) -> None:
    storage = StorageManager(data_dir=data_dir)
    _W_STATE.update(
        storage=storage,
        universe_sim=UniverseSimulator(storage),
        asofs=asofs,
    )


def _run_prod_mask_batch(tickers: List[str]) -> pd.DataFrame:
    from research.fms_lab.symbol_worker import check_eligibility_at_asofs

    storage: StorageManager = _W_STATE["storage"]
    usim: UniverseSimulator = _W_STATE["universe_sim"]
    asofs: pd.DatetimeIndex = _W_STATE["asofs"]
    parts: List[pd.DataFrame] = []
    for ticker in tickers:
        if usim.is_leveraged_or_inverse(ticker):
            continue
        df = storage.load_data(ticker)
        if df is None or df.empty:
            continue
        mask = check_eligibility_at_asofs(ticker, df, asofs, is_leveraged_inverse=False)
        idx = np.flatnonzero(mask)
        if len(idx):
            parts.append(pd.DataFrame({"date_idx": idx.astype(np.int32), "ticker": ticker}))
    if not parts:
        return pd.DataFrame(columns=["date_idx", "ticker"])
    return pd.concat(parts, ignore_index=True)


def build_universe_prod_subdir(
    *,
    data_dir: str,
    master_list: Sequence[str],
    out_dir: Path,
    n_workers: int = 4,
    batch_size: int = 400,
) -> Dict[str, Any]:
    """Build ``universe_prod/`` chunks inside an existing ``cache_pure`` directory (0 FMS recompute)."""
    t0 = time.perf_counter()
    out_dir = Path(out_dir)
    manifest = json.loads((out_dir / MANIFEST_NAME).read_text(encoding="utf-8"))
    asofs = pd.bdate_range(pd.Timestamp(manifest["start"]), pd.Timestamp(manifest["end"]))
    chunk_days = int(manifest.get("chunk_days", 10))
    tickers = list(master_list)
    batches = [tickers[i : i + batch_size] for i in range(0, len(tickers), batch_size)]

    parts: List[pd.DataFrame] = []
    if n_workers <= 1:
        _init_prod_mask_worker(data_dir, asofs)
        for bt in batches:
            parts.append(_run_prod_mask_batch(bt))
    else:
        with ProcessPoolExecutor(
            max_workers=n_workers,
            initializer=_init_prod_mask_worker,
            initargs=(data_dir, asofs),
        ) as ex:
            for df in ex.map(_run_prod_mask_batch, batches):
                if len(df):
                    parts.append(df)

    all_df = (
        pd.concat(parts, ignore_index=True)
        if parts
        else pd.DataFrame(columns=["date_idx", "ticker"])
    )
    prod_dir = out_dir / UNIVERSE_PROD_DIR
    prod_dir.mkdir(parents=True, exist_ok=True)
    asof_arr = asofs.to_numpy()
    n_dates = len(asofs)
    chunks_idx = [(i, min(i + chunk_days, n_dates)) for i in range(0, n_dates, chunk_days)]

    cids_arr = (all_df["date_idx"].to_numpy() // chunk_days).astype(np.int32) if len(all_df) else np.array([], dtype=np.int32)
    grouped = {int(k): g for k, g in all_df.groupby(cids_arr, sort=False)} if len(all_df) else {}
    for k, (c0, c1) in enumerate(chunks_idx):
        cid = _chunk_id(asofs[c0:c1])
        g = grouped.get(k)
        if g is not None and len(g):
            pd.DataFrame(
                {
                    "date": asof_arr[g["date_idx"].to_numpy()],
                    "ticker": g["ticker"].astype(str).to_numpy(),
                }
            ).to_parquet(prod_dir / f"chunk_{cid}.parquet", index=False)
        else:
            pd.DataFrame(
                {"date": pd.Series(dtype="datetime64[ns]"), "ticker": pd.Series(dtype=str)}
            ).to_parquet(prod_dir / f"chunk_{cid}.parquet", index=False)

    subdirs = list(manifest.get("universe_subdirs") or [UNIVERSE_DIR, UNIVERSE_RELAXED_DIR])
    if UNIVERSE_PROD_DIR not in subdirs:
        subdirs.append(UNIVERSE_PROD_DIR)
    manifest["universe_subdirs"] = subdirs
    (out_dir / MANIFEST_NAME).write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return {
        "subdir": UNIVERSE_PROD_DIR,
        "rows": int(len(all_df)),
        "chunks": len(chunks_idx),
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--chunk-days", type=int, default=10)
    ap.add_argument("--batch-size", type=int, default=400)
    ap.add_argument("--start", default=str(FULL_START.date()))
    ap.add_argument("--end", default=None)
    ap.add_argument("--out", default=str(STAGE3_CACHE_DIR))
    ap.add_argument("--keep-tmp", action="store_true")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--skip-parity", action="store_true")
    ap.add_argument("--prod-mask-only", action="store_true")
    ap.add_argument("--log-file", default=str(STAGE3_OUT_DIR / "cache_build.log"))
    args = ap.parse_args(argv)

    handlers: List[logging.Handler] = [logging.StreamHandler()]
    if args.log_file:
        lp = Path(args.log_file)
        lp.parent.mkdir(parents=True, exist_ok=True)
        handlers.append(logging.FileHandler(lp, mode="a", encoding="utf-8"))
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
        handlers=handlers,
        force=True,
    )

    storage = StorageManager("data")
    master = load_master_list(storage)
    if args.prod_mask_only:
        info = build_universe_prod_subdir(
            data_dir="data",
            master_list=master,
            out_dir=Path(args.out),
            n_workers=args.workers,
            batch_size=args.batch_size,
        )
        print(json.dumps(info, indent=2))
        return 0
    end = pd.Timestamp(args.end) if args.end else resolve_end(storage)
    fx = load_fx_for_fms()

    out_path = Path(args.out)
    if args.force and out_path.exists():
        logger.info("--force: removing existing cache directory %s", out_path)
        shutil.rmtree(out_path)

    manifest = build_stage3_superset_cache(
        data_dir="data",
        master_list=master,
        start=pd.Timestamp(args.start),
        end=end,
        out_dir=out_path,
        fx_usdkrw=fx[0],
        fx_jpykrw=fx[1],
        fx_hkdkrw=fx[2],
        n_workers=args.workers,
        chunk_days=args.chunk_days,
        batch_size=args.batch_size,
        keep_tmp=args.keep_tmp,
        force=args.force,
    )
    prod_info = build_universe_prod_subdir(
        data_dir="data",
        master_list=master,
        out_dir=out_path,
        n_workers=args.workers,
        batch_size=args.batch_size,
    )
    logger.info("Built universe_prod subdir: %s", json.dumps(prod_info))
    manifest = json.loads((out_path / MANIFEST_NAME).read_text(encoding="utf-8"))
    print(json.dumps(manifest, indent=2))

    if not args.skip_parity:
        bdays = pd.bdate_range(pd.Timestamp(args.start), end)
        picks = [bdays[int(i)] for i in np.linspace(0, len(bdays) - 1, min(5, len(bdays)))]
        parity = verify_cache_parity(
            Path(args.out),
            data_dir="data",
            fx_usdkrw=fx[0],
            fx_jpykrw=fx[1],
            fx_hkdkrw=fx[2],
            sample_dates=picks,
        )
        logger.info("Parity check passed: %s", json.dumps(parity))
        print(json.dumps(parity, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
