"""One-time research panel cache builder -> ``logs/fms_lab/research_panel.parquet``.

Scans all local OHLCV Parquet files in ``data/`` (including delisted/historical
equities absent from current ``universe/*.csv``), applies the v1.20.0 leveraged/inverse
exclusion policy (``src/logic/universe_policy.py``), samples weekly Fridays from
``2018-01-01`` through ``max_cache_date - 65 business days``, and extracts strictly
causal ``<= t`` features, tradeability, and ``t+1`` Open forward targets.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
import json
import os
from pathlib import Path
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import pandas as pd
import pyarrow.parquet as pq

from research.fms_lab import (
    DEFAULT_FX_CACHE_PATH,
    DEFAULT_PANEL_PATH,
    FORWARD_HORIZON_BUFFER_BDAYS,
    PANEL_START_DATE,
    REPO_ROOT,
)
from research.fms_lab.fx_utils import load_or_cache_fx, validate_fx_series
from research.fms_lab.symbol_worker import (
    compute_voo_forward_table,
    extract_symbol_panel_rows,
)
from src.data.loader import UNIVERSE_FILES
from src.data.policy_snapshot import (
    load_krx_tracking_labels,
    load_us_leveraged_inverse_denylist,
)
from src.logic.universe import UniverseSimulator

# Globals populated once per worker process (avoids re-pickling FX/VOO per ticker)
_W_DATA_DIR: Optional[Path] = None
_W_ASOFS: Optional[pd.DatetimeIndex] = None
_W_FX_USD: Optional[pd.Series] = None
_W_FX_JPY: Optional[pd.Series] = None
_W_FX_HKD: Optional[pd.Series] = None
_W_VOO_FWD: Optional[pd.DataFrame] = None


def _init_panel_worker(
    data_dir_str: str,
    asofs: pd.DatetimeIndex,
    fx_usd: Optional[pd.Series],
    fx_jpy: Optional[pd.Series],
    fx_hkd: Optional[pd.Series],
    voo_fwd: Optional[pd.DataFrame],
) -> None:
    global _W_DATA_DIR, _W_ASOFS, _W_FX_USD, _W_FX_JPY, _W_FX_HKD, _W_VOO_FWD
    _W_DATA_DIR = Path(data_dir_str)
    _W_ASOFS = asofs
    _W_FX_USD = fx_usd
    _W_FX_JPY = fx_jpy
    _W_FX_HKD = fx_hkd
    _W_VOO_FWD = voo_fwd


def _safe_filename_stem(ticker: str) -> str:
    return ticker.replace("^", "_").replace("=", "_")


def _read_parquet_fast(path: Path) -> Optional[pd.DataFrame]:
    try:
        df = pq.read_table(path).to_pandas()
        if df is None or df.empty:
            return None
        if not isinstance(df.index, pd.DatetimeIndex):
            df.index = pd.to_datetime(df.index)
        return df
    except Exception:
        return None


def _process_symbol_batch(batch: List[Tuple[str, str]]) -> Optional[pd.DataFrame]:
    """Worker task: ``batch`` is a list of ``(ticker, parquet_filename)`` pairs."""
    assert _W_DATA_DIR is not None and _W_ASOFS is not None
    parts: List[pd.DataFrame] = []
    for ticker, fname in batch:
        df = _read_parquet_fast(_W_DATA_DIR / fname)
        if df is None:
            continue
        res = extract_symbol_panel_rows(
            ticker,
            df,
            _W_ASOFS,
            fx_usdkrw=_W_FX_USD,
            fx_jpykrw=_W_FX_JPY,
            fx_hkdkrw=_W_FX_HKD,
            voo_fwd=_W_VOO_FWD,
            is_leveraged_inverse=False,
            require_universe_eligible=True,
        )
        if not res.empty:
            parts.append(res)
    if not parts:
        return None
    return pd.concat(parts, ignore_index=True)


def discover_non_li_symbols(
    data_dir: Path,
    repo_root: Path = REPO_ROOT,
) -> Tuple[List[str], Dict[str, Any]]:
    """Discover all cached Parquet symbols in ``data_dir`` and filter L&I ETFs via v1.20.0 policy."""
    data_dir = Path(data_dir)
    repo_root = Path(repo_root)

    krx_path = repo_root / "policy_data" / "krx_etf_tracking_multiple.csv"
    us_path = repo_root / "policy_data" / "us_leveraged_inverse_etfs.csv"
    tracking_labels = (
        load_krx_tracking_labels(str(krx_path)) if krx_path.exists() else {}
    )
    denylist = (
        load_us_leveraged_inverse_denylist(str(us_path)) if us_path.exists() else frozenset()
    )
    sim = UniverseSimulator(tracking_labels=tracking_labels, denylist=denylist)

    # Load Name metadata & reverse safe-stem lookup from universe CSVs
    stem_to_sym_name: Dict[str, Tuple[str, str]] = {}
    master_symbols: set[str] = set()
    for rel in UNIVERSE_FILES:
        csv_path = repo_root / rel
        if not csv_path.exists():
            continue
        udf = pd.read_csv(csv_path, dtype=str)
        if "Symbol" not in udf.columns:
            continue
        has_name = "Name" in udf.columns
        for _, r in udf.iterrows():
            sym = str(r["Symbol"]).strip()
            if not sym or sym.lower() == "nan":
                continue
            nm = str(r["Name"]).strip() if has_name and pd.notna(r["Name"]) else ""
            master_symbols.add(sym)
            stem_to_sym_name[_safe_filename_stem(sym)] = (sym, nm)

    parquet_files = sorted(data_dir.glob("*.parquet"))
    kept_symbols: List[str] = []
    excluded_li: List[str] = []
    delisted_or_extra: List[str] = []

    for p in parquet_files:
        stem = p.stem
        if stem in stem_to_sym_name:
            sym, name = stem_to_sym_name[stem]
        else:
            sym, name = stem, ""

        if sim.is_leveraged_or_inverse(sym, name):
            excluded_li.append(sym)
            continue

        kept_symbols.append(sym)
        if sym not in master_symbols:
            delisted_or_extra.append(sym)

    meta = {
        "total_parquet_files": len(parquet_files),
        "kept_non_li_count": len(kept_symbols),
        "excluded_li_count": len(excluded_li),
        "delisted_or_extra_count": len(delisted_or_extra),
        "master_csv_symbol_count": len(master_symbols),
    }
    return kept_symbols, meta


def resolve_max_cache_date(data_dir: Path, fallback_files: Sequence[Path]) -> pd.Timestamp:
    """Resolve global cache end date from VOO / 102110.KS (or fallback parquets)."""
    candidates: List[pd.Timestamp] = []
    for ref in ("VOO.parquet", "102110.KS.parquet"):
        rp = data_dir / ref
        if rp.exists():
            df = _read_parquet_fast(rp)
            if df is not None and not df.empty:
                candidates.append(pd.Timestamp(df.index.max()).normalize())
    if candidates:
        return min(candidates) if len(candidates) > 1 else candidates[0]

    for fp in list(fallback_files)[:20]:
        df = _read_parquet_fast(fp)
        if df is not None and not df.empty:
            candidates.append(pd.Timestamp(df.index.max()).normalize())
    if not candidates:
        raise RuntimeError(f"No readable Parquet data found in {data_dir}")
    return max(candidates)


def build_weekly_asofs(
    start_date: str,
    max_cache_date: pd.Timestamp,
    buffer_bdays: int = FORWARD_HORIZON_BUFFER_BDAYS,
) -> pd.DatetimeIndex:
    """Weekly Friday decision dates from ``start_date`` to ``max_cache_date - buffer_bdays``."""
    bdays = pd.bdate_range(start=start_date, end=max_cache_date)
    if len(bdays) <= buffer_bdays:
        raise ValueError(
            f"Cache span {start_date}..{max_cache_date.date()} shorter than {buffer_bdays} business-day buffer"
        )
    cutoff = bdays[-(buffer_bdays + 1)]
    return pd.date_range(start=start_date, end=cutoff, freq="W-FRI")


def build_research_panel(
    *,
    data_dir: Path = REPO_ROOT / "data",
    repo_root: Path = REPO_ROOT,
    output_path: Path = DEFAULT_PANEL_PATH,
    meta_path: Union[Path, str, None] = "auto",
    fx_cache_path: Path = DEFAULT_FX_CACHE_PATH,
    start_date: str = PANEL_START_DATE,
    buffer_bdays: int = FORWARD_HORIZON_BUFFER_BDAYS,
    allow_fx_fetch: bool = True,
    workers: Optional[int] = None,
    ticker_limit: Optional[int] = None,
    batch_size: int = 100,
) -> Path:
    """Build and write ``research_panel.parquet`` and companion metadata JSON.

    ``meta_path="auto"`` writes ``<output stem>_meta.json`` next to ``output_path`` (so tmp-dir
    builds never touch the repo meta); ``None`` skips the meta file.
    """
    t0 = time.perf_counter()
    data_dir = Path(data_dir)
    repo_root = Path(repo_root)
    output_path = Path(output_path)

    symbols, disc_meta = discover_non_li_symbols(data_dir=data_dir, repo_root=repo_root)
    if ticker_limit is not None and ticker_limit > 0:
        symbols = symbols[:ticker_limit]

    all_parquets = sorted(data_dir.glob("*.parquet"))
    max_cache_date = resolve_max_cache_date(data_dir, all_parquets)
    asofs = build_weekly_asofs(start_date, max_cache_date, buffer_bdays=buffer_bdays)

    fx_usd, fx_jpy, fx_hkd = load_or_cache_fx(
        cache_path=fx_cache_path, allow_fetch=allow_fx_fetch
    )
    bad_fx = validate_fx_series(fx_usd, start=start_date, end=str(max_cache_date.date()))
    if bad_fx:
        raise RuntimeError(f"FX integrity check failed (USDKRW missing or ==1): {bad_fx}")

    voo_path = data_dir / "VOO.parquet"
    voo_df = _read_parquet_fast(voo_path) if voo_path.exists() else None
    voo_fwd = compute_voo_forward_table(voo_df, asofs, fx_usd) if voo_df is not None else None

    pairs = [(sym, f"{_safe_filename_stem(sym)}.parquet") for sym in symbols]
    batches = [pairs[i : i + batch_size] for i in range(0, len(pairs), batch_size)]

    n_workers = workers if workers is not None else max(1, min(os.cpu_count() or 4, 8))
    print(
        f"[build_panel] symbols={len(symbols)} (excl_li={disc_meta['excluded_li_count']}, "
        f"delisted_extra={disc_meta['delisted_or_extra_count']}) | "
        f"asofs={len(asofs)} ({asofs[0].date()} .. {asofs[-1].date()}) | "
        f"max_cache={max_cache_date.date()} | workers={n_workers}",
        flush=True,
    )

    frames: List[pd.DataFrame] = []
    done_syms = 0
    if n_workers <= 1 or len(batches) <= 1:
        _init_panel_worker(str(data_dir), asofs, fx_usd, fx_jpy, fx_hkd, voo_fwd)
        for idx_b, batch in enumerate(batches, 1):
            part = _process_symbol_batch(batch)
            if part is not None and not part.empty:
                frames.append(part)
            done_syms += len(batch)
            if idx_b % 10 == 0 or idx_b == len(batches):
                print(
                    f"  progress: {done_syms}/{len(symbols)} symbols ({time.perf_counter() - t0:.1f}s)",
                    flush=True,
                )
    else:
        with ProcessPoolExecutor(
            max_workers=n_workers,
            initializer=_init_panel_worker,
            initargs=(str(data_dir), asofs, fx_usd, fx_jpy, fx_hkd, voo_fwd),
        ) as ex:
            for idx_b, part in enumerate(ex.map(_process_symbol_batch, batches), 1):
                if part is not None and not part.empty:
                    frames.append(part)
                done_syms += len(batches[idx_b - 1])
                if idx_b % 20 == 0 or idx_b == len(batches):
                    print(
                        f"  progress: {done_syms}/{len(symbols)} symbols ({time.perf_counter() - t0:.1f}s)",
                        flush=True,
                    )

    if not frames:
        raise RuntimeError("No eligible (asof, ticker) rows generated")

    panel = pd.concat(frames, ignore_index=True)
    panel = panel.sort_values(["asof", "ticker"]).reset_index(drop=True)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_out = output_path.with_suffix(".parquet.tmp")
    panel.to_parquet(tmp_out, compression="snappy", index=False, row_group_size=50_000)
    tmp_out.replace(output_path)

    elapsed = time.perf_counter() - t0
    size_mb = output_path.stat().st_size / (1024 * 1024)
    print(
        f"[build_panel] DONE in {elapsed:.1f}s -> {output_path} "
        f"(rows={len(panel):,}, cols={len(panel.columns)}, {size_mb:.1f} MB)",
        flush=True,
    )

    if isinstance(meta_path, str) and meta_path == "auto":
        meta_path = output_path.with_name(f"{output_path.stem}_meta.json")
    if meta_path is not None:
        meta_path = Path(meta_path)
        meta_path.parent.mkdir(parents=True, exist_ok=True)
        meta_payload = {
            "created_at": datetime.now().isoformat(timespec="seconds"),
            "elapsed_sec": round(elapsed, 2),
            "output_path": str(output_path),
            "file_size_mb": round(size_mb, 2),
            "n_rows": int(len(panel)),
            "n_tradeable_rows": int(panel["tradeable"].sum()),
            "n_unique_tickers": int(panel["ticker"].nunique()),
            "n_asofs": int(panel["asof"].nunique()),
            "asof_min": str(panel["asof"].min().date()),
            "asof_max": str(panel["asof"].max().date()),
            "max_cache_date": str(max_cache_date.date()),
            "buffer_bdays": int(buffer_bdays),
            "columns": list(panel.columns),
            **disc_meta,
        }
        meta_path.write_text(
            json.dumps(meta_payload, indent=2, ensure_ascii=False), encoding="utf-8"
        )

    return output_path


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Build weekly FMS selection research panel")
    ap.add_argument("--data-dir", default=str(REPO_ROOT / "data"))
    ap.add_argument("--output", default=str(DEFAULT_PANEL_PATH))
    ap.add_argument("--fx-cache", default=str(DEFAULT_FX_CACHE_PATH))
    ap.add_argument("--start-date", default=PANEL_START_DATE)
    ap.add_argument("--buffer-bdays", type=int, default=FORWARD_HORIZON_BUFFER_BDAYS)
    ap.add_argument("--workers", type=int, default=None)
    ap.add_argument("--ticker-limit", type=int, default=None)
    ap.add_argument("--no-fx-fetch", action="store_true")
    args = ap.parse_args(argv)

    build_research_panel(
        data_dir=Path(args.data_dir),
        output_path=Path(args.output),
        fx_cache_path=Path(args.fx_cache),
        start_date=args.start_date,
        buffer_bdays=args.buffer_bdays,
        allow_fx_fetch=not args.no_fx_fetch,
        workers=args.workers,
        ticker_limit=args.ticker_limit,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
