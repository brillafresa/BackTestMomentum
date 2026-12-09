"""Memoized daily universe + FMS for long multi-formula backtests (opt-in, v1.21.0).

``build_fms_cache`` runs the *live* functions the Backtester calls every decision day —
``UniverseSimulator.get_valid_universe`` and ``FMSCalculator.calculate_fms_multi`` on the
as-of data map (bars ``<= date`` only) — once per business day for several formulas, and
stores the result as Parquet chunks. ``CachedFmsProvider`` replays them inside
``Backtester(fms_provider=...)``; held names outside the cached universe are scored live
(per-ticker FMS does not depend on panel composition).

Default runs never touch this module.
"""

from __future__ import annotations

import hashlib
import json
import logging
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import pandas as pd

from src.data.storage import StorageManager
from src.logic.analysis import FMSCalculator
from src.logic.universe import UniverseSimulator

logger = logging.getLogger(__name__)

MANIFEST_NAME = "manifest.json"
CHUNKS_DIR = "chunks"
UNIVERSE_DIR = "universe"
FRAME_COLUMNS = ("FMS", "FMS_RAW", "Tradeable", "Filter_Status")


def _master_list_sha(master_list: Sequence[str]) -> str:
    return hashlib.sha256("\n".join(sorted(master_list)).encode("utf-8")).hexdigest()[:16]


def _chunk_id(dates: Sequence[pd.Timestamp]) -> str:
    return f"{dates[0]:%Y%m%d}_{dates[-1]:%Y%m%d}"


def _safe_dir(formula_id: str) -> str:
    return formula_id.replace("/", "_")


def compute_day(
    date: pd.Timestamp,
    storage: StorageManager,
    universe_sim: UniverseSimulator,
    master_list: Sequence[str],
    formula_ids: Sequence[str],
    fx_usdkrw: Optional[pd.Series],
    fx_jpykrw: Optional[pd.Series],
    fx_hkdkrw: Optional[pd.Series],
) -> Tuple[List[str], Dict[str, pd.DataFrame]]:
    """Live universe + per-formula FMS frames for one decision day (as-of ``date``)."""
    universe = universe_sim.get_valid_universe(date, list(master_list))
    data_map: Dict[str, pd.DataFrame] = {}
    for t in universe:
        df = storage.load_data(t)
        if df is not None:
            sl = df[df.index <= date]
            if not sl.empty:
                data_map[t] = sl
    frames = FMSCalculator.calculate_fms_multi(
        data_map,
        fx_usdkrw=fx_usdkrw,
        fx_jpykrw=fx_jpykrw,
        fx_hkdkrw=fx_hkdkrw,
        formula_ids=formula_ids,
    )
    return universe, frames


def _frame_rows(date: pd.Timestamp, frame: pd.DataFrame) -> pd.DataFrame:
    if frame is None or frame.empty:
        return pd.DataFrame(columns=["date", "ticker", *FRAME_COLUMNS])
    out = pd.DataFrame(
        {
            "date": date,
            "ticker": frame.index.astype(str),
            "FMS": frame["FMS"].astype(float).to_numpy(),
            "FMS_RAW": (
                frame["FMS_RAW"].astype(float).to_numpy()
                if "FMS_RAW" in frame.columns
                else float("nan")
            ),
            "Tradeable": frame["Tradeable"].astype(bool).to_numpy(),
            "Filter_Status": frame["Filter_Status"].astype(str).to_numpy(),
        }
    )
    return out


def _chunk_paths(out_dir: Path, cid: str, formula_ids: Sequence[str]) -> Dict[str, Path]:
    paths = {UNIVERSE_DIR: out_dir / UNIVERSE_DIR / f"chunk_{cid}.parquet"}
    for fid in formula_ids:
        paths[fid] = out_dir / _safe_dir(fid) / f"chunk_{cid}.parquet"
    paths[CHUNKS_DIR] = out_dir / CHUNKS_DIR / f"chunk_{cid}.json"
    return paths


def _build_chunk(
    dates: Sequence[pd.Timestamp],
    out_dir: Path,
    storage: StorageManager,
    universe_sim: UniverseSimulator,
    master_list: Sequence[str],
    formula_ids: Sequence[str],
    fx: Tuple[Optional[pd.Series], Optional[pd.Series], Optional[pd.Series]],
) -> Dict[str, object]:
    t0 = time.perf_counter()
    cid = _chunk_id(dates)
    paths = _chunk_paths(out_dir, cid, formula_ids)
    uni_rows: List[pd.DataFrame] = []
    fid_rows: Dict[str, List[pd.DataFrame]] = {f: [] for f in formula_ids}
    for d in dates:
        universe, frames = compute_day(d, storage, universe_sim, master_list, formula_ids, *fx)
        uni_rows.append(pd.DataFrame({"date": d, "ticker": pd.Series(universe, dtype=str)}))
        for fid in formula_ids:
            fid_rows[fid].append(_frame_rows(d, frames.get(fid)))
    for fid in formula_ids:
        paths[fid].parent.mkdir(parents=True, exist_ok=True)
        pd.concat(fid_rows[fid], ignore_index=True).to_parquet(paths[fid], index=False)
    paths[UNIVERSE_DIR].parent.mkdir(parents=True, exist_ok=True)
    pd.concat(uni_rows, ignore_index=True).to_parquet(paths[UNIVERSE_DIR], index=False)
    elapsed = time.perf_counter() - t0
    paths[CHUNKS_DIR].parent.mkdir(parents=True, exist_ok=True)
    # Completion marker written last (resume skips chunks that have it).
    paths[CHUNKS_DIR].write_text(
        json.dumps(
            {"dates": [f"{d:%Y-%m-%d}" for d in dates], "elapsed_sec": round(elapsed, 2)}
        ),
        encoding="utf-8",
    )
    return {"chunk": cid, "n_dates": len(dates), "elapsed_sec": elapsed}


_WORKER: Dict[str, object] = {}


def _init_worker(data_dir, master_list, formula_ids, fx, out_dir) -> None:
    storage = StorageManager(data_dir=data_dir)
    _WORKER.update(
        storage=storage,
        universe_sim=UniverseSimulator(storage),
        master_list=list(master_list),
        formula_ids=list(formula_ids),
        fx=fx,
        out_dir=Path(out_dir),
    )


def _worker_chunk(dates: Sequence[pd.Timestamp]) -> Dict[str, object]:
    w = _WORKER
    return _build_chunk(
        dates,
        w["out_dir"],
        w["storage"],
        w["universe_sim"],
        w["master_list"],
        w["formula_ids"],
        w["fx"],
    )


def build_fms_cache(
    *,
    data_dir: str,
    master_list: Sequence[str],
    start: pd.Timestamp,
    end: pd.Timestamp,
    formula_ids: Sequence[str],
    out_dir: Path,
    fx_usdkrw: Optional[pd.Series],
    fx_jpykrw: Optional[pd.Series],
    fx_hkdkrw: Optional[pd.Series],
    n_workers: int = 1,
    chunk_days: int = 20,
    universe_sim_factory=None,
) -> Dict[str, object]:
    """Build (or resume) the cache for business days ``start..end``; returns the manifest."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    fids = list(formula_ids)
    dates = list(pd.bdate_range(pd.Timestamp(start), pd.Timestamp(end)))
    chunks = [dates[i : i + chunk_days] for i in range(0, len(dates), chunk_days)]
    sha = _master_list_sha(master_list)

    mpath = out_dir / MANIFEST_NAME
    prev: Optional[Dict[str, object]] = None
    if mpath.exists():
        prev = json.loads(mpath.read_text(encoding="utf-8"))
        if prev.get("master_list_sha") != sha or prev.get("formula_ids") != fids:
            raise ValueError(
                f"Existing cache at {out_dir} was built for a different master list / formulas"
            )

    else:
        # Written up front so an interrupted build still guards its resume.
        mpath.write_text(
            json.dumps({"formula_ids": fids, "master_list_sha": sha, "status": "building"}, indent=2),
            encoding="utf-8",
        )

    todo = [
        c for c in chunks if not _chunk_paths(out_dir, _chunk_id(c), fids)[CHUNKS_DIR].exists()
    ]
    skipped = len(chunks) - len(todo)
    logger.info(
        "fms_cache start: out=%s dates=%d chunks_total=%d skipped=%d todo=%d workers=%d",
        out_dir, len(dates), len(chunks), skipped, len(todo), n_workers,
    )
    fx = (fx_usdkrw, fx_jpykrw, fx_hkdkrw)
    t0 = time.perf_counter()
    done = 0
    if todo and n_workers <= 1:
        storage = StorageManager(data_dir=data_dir)
        usim = universe_sim_factory(storage) if universe_sim_factory else UniverseSimulator(storage)
        for c in todo:
            info = _build_chunk(c, out_dir, storage, usim, master_list, fids, fx)
            done += 1
            logger.info("fms_cache chunk %s done (%d/%d) %.1fs", info["chunk"], done, len(todo), info["elapsed_sec"])
    elif todo:
        with ProcessPoolExecutor(
            max_workers=n_workers,
            initializer=_init_worker,
            initargs=(data_dir, list(master_list), fids, fx, str(out_dir)),
        ) as ex:
            futs = {ex.submit(_worker_chunk, c): _chunk_id(c) for c in todo}
            failed: List[Tuple[str, str]] = []
            for f in as_completed(futs):
                cid = futs[f]
                try:
                    info = f.result()
                except Exception as exc:
                    failed.append((cid, repr(exc)))
                    logger.error(
                        "fms_cache chunk %s FAILED (%d failed) | wall %.0fs: %r",
                        cid, len(failed), time.perf_counter() - t0, exc,
                    )
                    continue
                done += 1
                logger.info(
                    "fms_cache chunk %s done (%d/%d, total %d/%d) %.1fs | wall %.0fs",
                    info["chunk"], done, len(todo), skipped + done, len(chunks),
                    info["elapsed_sec"], time.perf_counter() - t0,
                )
            if failed:
                raise RuntimeError(f"fms_cache had {len(failed)} failed chunks: {failed[:5]}")

    # Union coverage with any prior manifest so extend/resume does not shrink start/end.
    cov_start = pd.Timestamp(dates[0]) if dates else None
    cov_end = pd.Timestamp(dates[-1]) if dates else None
    if prev:
        if prev.get("start"):
            ps = pd.Timestamp(str(prev["start"]))
            cov_start = ps if cov_start is None else min(ps, cov_start)
        if prev.get("end"):
            pe = pd.Timestamp(str(prev["end"]))
            cov_end = pe if cov_end is None else max(pe, cov_end)
    n_cov = (
        len(pd.bdate_range(cov_start, cov_end))
        if cov_start is not None and cov_end is not None
        else 0
    )
    manifest = {
        "start": f"{cov_start:%Y-%m-%d}" if cov_start is not None else None,
        "end": f"{cov_end:%Y-%m-%d}" if cov_end is not None else None,
        "n_dates": n_cov,
        "formula_ids": fids,
        "master_list_size": len(master_list),
        "master_list_sha": sha,
        "data_dir": str(data_dir),
        "chunk_days": chunk_days,
        "chunks_total": len(chunks),
        "chunks_built": len(todo),
        "chunks_skipped": skipped,
        "build_wall_sec": round(time.perf_counter() - t0, 2),
        "status": "complete",
    }
    mpath.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def ensure_fms_cache_coverage(
    out_dir: Path,
    *,
    data_dir: str,
    master_list: Sequence[str],
    start: pd.Timestamp,
    end: pd.Timestamp,
    formula_ids: Optional[Sequence[str]] = None,
    fx_usdkrw: Optional[pd.Series] = None,
    fx_jpykrw: Optional[pd.Series] = None,
    fx_hkdkrw: Optional[pd.Series] = None,
    n_workers: int = 1,
    chunk_days: Optional[int] = None,
    universe_sim_factory=None,
) -> Dict[str, object]:
    """Build any missing chunks so ``out_dir`` covers business days ``start..end``.

    Reuses existing chunks (resume). Formula ids default to the on-disk manifest
    (or ``[alive_pullback_v5]`` when creating a new cache).
    """
    from src.logic.fms_features import PRODUCTION_FORMULA_ID

    out_dir = Path(out_dir)
    mpath = out_dir / MANIFEST_NAME
    manifest = None
    if mpath.exists():
        manifest = json.loads(mpath.read_text(encoding="utf-8"))

    if formula_ids is not None:
        fids = list(formula_ids)
    elif manifest is not None:
        fids = list(manifest["formula_ids"])
    else:
        fids = [PRODUCTION_FORMULA_ID]
    cd = (
        int(chunk_days)
        if chunk_days is not None
        else int(manifest.get("chunk_days", 20) if manifest is not None else 20)
    )
    # Pin chunk grid to existing cache origin (or requested start). Sub-window
    # ensures (e.g. YTD) must not re-slice from a later start or file names diverge
    # and every chunk looks "missing" despite date coverage already on disk.
    req_start = pd.Timestamp(start).normalize()
    req_end = pd.Timestamp(end).normalize()
    grid_start = req_start
    if manifest is not None and manifest.get("start"):
        grid_start = min(pd.Timestamp(str(manifest["start"])).normalize(), req_start)
    if grid_start < req_start:
        logger.info(
            "fms_cache ensure: align chunk grid from origin %s (request start was %s)",
            grid_start.date(),
            req_start.date(),
        )
    return build_fms_cache(
        data_dir=data_dir,
        master_list=master_list,
        start=grid_start,
        end=req_end,
        formula_ids=fids,
        out_dir=out_dir,
        fx_usdkrw=fx_usdkrw,
        fx_jpykrw=fx_jpykrw,
        fx_hkdkrw=fx_hkdkrw,
        n_workers=n_workers,
        chunk_days=cd,
        universe_sim_factory=universe_sim_factory,
    )


def _read_chunks(paths: Iterable[Path], start: Optional[pd.Timestamp], end: Optional[pd.Timestamp]) -> pd.DataFrame:
    parts = []
    for p in sorted(paths):
        cid = p.stem.replace("chunk_", "")
        c0, c1 = (pd.Timestamp(x) for x in cid.split("_"))
        if (start is not None and c1 < start) or (end is not None and c0 > end):
            continue
        parts.append(pd.read_parquet(p))
    if not parts:
        return pd.DataFrame()
    df = pd.concat(parts, ignore_index=True)
    df["date"] = pd.to_datetime(df["date"])
    if start is not None:
        df = df.loc[df["date"] >= start]
    if end is not None:
        df = df.loc[df["date"] <= end]
    return df


class CachedFmsProvider:
    """Replay cached universe + FMS for one formula inside ``Backtester(fms_provider=...)``.

    When ``data_dir`` + ``master_list`` are provided (default expectation for lab
    runners), missing coverage for ``start..end`` is built via
    ``ensure_fms_cache_coverage`` before load, and mid-run date misses auto-extend
    the on-disk cache then merge into memory — never raise solely for a gap.
    """

    def __init__(
        self,
        cache_dir: Path,
        formula_id: str,
        *,
        start: Optional[pd.Timestamp] = None,
        end: Optional[pd.Timestamp] = None,
        data_dir: Optional[str] = None,
        master_list: Optional[Sequence[str]] = None,
        fx_usdkrw: Optional[pd.Series] = None,
        fx_jpykrw: Optional[pd.Series] = None,
        fx_hkdkrw: Optional[pd.Series] = None,
        n_workers: int = 1,
        chunk_days: Optional[int] = None,
        auto_build: bool = True,
        universe_subdir: str = UNIVERSE_DIR,
        extra_columns: Sequence[str] = (),
    ):
        self.cache_dir = Path(cache_dir)
        self.formula_id = formula_id
        self.universe_subdir = str(universe_subdir or UNIVERSE_DIR)
        self.extra_columns: Tuple[str, ...] = tuple(
            dict.fromkeys(c for c in extra_columns if c not in FRAME_COLUMNS)
        )
        self._loaded_columns: set = set(FRAME_COLUMNS)
        self._want_start = (
            pd.Timestamp(start).normalize() if start is not None else None
        )
        self._want_end = pd.Timestamp(end).normalize() if end is not None else None
        self._data_dir = data_dir
        self._master_list = list(master_list) if master_list is not None else None
        self._fx_usdkrw = fx_usdkrw
        self._fx_jpykrw = fx_jpykrw
        self._fx_hkdkrw = fx_hkdkrw
        self._n_workers = int(n_workers)
        self._chunk_days = (
            int(chunk_days) if chunk_days is not None else None
        )
        self._auto_build = bool(auto_build) and self._can_auto_build()
        self.fallback_calls = 0
        self.extend_builds = 0

        if self._auto_build and self._want_start is not None and self._want_end is not None:
            self._ensure_range(self._want_start, self._want_end)

        self._load_window(self._want_start, self._want_end)

    def supports_entry_gate(self, gate_id: str) -> bool:
        """Return True iff loaded cache frames supply every column required by ``gate_id``."""
        from src.logic.entry_gate import GATE_NONE, GATE_REQUIRED_COLUMNS

        if gate_id in (GATE_NONE, "", None):
            return True
        req = GATE_REQUIRED_COLUMNS.get(gate_id)
        if req is None:
            return False
        return all(c in self._loaded_columns for c in req)

    def _can_auto_build(self) -> bool:
        return bool(self._data_dir) and bool(self._master_list)

    def _ensure_range(self, start: pd.Timestamp, end: pd.Timestamp) -> None:
        logger.info(
            "fms_cache ensure coverage %s → %s under %s",
            pd.Timestamp(start).date(),
            pd.Timestamp(end).date(),
            self.cache_dir,
        )
        ensure_fms_cache_coverage(
            self.cache_dir,
            data_dir=str(self._data_dir),
            master_list=list(self._master_list or []),
            start=pd.Timestamp(start),
            end=pd.Timestamp(end),
            fx_usdkrw=self._fx_usdkrw,
            fx_jpykrw=self._fx_jpykrw,
            fx_hkdkrw=self._fx_hkdkrw,
            n_workers=self._n_workers,
            chunk_days=self._chunk_days,
        )
        self.extend_builds += 1

    def _load_window(
        self,
        start: Optional[pd.Timestamp],
        end: Optional[pd.Timestamp],
    ) -> None:
        mpath = self.cache_dir / MANIFEST_NAME
        if not mpath.exists():
            raise FileNotFoundError(
                f"FMS cache manifest missing at {mpath}; pass data_dir+master_list "
                "so CachedFmsProvider can auto-build, or run build_fms_cache first"
            )
        manifest = json.loads(mpath.read_text(encoding="utf-8"))
        if self.formula_id not in manifest["formula_ids"]:
            raise ValueError(
                f"formula {self.formula_id!r} not in cache {manifest['formula_ids']}"
            )
        self.manifest = manifest
        s = pd.Timestamp(start).normalize() if start is not None else None
        e = pd.Timestamp(end).normalize() if end is not None else None

        self._dates: set = set()
        chunks_dir = self.cache_dir / CHUNKS_DIR
        if chunks_dir.exists():
            for jp in chunks_dir.glob("chunk_*.json"):
                for d in json.loads(jp.read_text(encoding="utf-8"))["dates"]:
                    ts = pd.Timestamp(d).normalize()
                    if (s is None or ts >= s) and (e is None or ts <= e):
                        self._dates.add(ts)

        uni = _read_chunks((self.cache_dir / self.universe_subdir).glob("chunk_*.parquet"), s, e)
        self._universe: Dict[pd.Timestamp, List[str]] = {}
        if len(uni):
            for d, g in uni.groupby("date", sort=False):
                self._universe[pd.Timestamp(d).normalize()] = g["ticker"].tolist()
        rows = _read_chunks(
            (self.cache_dir / _safe_dir(self.formula_id)).glob("chunk_*.parquet"), s, e
        )
        self._frames: Dict[pd.Timestamp, pd.DataFrame] = {}
        if len(rows):
            rows["Tradeable"] = rows["Tradeable"].astype(bool)
            keep_cols = [
                c for c in (*FRAME_COLUMNS, *self.extra_columns) if c in rows.columns
            ]
            self._loaded_columns.update(keep_cols)
            for d, g in rows.groupby("date", sort=False):
                frame = g.drop_duplicates(subset=["ticker"], keep="last").set_index(
                    "ticker"
                )[keep_cols]
                self._frames[pd.Timestamp(d).normalize()] = frame
        elif isinstance(manifest.get("extra_columns"), list):
            self._loaded_columns.update(
                c for c in self.extra_columns if c in manifest["extra_columns"]
            )

    def _merge_window(self, start: pd.Timestamp, end: pd.Timestamp) -> None:
        """Reload ``start..end`` from disk into the in-memory maps (after ensure)."""
        s, e = pd.Timestamp(start).normalize(), pd.Timestamp(end).normalize()
        for jp in (self.cache_dir / CHUNKS_DIR).glob("chunk_*.json"):
            for d in json.loads(jp.read_text(encoding="utf-8"))["dates"]:
                ts = pd.Timestamp(d).normalize()
                if s <= ts <= e:
                    self._dates.add(ts)
        uni = _read_chunks((self.cache_dir / self.universe_subdir).glob("chunk_*.parquet"), s, e)
        if len(uni):
            for d, g in uni.groupby("date", sort=False):
                self._universe[pd.Timestamp(d).normalize()] = g["ticker"].tolist()
        rows = _read_chunks(
            (self.cache_dir / _safe_dir(self.formula_id)).glob("chunk_*.parquet"), s, e
        )
        if len(rows):
            rows["Tradeable"] = rows["Tradeable"].astype(bool)
            keep_cols = [
                c for c in (*FRAME_COLUMNS, *self.extra_columns) if c in rows.columns
            ]
            self._loaded_columns.update(keep_cols)
            for d, g in rows.groupby("date", sort=False):
                frame = g.drop_duplicates(subset=["ticker"], keep="last").set_index(
                    "ticker"
                )[keep_cols]
                self._frames[pd.Timestamp(d).normalize()] = frame
        mpath = self.cache_dir / MANIFEST_NAME
        if mpath.exists():
            self.manifest = json.loads(mpath.read_text(encoding="utf-8"))

    def _check(self, date: pd.Timestamp) -> pd.Timestamp:
        ts = pd.Timestamp(date).normalize()
        if ts in self._dates:
            return ts
        if not self._auto_build:
            raise KeyError(f"FMS cache miss for {ts.date()} ({self.cache_dir})")
        end = self._want_end.normalize() if self._want_end is not None else ts
        if end < ts:
            end = ts
        logger.warning(
            "FMS cache miss for %s — auto-building through %s",
            ts.date(),
            end.date(),
        )
        self._ensure_range(ts, end)
        self._merge_window(ts, end)
        if ts not in self._dates:
            raise KeyError(
                f"FMS cache still missing {ts.date()} after auto-build ({self.cache_dir})"
            )
        return ts

    def universe(self, date: pd.Timestamp) -> List[str]:
        return list(self._universe.get(self._check(date), []))

    def fms_frame(
        self,
        date: pd.Timestamp,
        data_map: Dict[str, pd.DataFrame],
        *,
        fx_usdkrw: Optional[pd.Series] = None,
        fx_jpykrw: Optional[pd.Series] = None,
        fx_hkdkrw: Optional[pd.Series] = None,
    ) -> pd.DataFrame:
        ts = self._check(date)
        cached = self._frames.get(ts)
        if self.universe_subdir != UNIVERSE_DIR:
            # Superset cache with subset universe mask: keep only tickers in data_map
            # (subset universe + currently held positions) that exist in cached frame.
            # Any ticker in ``uni`` was already evaluated during superset cache build;
            # only out-of-universe held names missing from the superset need live fallback.
            uni = set(self._universe.get(ts, []))
            wanted = set(data_map.keys())
            if cached is not None and len(cached):
                cached_sub = cached.loc[cached.index.isin(wanted)]
            else:
                cached_sub = None
            cached_tickers = (
                set(cached_sub.index)
                if cached_sub is not None and len(cached_sub)
                else set()
            )
            extras = [t for t in data_map if t not in uni and t not in cached_tickers]
            parts = [cached_sub] if cached_sub is not None and len(cached_sub) else []
        else:
            uni = set(self._universe.get(ts, []))
            extras = [t for t in data_map if t not in uni]
            parts = [cached] if cached is not None and len(cached) else []
        if extras:
            self.fallback_calls += 1
            live = FMSCalculator.calculate_fms(
                {t: data_map[t] for t in extras},
                fx_usdkrw=fx_usdkrw,
                fx_jpykrw=fx_jpykrw,
                fx_hkdkrw=fx_hkdkrw,
                formula_id=self.formula_id,
            )
            if len(live):
                if "FMS_RAW" not in live.columns:
                    live = live.assign(FMS_RAW=float("nan"))
                live_cols = [
                    c for c in (*FRAME_COLUMNS, *self.extra_columns) if c in live.columns
                ]
                parts.append(live[live_cols])
        if not parts:
            return pd.DataFrame()
        out = pd.concat(parts) if len(parts) > 1 else parts[0].copy()
        if out.index.has_duplicates:
            out = out[~out.index.duplicated(keep="last")]
        out["Tradeable"] = out["Tradeable"].astype(bool)
        return out.sort_values("FMS", ascending=False)
