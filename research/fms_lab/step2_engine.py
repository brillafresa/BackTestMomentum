"""Vectorized cross-sectional evaluation engine for many score columns at once.

Semantics match Step 1 ``evaluate_formulas._evaluate_split_fast`` exactly (parity-tested):
  - input pre-sorted by ``(asof, ticker)``; ties broken by ticker ascending (stable order)
  - Spearman IC per day on rows where both score and target are finite (>= 10 rows),
    IR = mean / std(ddof=1)
  - Top-K on rows with finite ``fwd_ret_60d``; deciles ``floor(pos*10/n)`` ascending score
Adds Top-20 health metrics: weekly turnover, raw ``Vol60_Ann`` average, market mix.

Per day, all score columns are handled together in a ``(columns x rows)`` layout: one SIMD
argsort (made stable by re-sorting ``group_id * n + row`` keys for columns with ties) yields
average ranks, decile bins and the descending Top-K order.
"""

from __future__ import annotations

from concurrent.futures import Executor
import warnings
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy.stats import rankdata

from research.fms_lab import SUSTAINED_GAIN_MIN_RET
from research.fms_lab.evaluate_formulas import _bool_array_notna

MIN_IC_N = 10
N_DECILES = 10
TOPK = (20, 30)
TURNOVER_K = 20
REGION_BUCKETS = (("us", "USA"), ("kr", "KOR"), ("hk", "HKG"))
N_REGION_CODES = len(REGION_BUCKETS) + 1

# Stat order: r20, r40, r60, alpha60, win60, hs12, sustained
_STAT_COLS = (
    "fwd_ret_20d",
    "fwd_ret_40d",
    "fwd_ret_60d",
    "fwd_alpha_60d",
    "win_60d",
    "hs12_60d_num",
    "sustained_60d_num",
)
_N_STATS = len(_STAT_COLS)


def add_derived_targets(df: pd.DataFrame, *, inplace: bool = False) -> pd.DataFrame:
    """Add ``risk_adj_60d``, ``win_60d``, ``hs12_60d_num``, ``sustained_60d_num`` (Step 1 rules)."""
    out = df if inplace else df.copy()
    ret60 = out["fwd_ret_60d"].to_numpy(dtype=np.float64)
    mae = np.abs(out["mae_low_60d"].to_numpy(dtype=np.float64))
    mae_denom = np.where(np.isnan(mae), np.nan, np.maximum(mae, 0.05))
    out["risk_adj_60d"] = ret60 / mae_denom
    out["win_60d"] = np.where(np.isnan(ret60), np.nan, (ret60 > 0.0).astype(np.float64))
    hs_bool, hs_na = _bool_array_notna(out["hit_hs12_60d"])
    out["hs12_60d_num"] = np.where(hs_na, np.nan, hs_bool.astype(np.float64))
    if "sustained_gain_60d" in out.columns:
        su_bool, _ = _bool_array_notna(out["sustained_gain_60d"])
    else:
        su_bool = (ret60 >= SUSTAINED_GAIN_MIN_RET) & (~hs_bool)
    out["sustained_60d_num"] = np.where(np.isnan(ret60), np.nan, su_bool.astype(np.float64))
    return out


def _tie_bounds(new: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """First/last sorted position of each element's tie group along the last axis.

    ``new[..., p]`` is True where position ``p`` starts a new group of equal sorted values.
    """
    n = new.shape[-1]
    pos = np.arange(n)
    end = np.ones(new.shape, dtype=bool)
    end[..., :-1] = new[..., 1:]
    gs = np.maximum.accumulate(np.where(new, pos, 0), axis=-1)
    ge = np.flip(np.minimum.accumulate(np.flip(np.where(end, pos, n - 1), -1), axis=-1), -1)
    return gs, ge


def _new_group_flags(S: np.ndarray) -> np.ndarray:
    new = np.ones(S.shape, dtype=bool)
    new[..., 1:] = S[..., 1:] != S[..., :-1]
    return new


def _avg_ranks_1d(y: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    oy = np.argsort(y)
    gs, ge = _tie_bounds(_new_group_flags(y[oy]))
    ry = np.empty(len(y))
    ry[oy] = (gs + ge) / 2.0 + 1.0
    return ry, oy, gs, ge


class _DaySort:
    """Stable ascending order + NaN-aware average ranks of ``XT`` (m x n, NaN sorted last)."""

    __slots__ = ("XT", "asc", "S", "gs", "ge", "valid", "nvalid", "ranks", "clean", "dirty", "dR", "ss")

    def __init__(self, XT: np.ndarray) -> None:
        m, n = XT.shape
        self.XT = XT
        asc = np.argsort(XT, axis=1)
        S = np.take_along_axis(XT, asc, axis=1)
        new = _new_group_flags(S)
        tied = ~new[:, 1:].all(axis=1)
        if tied.any():
            gid = np.cumsum(new[tied], axis=1) - 1
            asc[tied] = np.sort(gid * n + asc[tied], axis=1) % n
        self.asc = asc
        self.S = S
        self.gs, self.ge = _tie_bounds(new)
        ranks = np.empty((m, n))
        np.put_along_axis(ranks, asc, (self.gs + self.ge) / 2.0 + 1.0, axis=1)
        self.ranks = ranks
        self.valid = ~np.isnan(XT)
        self.nvalid = self.valid.sum(axis=1)
        self.clean = np.flatnonzero(self.nvalid == n)
        self.dirty = np.flatnonzero((self.nvalid < n) & (self.nvalid >= MIN_IC_N))
        self.dR = ranks[self.clean] - (n + 1.0) / 2.0
        self.ss = (self.dR * self.dR).sum(axis=1)

    def descending(self) -> np.ndarray:
        """Score-descending order with ties by original row ascending; NaN positions last."""
        m, n = self.asc.shape
        p = np.arange(n)
        nv = self.nvalid[:, None]
        dpos = np.where(p < nv, nv - 1 - self.ge + (p - self.gs), p)
        desc = np.empty_like(self.asc)
        np.put_along_axis(desc, dpos, self.asc, axis=1)
        return desc


def _day_ic(ds: _DaySort, yv: np.ndarray) -> np.ndarray:
    """Spearman IC per column; target ranks are restricted to each column's valid rows."""
    n = len(yv)
    out = np.full(ds.XT.shape[0], np.nan)
    ry, oy, gs, ge = _avg_ranks_1d(yv)
    if ds.clean.size:
        dy = ry - (n + 1.0) / 2.0
        num = ds.dR @ dy
        den = np.sqrt(ds.ss * float(dy @ dy))
        ok = den > 1e-12
        out[ds.clean[ok]] = num[ok] / den[ok]
    if ds.dirty.size:
        V = ds.valid[ds.dirty]
        nj = ds.nvalid[ds.dirty][:, None]
        cpad = np.zeros((V.shape[0], n + 1))
        np.cumsum(V[:, oy], axis=1, out=cpad[:, 1:])
        before = cpad[:, gs]
        within = cpad[:, ge + 1] - before
        ry_sub = np.empty(V.shape)
        ry_sub[:, oy] = before + (within + 1.0) / 2.0
        mean = (nj + 1.0) / 2.0
        dx = np.where(V, ds.ranks[ds.dirty] - mean, 0.0)
        dy = np.where(V, ry_sub - mean, 0.0)
        num = (dx * dy).sum(axis=1)
        den = np.sqrt((dx * dx).sum(axis=1) * (dy * dy).sum(axis=1))
        ok = den > 1e-12
        out[ds.dirty[ok]] = num[ok] / den[ok]
    return out


def _masked_mean(vals: np.ndarray, ok: np.ndarray, axis: int) -> np.ndarray:
    cnt = ok.sum(axis=axis)
    tot = np.where(ok, vals, 0.0).sum(axis=axis)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(cnt > 0, tot / np.maximum(cnt, 1), np.nan)


def _nan_ic_stats(vals: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Column-wise mean and mean/std(ddof=1) over finite daily ICs (days x m)."""
    ok = np.isfinite(vals)
    cnt = ok.sum(axis=0)
    mean = _masked_mean(vals, ok, axis=0)
    dev = np.where(ok, vals - mean, 0.0)
    with np.errstate(invalid="ignore", divide="ignore"):
        sd = np.where(cnt > 1, np.sqrt((dev * dev).sum(axis=0) / np.maximum(cnt - 1, 1)), np.nan)
        ir = np.where(np.isfinite(sd) & (sd > 1e-12), mean / sd, np.nan)
    return mean, ir


def _day_deciles(
    ds: _DaySort, Tv: np.ndarray, Tv_ok: np.ndarray, dec_ids: np.ndarray
) -> Tuple[np.ndarray, ...]:
    """One day's means for deciles ``dec_ids`` (m x len(dec_ids) x 8), active mask, counts, bins.

    Columns with fewer than 10 valid rows are inactive. Bins follow Step 1
    ``floor(pos * 10 / n_valid)`` over the stable ascending order. Returned row bins are
    0-based decile numbers (-1 = unranked or not in ``dec_ids``).
    """
    m, n = ds.asc.shape
    nv = ds.nvalid
    n_out = len(dec_ids)
    active = nv >= N_DECILES
    q = np.arange(N_DECILES + 1)
    bounds = (q[None, :] * nv[:, None] + (N_DECILES - 1)) // N_DECILES
    cnt = np.diff(bounds, axis=1)[:, dec_ids]

    csum = np.zeros((m, n + 1))
    np.cumsum(np.where(np.isnan(ds.S), 0.0, ds.S), axis=1, out=csum[:, 1:])
    score_sum = np.diff(np.take_along_axis(csum, bounds, axis=1), axis=1)[:, dec_ids]

    lut = np.full(N_DECILES + 1, n_out, dtype=np.int64)
    lut[dec_ids] = np.arange(n_out)
    p = np.arange(n)
    nv_safe = np.maximum(nv, 1)[:, None]
    bin_sorted = lut[
        np.where((p < nv[:, None]) & active[:, None], (p * N_DECILES) // nv_safe, N_DECILES)
    ]
    slots = np.empty((m, n), dtype=np.int64)
    np.put_along_axis(slots, ds.asc, bin_sorted, axis=1)

    width = n_out + 1
    onehot = np.zeros((n, m * width))
    onehot[np.broadcast_to(p, (m, n)), slots + (np.arange(m) * width)[:, None]] = 1.0
    packed = np.concatenate([np.where(Tv_ok, Tv, 0.0), Tv_ok.astype(np.float64)], axis=1)
    agg = (onehot.T @ packed).reshape(m, width, 2 * _N_STATS)[:, :n_out]

    day_means = np.empty((m, n_out, _N_STATS + 1))
    with np.errstate(invalid="ignore", divide="ignore"):
        day_means[:, :, 0] = score_sum / cnt
        stat_cnt = agg[:, :, _N_STATS:]
        day_means[:, :, 1:] = np.where(
            stat_cnt > 0, agg[:, :, :_N_STATS] / np.maximum(stat_cnt, 1), np.nan
        )
    ext = np.append(dec_ids, -1)
    return day_means, active, cnt, ext[slots].astype(np.int8)


def _pooled_decile_medians(assign: np.ndarray, r60: np.ndarray) -> np.ndarray:
    """(m x 10) median ``fwd_ret_60d`` of rows pooled per decile; ``assign`` is (m x n_rows)."""
    o_r = np.argsort(r60, kind="stable")
    r_sorted = r60[o_r]
    out = np.full((assign.shape[0], N_DECILES), np.nan)
    for j in range(assign.shape[0]):
        a = assign[j][o_r]
        vals = r_sorted[np.argsort(a, kind="stable")]
        counts = np.bincount(a.astype(np.int64) + 1, minlength=N_DECILES + 1)
        start = int(counts[0])
        for qq in range(N_DECILES):
            length = int(counts[qq + 1])
            if length:
                mid = start + length // 2
                out[j, qq] = vals[mid] if length % 2 else 0.5 * (vals[mid - 1] + vals[mid])
            start += length
    return out


def evaluate_matrix(
    df: pd.DataFrame,
    X: np.ndarray,
    names: Sequence[str],
    splits: Sequence[str],
    *,
    with_topk: bool = True,
    full_deciles: bool = True,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Evaluate every column of ``X`` (aligned to ``df`` rows) per split.

    ``df`` must be sorted by ``(asof, ticker)`` and contain ``split``, the forward targets,
    the derived targets from :func:`add_derived_targets`, and (for health) ``region`` /
    ``Vol60_Ann``. Returns ``(summary, deciles)`` keyed by ``name`` / ``split``.
    ``full_deciles=False`` keeps only D1/D10 means (no pooled medians, no monotonicity rho).
    """
    return submit_matrix(
        None, df, X, names, splits, with_topk=with_topk, full_deciles=full_deciles
    )()


def submit_matrix(
    executor: Optional[Executor],
    df: pd.DataFrame,
    X: np.ndarray,
    names: Sequence[str],
    splits: Sequence[str],
    *,
    with_topk: bool = True,
    full_deciles: bool = True,
    n_chunks: int = 1,
) -> Callable[[], Tuple[pd.DataFrame, pd.DataFrame]]:
    """Schedule :func:`evaluate_matrix` as independent (split, column-chunk) tasks.

    With an ``executor`` the tasks run in its workers; the returned callable blocks and
    assembles ``(summary, deciles)``. Chunking only changes BLAS summation order (~1e-16).
    """
    X = np.asarray(X, dtype=np.float64)
    if X.ndim == 1:
        X = X[:, None]
    names = list(names)

    split_arr = df["split"].to_numpy()
    asof_all = df["asof"].to_numpy()
    T_all = np.column_stack([df[c].to_numpy(dtype=np.float64) for c in _STAT_COLS])
    radj_all = df["risk_adj_60d"].to_numpy(dtype=np.float64)
    extras: Dict[str, np.ndarray] = {}
    if with_topk:
        extras["ticker"] = pd.factorize(df["ticker"])[0].astype(np.int64)
        extras["vol"] = (
            df["Vol60_Ann"].to_numpy(dtype=np.float64)
            if "Vol60_Ann" in df.columns
            else np.full(len(df), np.nan)
        )
        region = (
            df["region"].astype(str).to_numpy() if "region" in df.columns else np.full(len(df), "")
        )
        codes = np.full(len(df), len(REGION_BUCKETS), dtype=np.int64)
        for b, (_, reg) in enumerate(REGION_BUCKETS):
            codes[region == reg] = b
        extras["region"] = codes

    n_chunks = max(1, min(n_chunks, len(names)))
    chunks = [c for c in np.array_split(np.arange(len(names)), n_chunks) if c.size]

    tasks: List[Tuple[Any, ...]] = []
    for sp in splits:
        idx = np.flatnonzero(split_arr == sp)
        if idx.size == 0:
            continue
        XsT = np.ascontiguousarray(X[idx].T)
        XsT[~np.isfinite(XsT)] = np.nan
        Ts, radj, asof = T_all[idx], radj_all[idx], asof_all[idx]
        ex = {k: v[idx] for k, v in extras.items()}
        for cols in chunks:
            tasks.append(
                ([names[c] for c in cols], sp, XsT[cols], Ts, radj, asof, ex, with_topk, full_deciles)
            )

    if executor is None:
        results = [_split_task(*t) for t in tasks]

        def _collect() -> Tuple[pd.DataFrame, pd.DataFrame]:
            return _assemble(results)

    else:
        futures = [executor.submit(_split_task, *t) for t in tasks]

        def _collect() -> Tuple[pd.DataFrame, pd.DataFrame]:
            return _assemble([f.result() for f in futures])

    return _collect


def _split_task(
    names: List[str],
    sp: str,
    XsT: np.ndarray,
    Ts: np.ndarray,
    radj: np.ndarray,
    asof: np.ndarray,
    extras: Dict[str, np.ndarray],
    with_topk: bool,
    full_deciles: bool,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return _evaluate_split(
            names, sp, XsT, Ts, radj, asof, extras, with_topk=with_topk, full_deciles=full_deciles
        )


def _assemble(
    results: List[Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]]
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    summary_rows: List[Dict[str, Any]] = []
    decile_rows: List[Dict[str, Any]] = []
    for s_rows, d_rows in results:
        summary_rows.extend(s_rows)
        decile_rows.extend(d_rows)
    return pd.DataFrame(summary_rows), pd.DataFrame(decile_rows)


def warmup() -> int:
    """No-op task so pool workers finish importing this module before real work arrives."""
    return 0


def _evaluate_split(
    names: List[str],
    sp: str,
    XsT: np.ndarray,
    Ts: np.ndarray,
    radj: np.ndarray,
    asof: np.ndarray,
    extras: Dict[str, np.ndarray],
    *,
    with_topk: bool,
    full_deciles: bool,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    m, n_rows = XsT.shape
    Ts_ok = np.isfinite(Ts)
    r20 = Ts[:, 0]
    r60 = Ts[:, 2]
    _, day_starts = np.unique(asof, return_index=True)
    day_ends = np.append(day_starts[1:], n_rows)
    n_days = len(day_starts)

    ic = np.full((3, n_days, m), np.nan)
    dec_ids = np.arange(N_DECILES) if full_deciles else np.array([0, N_DECILES - 1])
    n_dec = len(dec_ids)
    dec_sum = np.zeros((m, n_dec, _N_STATS + 1))
    dec_cnt = np.zeros((m, n_dec, _N_STATS + 1))
    dec_days = np.zeros((m, n_dec), dtype=np.int64)
    dec_obs = np.zeros((m, n_dec), dtype=np.int64)
    dec_assign = np.full((m, n_rows), -1, dtype=np.int8) if full_deciles else None

    if with_topk:
        tk_day = {k: np.full((n_days, m, _N_STATS), np.nan) for k in TOPK}
        tk_pool = {k: np.full((m, n_days, k, 3), np.nan) for k in TOPK}
        turnover = np.full((n_days, m), np.nan)
        vol_day = np.full((n_days, m), np.nan)
        mix_day = np.full((n_days, m, N_REGION_CODES), np.nan)
        prev_pad = -1 - np.arange(TURNOVER_K)
        cur_pad = -1001 - np.arange(TURNOVER_K)
        prev = np.broadcast_to(prev_pad, (m, TURNOVER_K)).copy()
        has_prev = np.zeros(m, dtype=bool)

    for d, (s_i, e_i) in enumerate(zip(day_starts, day_ends)):
        XdT = XsT[:, s_i:e_i]
        cache: Dict[bytes, _DaySort] = {}

        def _sorted(mask: np.ndarray) -> _DaySort:
            key = mask.tobytes()
            ds = cache.get(key)
            if ds is None:
                ds = _DaySort(XdT[:, mask])
                cache[key] = ds
            return ds

        for t, y in enumerate((r20[s_i:e_i], r60[s_i:e_i], radj[s_i:e_i])):
            y_ok = np.isfinite(y)
            if int(y_ok.sum()) >= MIN_IC_N:
                ic[t, d] = _day_ic(_sorted(y_ok), y[y_ok])

        m60 = np.isfinite(r60[s_i:e_i])
        if not m60.any():
            continue
        ds = _sorted(m60)
        rows_v = s_i + np.flatnonzero(m60)
        Tv = Ts[rows_v]
        Tv_ok = Ts_ok[rows_v]
        n = len(rows_v)
        nv = ds.nvalid
        has_any = nv > 0

        if with_topk:
            desc = ds.descending()
            for k in TOPK:
                kk = min(k, n)
                D = desc[:, :kk]
                pick = np.arange(kk)[None, :] < nv[:, None]
                Tg = Tv[D]
                stats = _masked_mean(Tg, Tv_ok[D] & pick[:, :, None], axis=1)
                tk_day[k][d, has_any] = stats[has_any]
                tk_pool[k][:, d, :kk] = np.where(pick[:, :, None], Tg[:, :, :3], np.nan)
            kk = min(TURNOVER_K, n)
            D20 = desc[:, :kk]
            pick = np.arange(kk)[None, :] < nv[:, None]
            n_pick = pick.sum(axis=1)
            cur = np.where(pick, extras["ticker"][rows_v][D20], cur_pad[:kk])
            both = np.sort(np.hstack([cur, prev]), axis=1)
            overlap = (both[:, 1:] == both[:, :-1]).sum(axis=1)
            upd = has_any & has_prev
            turnover[d, upd] = 1.0 - overlap[upd] / n_pick[upd]
            new_prev = np.where(pick, cur, prev_pad[:kk])
            prev[has_any] = np.hstack(
                [new_prev, np.broadcast_to(prev_pad[kk:], (m, TURNOVER_K - kk))]
            )[has_any]
            has_prev |= has_any
            vol = extras["vol"][rows_v][D20]
            vol_day[d, has_any] = _masked_mean(vol, pick & np.isfinite(vol), axis=1)[has_any]
            reg = extras["region"][rows_v][D20]
            for b in range(N_REGION_CODES):
                mix_day[d, has_any, b] = ((reg == b) & pick).sum(axis=1)[has_any] / n_pick[has_any]

        day_means, active, cnt, bins = _day_deciles(ds, Tv, Tv_ok, dec_ids)
        if active.any():
            fin = np.isfinite(day_means) & active[:, None, None]
            dec_sum += np.where(fin, day_means, 0.0)
            dec_cnt += fin
            dec_days += active[:, None]
            dec_obs += np.where(active[:, None], cnt, 0)
            if dec_assign is not None:
                dec_assign[:, rows_v] = bins

    ic20_m, ic20_ir = _nan_ic_stats(ic[0])
    ic60_m, ic60_ir = _nan_ic_stats(ic[1])
    icra_m, icra_ir = _nan_ic_stats(ic[2])
    with np.errstate(invalid="ignore", divide="ignore"):
        dec_mean = np.where(dec_cnt > 0, dec_sum / np.maximum(dec_cnt, 1), np.nan)
    dec_median = (
        _pooled_decile_medians(dec_assign, r60)
        if dec_assign is not None
        else np.full((m, N_DECILES), np.nan)
    )

    if with_topk:
        tk_mean = {k: np.nanmean(tk_day[k], axis=0) for k in TOPK}
        tk_med = {
            k: np.nanmedian(tk_pool[k].reshape(m, n_days * k, 3), axis=1) for k in TOPK
        }
        turnover_m = np.nanmean(turnover, axis=0)
        vol_m = np.nanmean(vol_day, axis=0)
        mix_m = np.nanmean(mix_day, axis=0)

    summary_rows: List[Dict[str, Any]] = []
    decile_rows: List[Dict[str, Any]] = []
    for j, name in enumerate(names):
        row: Dict[str, Any] = {
            "name": name,
            "split": sp,
            "n_dates": n_days,
            "avg_n_tradeable": round(float(n_rows / max(1, n_days)), 1),
            "ic_20d_mean": float(ic20_m[j]),
            "ic_20d_ir": float(ic20_ir[j]),
            "ic_60d_mean": float(ic60_m[j]),
            "ic_60d_ir": float(ic60_ir[j]),
            "ic_risk_adj_60d_mean": float(icra_m[j]),
            "ic_risk_adj_60d_ir": float(icra_ir[j]),
        }
        if with_topk:
            for k in TOPK:
                mn = tk_mean[k][j]
                md = tk_med[k][j]
                row.update(
                    {
                        f"top{k}_ret_20d_mean": float(mn[0]),
                        f"top{k}_ret_20d_median": float(md[0]),
                        f"top{k}_ret_40d_mean": float(mn[1]),
                        f"top{k}_ret_40d_median": float(md[1]),
                        f"top{k}_ret_60d_mean": float(mn[2]),
                        f"top{k}_ret_60d_median": float(md[2]),
                        f"top{k}_alpha_60d_mean": float(mn[3]),
                        f"top{k}_win_rate_60d": float(mn[4]),
                        f"top{k}_hit_hs12_60d": float(mn[5]),
                        f"top{k}_sustained_gain_60d": float(mn[6]),
                    }
                )

        dec_j: List[Dict[str, Any]] = []
        for qi, q in enumerate(dec_ids):
            if dec_days[j, qi] == 0:
                continue
            dm = dec_mean[j, qi]
            dec_j.append(
                {
                    "name": name,
                    "split": sp,
                    "decile": f"D{q + 1}",
                    "decile_num": int(q) + 1,
                    "n_dates": int(dec_days[j, qi]),
                    "n_obs": int(dec_obs[j, qi]),
                    "score_mean": float(dm[0]),
                    "fwd_ret_20d_mean": float(dm[1]),
                    "fwd_ret_40d_mean": float(dm[2]),
                    "fwd_ret_60d_mean": float(dm[3]),
                    "fwd_ret_60d_median": float(dec_median[j, q]),
                    "fwd_alpha_60d_mean": float(dm[4]),
                    "win_rate_60d": float(dm[5]),
                    "hit_hs12_60d_rate": float(dm[6]),
                    "sustained_gain_60d_rate": float(dm[7]),
                }
            )
        decile_rows.extend(dec_j)
        row.update(_decile_summary(dec_j))
        if not full_deciles:
            row["decile_monotonicity_rho"] = np.nan

        if with_topk:
            row["top20_weekly_turnover"] = float(turnover_m[j])
            row["top20_avg_vol60"] = float(vol_m[j])
            for b, (tag, _) in enumerate(REGION_BUCKETS):
                row[f"top20_{tag}_pct"] = float(mix_m[j, b])
            row["top20_other_pct"] = float(mix_m[j, len(REGION_BUCKETS)])
        summary_rows.append(row)
    return summary_rows, decile_rows


def _decile_summary(dec_rows: List[Dict[str, Any]]) -> Dict[str, float]:
    out = {"d10_minus_d1_ret_60d": np.nan, "decile_monotonicity_rho": np.nan}
    if len(dec_rows) < 2:
        return out
    nums = np.array([r["decile_num"] for r in dec_rows], dtype=np.float64)
    means = np.array([r["fwd_ret_60d_mean"] for r in dec_rows], dtype=np.float64)
    if 1 in nums and 10 in nums:
        out["d10_minus_d1_ret_60d"] = float(means[nums == 10][0] - means[nums == 1][0])
    ok = np.isfinite(means)
    if np.unique(means[ok]).size > 1:
        a = rankdata(nums[ok])
        b = rankdata(means[ok])
        a -= a.mean()
        b -= b.mean()
        out["decile_monotonicity_rho"] = float((a @ b) / np.sqrt((a @ a) * (b @ b)))
    return out
