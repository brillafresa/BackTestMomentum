"""Step 3B: profile live decision-day cost on real data (read-only; no engine writes).

Times ``UniverseSimulator.get_valid_universe`` and ``FMSCalculator.calculate_fms_multi``
(production only vs all four formulas) on a few spread-out business days and prints a
cache-build estimate for ``build_fms_cache``.

    python -m research.fms_lab.profile_step3b --dates 2018-01-02 2020-03-16 2022-06-15 2024-06-14 2026-08-03
"""

from __future__ import annotations

import argparse
import cProfile
import io
import json
import pstats
import time
from pathlib import Path
from typing import Dict, List, Sequence

import pandas as pd

from src.data.fx_loader import load_fx_for_fms
from src.data.loader import SymbolLoader
from src.data.storage import StorageManager
from src.logic.analysis import FMSCalculator
from src.logic.fms_features import PRODUCTION_FORMULA_ID
from src.logic.fms_lab.formulas_step25 import STEP25_FORMULA_IDS
from src.logic.universe import UniverseSimulator
from src.main import prepare_data

ALL_FORMULAS = (PRODUCTION_FORMULA_ID, *STEP25_FORMULA_IDS)
DEFAULT_DATES = ("2018-01-02", "2020-03-16", "2022-06-15", "2024-06-14", "2026-08-03")


def load_master_list(storage: StorageManager) -> List[str]:
    master = SymbolLoader(".").get_master_list()
    return sorted(prepare_data(master, storage, fetch=False))


def profile_days(dates: Sequence[str], *, data_dir: str = "data", top: int = 25) -> Dict[str, object]:
    storage = StorageManager(data_dir)
    t0 = time.perf_counter()
    master = load_master_list(storage)
    fx = load_fx_for_fms()
    t_master = time.perf_counter() - t0
    usim = UniverseSimulator(storage)

    rows = []
    prof = cProfile.Profile()
    for i, ds in enumerate(dates):
        d = pd.Timestamp(ds)
        t1 = time.perf_counter()
        if i > 0:
            prof.enable()
        universe = usim.get_valid_universe(d, master)
        t2 = time.perf_counter()
        data_map = {}
        for t in universe:
            df = storage.load_data(t)
            if df is not None:
                sl = df[df.index <= d]
                if not sl.empty:
                    data_map[t] = sl
        t3 = time.perf_counter()
        FMSCalculator.calculate_fms_multi(
            data_map, fx_usdkrw=fx[0], fx_jpykrw=fx[1], fx_hkdkrw=fx[2],
            formula_ids=(PRODUCTION_FORMULA_ID,),
        )
        t4 = time.perf_counter()
        frames = FMSCalculator.calculate_fms_multi(
            data_map, fx_usdkrw=fx[0], fx_jpykrw=fx[1], fx_hkdkrw=fx[2],
            formula_ids=ALL_FORMULAS,
        )
        t5 = time.perf_counter()
        if i > 0:
            prof.disable()
        rows.append(
            {
                "date": ds,
                "universe_n": len(universe),
                "universe_sec": round(t2 - t1, 2),
                "slice_sec": round(t3 - t2, 2),
                "fms_prod_sec": round(t4 - t3, 2),
                "fms_all4_sec": round(t5 - t4, 2),
                "prod_rows": len(frames[PRODUCTION_FORMULA_ID]),
                "first_call": i == 0,
            }
        )
        print(json.dumps(rows[-1]), flush=True)

    s = io.StringIO()
    pstats.Stats(prof, stream=s).sort_stats("cumulative").print_stats(top)
    warm = [r for r in rows if not r["first_call"]] or rows
    per_day = sum(r["universe_sec"] + r["slice_sec"] + r["fms_all4_sec"] for r in warm) / len(warm)
    n_days = len(pd.bdate_range("2018-01-01", rows[-1]["date"]))
    return {
        "master_n": len(master),
        "master_load_sec": round(t_master, 1),
        "rows": rows,
        "warm_sec_per_day_all4": round(per_day, 2),
        "n_bdays_2018_to_last": n_days,
        "est_serial_hours": round(per_day * n_days / 3600, 2),
        "profile": s.getvalue(),
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dates", nargs="+", default=list(DEFAULT_DATES))
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--out", default="logs/fms_lab/step3b_backtest/profile.json")
    args = ap.parse_args(argv)
    res = profile_days(args.dates, data_dir=args.data_dir)
    print(res["profile"])
    print({k: v for k, v in res.items() if k not in ("profile", "rows")})
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({k: v for k, v in res.items() if k != "profile"}, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
