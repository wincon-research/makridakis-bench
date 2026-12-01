import multiprocessing as mp
import os
import warnings
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
from statsforecast import StatsForecast
from statsforecast.models import (
    AutoETS, DynamicOptimizedTheta, AutoCES, AutoMFLES
)
from stat_extra import exact_theta_predict, damped_holt_predict, damped_rwd_predict

warnings.filterwarnings("ignore")

SF_RAW_COLS = ["DynamicOptimizedTheta", "AutoETS", "CES", "AutoMFLES"]
SF_LOG_COLS = ["DynamicOptimizedTheta", "AutoETS", "AutoMFLES"]


def _build_sf_raw(m: int, h: int):
    decomp = "multiplicative" if m > 1 else "additive"
    return [
        DynamicOptimizedTheta(season_length=m, decomposition_type=decomp),
        AutoETS(season_length=m),
        AutoCES(season_length=m),
        AutoMFLES(
            season_length=m if m > 1 else None,
            test_size=min(h, 6 if m == 12 else 4),
            n_windows=2,
            metric="smape",
        ),
    ]


def _build_sf_log(m: int, h: int):
    return [
        DynamicOptimizedTheta(season_length=m, decomposition_type="additive"),
        AutoETS(season_length=m),
        AutoMFLES(
            season_length=m if m > 1 else None,
            test_size=min(h, 6 if m == 12 else 4),
            n_windows=2,
            metric="mae",
        ),
    ]


def _warmup_jit_once():
    """Compile Numba kernels once in parent before fork so workers inherit compiled machine code via COW."""
    os.environ["OMP_NUM_THREADS"] = "1"
    y_dummy = np.linspace(100.0, 140.0, 28) + 5.0 * np.sin(np.arange(28))
    for wm, wh in [(12, 6), (1, 4)]:
        df_w = pd.DataFrame({"unique_id": ["w"] * 28, "ds": list(range(1, 29)), "y": y_dummy})
        StatsForecast(models=_build_sf_raw(wm, wh), freq=1, n_jobs=1).forecast(df=df_w, h=wh)
        StatsForecast(models=_build_sf_log(wm, wh), freq=1, n_jobs=1).forecast(df=df_w, h=wh)
    exact_theta_predict(y_dummy, 12, 6, use_log=True)
    damped_holt_predict(y_dummy, 12, 6, use_log=False, use_l1=True)


def _worker_chunk(args):
    os.environ["OMP_NUM_THREADS"] = "1"
    warnings.filterwarnings("ignore")
    chunk_items, m, h = args
    if not chunk_items:
        return {}

    recs_raw = []
    recs_log = []
    meta = {}
    for idx, sid, y_list in chunk_items:
        y = np.asarray(y_list, dtype=np.float64)
        meta[sid] = (idx, y)
        ly = np.log(np.maximum(y, 1e-8))
        for t, (vr, vl) in enumerate(zip(y, ly)):
            recs_raw.append({"unique_id": sid, "ds": t + 1, "y": float(vr)})
            recs_log.append({"unique_id": sid, "ds": t + 1, "y": float(vl)})

    df_raw = pd.DataFrame(recs_raw)
    df_log = pd.DataFrame(recs_log)

    out_raw = StatsForecast(models=_build_sf_raw(m, h), freq=1, n_jobs=1).forecast(df=df_raw, h=h)
    out_log = StatsForecast(models=_build_sf_log(m, h), freq=1, n_jobs=1).forecast(df=df_log, h=h)

    gr_map = {sid: g.sort_values("ds") for sid, g in out_raw.groupby("unique_id", sort=False)}
    gl_map = {sid: g.sort_values("ds") for sid, g in out_log.groupby("unique_id", sort=False)}

    res = {}
    for sid, (idx, y_hist) in meta.items():
        fallback = np.full(h, y_hist[-1], dtype=np.float64)
        floor = 1e-4 * float(np.min(y_hist))
        cap = 50.0 * float(np.max(y_hist))
        preds_i = {}

        gr = gr_map[sid]
        for col in SF_RAW_COLS:
            pr = gr[col].to_numpy(dtype=np.float64)
            if not np.all(np.isfinite(pr)):
                pr = fallback.copy()
            preds_i[f"sf_raw_{col}"] = np.clip(pr, floor, cap)

        gl = gl_map[sid]
        for col in SF_LOG_COLS:
            pl_log = gl[col].to_numpy(dtype=np.float64)
            if not np.all(np.isfinite(pl_log)):
                pl = fallback.copy()
            else:
                pl = np.exp(np.clip(pl_log, np.log(floor), np.log(cap)))
            preds_i[f"sf_log_{col}"] = pl

        preds_i["exact_theta_log"] = exact_theta_predict(y_hist, m, h, use_log=True)
        preds_i["exact_theta_raw"] = exact_theta_predict(y_hist, m, h, use_log=False)
        preds_i["damped_holt_raw_l1"] = damped_holt_predict(y_hist, m, h, use_log=False, use_l1=True)
        preds_i["damped_holt_log_l2"] = damped_holt_predict(y_hist, m, h, use_log=True, use_l1=False)
        preds_i["damped_rwd_raw_92"] = damped_rwd_predict(y_hist, m, h, use_log=False, phi=0.92)
        res[idx] = preds_i

    return res


def compute_all_statistical_forecasts(rows, n_workers: int = 8):
    _warmup_jit_once()

    all_stat_names = (
        [f"sf_raw_{c}" for c in SF_RAW_COLS]
        + [f"sf_log_{c}" for c in SF_LOG_COLS]
        + [
            "exact_theta_log",
            "exact_theta_raw",
            "damped_holt_raw_l1",
            "damped_holt_log_l2",
            "damped_rwd_raw_92",
        ]
    )
    preds_by_model = {m: [None] * len(rows) for m in all_stat_names}

    groups = {}
    for idx, r in enumerate(rows):
        key = (str(r.get("frequency", "OTHER")), max(1, int(r.get("season_length", 1))), int(r["horizon"]))
        groups.setdefault(key, []).append((idx, str(r["series_id"]), r["y"]))

    tasks = []
    for (_freq, m, h), items in sorted(groups.items()):
        chunk_size = max(1, (len(items) + n_workers - 1) // n_workers)
        for c in range(0, len(items), chunk_size):
            tasks.append((items[c:c + chunk_size], m, h))

    ctx = mp.get_context("fork")
    with ProcessPoolExecutor(max_workers=n_workers, mp_context=ctx) as ex:
        for chunk_res in ex.map(_worker_chunk, tasks):
            for idx, p_dict in chunk_res.items():
                for mname, arr in p_dict.items():
                    preds_by_model[mname][idx] = arr

    return preds_by_model
