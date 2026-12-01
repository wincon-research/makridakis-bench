import warnings
warnings.filterwarnings("ignore")

import multiprocessing as mp
import numpy as np
import pandas as pd
from statsforecast import StatsForecast
from statsforecast.models import (
    AutoETS, AutoTheta, DynamicOptimizedTheta, AutoARIMA, SeasonalNaive
)


def weighted_median(values: np.ndarray, weights: np.ndarray) -> float:
    values = np.asarray(values, dtype=np.float64)
    weights = np.asarray(weights, dtype=np.float64)
    order = np.argsort(values)
    v_sorted = values[order]
    w_sorted = weights[order]
    cum_w = np.cumsum(w_sorted)
    idx = np.searchsorted(cum_w, 0.5 * cum_w[-1])
    return float(v_sorted[min(idx, len(v_sorted) - 1)])


def centered_seasonal_ma(y_log: np.ndarray, s: int) -> np.ndarray:
    """
    Exact 2xS centered moving average that annihilates 100% of period-S seasonality
    regardless of waveform asymmetry, with local cycle-mean slope padding at boundaries.
    """
    n = len(y_log)
    if s <= 1 or n < s:
        win = min(n, 7)
        return pd.Series(y_log).rolling(win, center=True, min_periods=max(2, win // 2)).median().bfill().ffill().values

    half = s // 2
    left_mean = float(np.mean(y_log[:s]))
    right_mean = float(np.mean(y_log[-s:]))
    if n >= 2 * s:
        left_slope = float(np.mean(y_log[s : 2 * s]) - left_mean) / s
        right_slope = float(right_mean - np.mean(y_log[-2 * s : -s])) / s
    else:
        left_slope = right_slope = 0.0

    pad_l = np.array([left_mean + left_slope * (k - (s - 1) / 2.0) for k in range(-half, 0)], dtype=np.float64)
    pad_r = np.array([right_mean + right_slope * ((s - 1) / 2.0 + k) for k in range(1, half + 1)], dtype=np.float64)
    yp = np.concatenate([pad_l, y_log, pad_r])

    if s % 2 == 0:
        kernel = np.ones(s + 1, dtype=np.float64)
        kernel[0] = 0.5
        kernel[-1] = 0.5
        kernel /= float(s)
        trend = np.convolve(yp, kernel, mode="valid")
    else:
        kernel = np.ones(s, dtype=np.float64) / float(s)
        trend = np.convolve(yp[: len(yp) - 1], kernel, mode="valid")
    return trend[:n]


def despike_and_profile(y_raw: np.ndarray, s: int, k_mad: float = 2.5):
    y_log = np.log(np.maximum(y_raw, 1e-8))
    n = len(y_log)
    if n < 6:
        return y_log.copy(), 0.0, 0.0, 0.05, np.ones(n, dtype=np.float64)

    trend1 = centered_seasonal_ma(y_log, s)
    det1 = y_log - trend1
    seas_eff = np.zeros(n, dtype=np.float64)
    if s > 1 and n >= 2 * s:
        for phase in range(s):
            idx = np.arange(phase, n, s)
            seas_eff[idx] = np.median(det1[idx])
        seas_eff -= np.mean(seas_eff)

    y_deseas_raw = y_log - seas_eff
    win_med = min(n, max(9, s + 1))
    trend_rob = pd.Series(y_deseas_raw).rolling(win_med, center=True, min_periods=max(4, win_med // 2)).median().bfill().ffill().values

    if s > 1 and n >= 2 * s:
        det2 = y_log - trend_rob
        for phase in range(s):
            idx = np.arange(phase, n, s)
            seas_eff[idx] = np.median(det2[idx])
        seas_eff -= np.mean(seas_eff)

    baseline_log = trend_rob + seas_eff
    resid = y_log - baseline_log
    med_r = np.median(resid)
    mad_r = 1.4826 * np.median(np.abs(resid - med_r))
    sigma = float(max(mad_r, 1e-4))

    if sigma > 0.02:
        y_clean = baseline_log + np.clip(resid, med_r - k_mad * sigma, med_r + k_mad * sigma)
    else:
        y_clean = y_log.copy()

    t = np.arange(n, dtype=np.float64)
    X_t = np.column_stack([np.ones(n), t])
    res_t = y_clean - X_t @ np.linalg.lstsq(X_t, y_clean, rcond=None)[0]
    trend_r2 = float(max(0.0, 1.0 - np.var(res_t) / max(np.var(y_clean), 1e-12)))

    if s > 1 and n >= 2 * s:
        dummies = np.eye(s)[np.arange(n) % s][:, 1:]
        X_ts = np.column_stack([np.ones(n), t, dummies])
        res_ts = y_clean - X_ts @ np.linalg.lstsq(X_ts, y_clean, rcond=None)[0]
        seas_r2 = float(max(0.0, 1.0 - np.var(res_ts) / max(np.var(res_t), 1e-12)))
    else:
        seas_r2 = 0.0

    ratios = np.maximum(y_raw, 1e-8) / np.exp(baseline_log)
    return y_clean, trend_r2, seas_r2, sigma, ratios


def predict_stat_series(record: dict) -> np.ndarray:
    y_raw = np.asarray([float(v) for v in record["y"] if v is not None], dtype=np.float64)
    h = int(record["horizon"])
    s = int(record.get("season_length", 1) or 1)
    n = len(y_raw)

    if n == 0:
        return np.zeros(h, dtype=np.float64)
    if n == 1 or not np.all(y_raw > 0):
        return np.full(h, float(np.median(y_raw[-min(n, max(3, s)):])), dtype=np.float64)

    y_clean, trend_r2, seas_r2, sigma, ratios = despike_and_profile(y_raw, s, k_mad=2.5)
    eff_s = s if (s > 1 and n >= 2 * s and seas_r2 >= 0.08) else 1

    df = pd.DataFrame({"unique_id": ["s"] * n, "ds": np.arange(n, dtype=np.int64), "y": y_clean})
    cands = {}
    for name, mod in [
        ("dot", DynamicOptimizedTheta(season_length=eff_s)),
        ("arima", AutoARIMA(season_length=eff_s)),
        ("ets_d", AutoETS(season_length=eff_s, damped=True)),
        ("ets_a", AutoETS(season_length=eff_s)),
        ("theta", AutoTheta(season_length=eff_s)),
        ("snaive", SeasonalNaive(season_length=eff_s)),
    ]:
        try:
            fc = StatsForecast(models=[mod], freq=1, n_jobs=1).forecast(df=df, h=h)
            col = [c for c in fc.columns if c not in ("unique_id", "ds")][0]
            p = np.asarray(fc[col].values, dtype=np.float64)
            if p.shape == (h,) and np.all(np.isfinite(p)):
                cands[name] = np.clip(p, np.min(y_clean) - 2.5, np.max(y_clean) + 2.5)
        except Exception:
            pass

    if eff_s > 1 and n >= 2 * eff_s:
        k_yr = min(4, n // eff_s)
        sub = y_clean[-k_yr * eff_s :].reshape(k_yr, eff_s)
        recent_lvl = float(np.mean(y_clean[-eff_s:]))
        seas_profile = np.median(sub - np.mean(sub, axis=1, keepdims=True), axis=0)
        rob_anchor = recent_lvl + np.array([seas_profile[(n + step) % eff_s] for step in range(h)], dtype=np.float64)
    else:
        k_win = min(n, max(8, 2 * s))
        rob_anchor = np.full(h, float(np.median(y_clean[-k_win:])), dtype=np.float64)

    weights_spec = [("dot", 0.44), ("arima", 0.18), ("ets_d", 0.14), ("ets_a", 0.10), ("theta", 0.09), ("snaive", 0.05)]
    num = sum(w * cands[nm] for nm, w in weights_spec if nm in cands)
    den = sum(w for nm, w in weights_spec if nm in cands)
    p_log = (num / den) if den > 0 else rob_anchor.copy()

    nw = float(np.clip((sigma - 0.14) * 0.8 * ((1.0 - trend_r2) ** 2), 0.0, 0.70))
    p_log = (1.0 - nw) * p_log + nw * rob_anchor

    rec_w = 0.985 ** (len(ratios) - 1 - np.arange(len(ratios)))
    c_base = weighted_median(ratios, rec_w / np.maximum(ratios, 1e-6))
    emp_shift = float(np.clip(np.log(max(c_base, 0.35)), -0.55, 0.04))
    return np.exp(p_log + emp_shift)


def _stat_worker(r: dict):
    return str(r["series_id"]), predict_stat_series(r)


def predict_stat_all(records: list) -> dict:
    if len(records) <= 4 or mp.current_process().daemon:
        return {str(r["series_id"]): predict_stat_series(r) for r in records}
    from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor(max_workers=min(8, len(records))) as ex:
        return dict(ex.map(_stat_worker, records))
