import numpy as np
import pandas as pd
from numba import njit
from statsforecast import StatsForecast
from statsforecast.models import (
    Naive,
    SeasonalNaive,
    AutoTheta,
    DynamicOptimizedTheta,
    AutoETS,
)


@njit
def fit_ses_numba(z):
    n = len(z)
    if n <= 1:
        return z[-1] if n == 1 else 0.0, 0.5
    best_sse = 1e308
    best_alpha = 0.3
    best_level = z[-1]
    for k in range(1, 50):
        alpha = k * 0.02
        level = z[0]
        sse = 0.0
        for i in range(1, n):
            err = z[i] - level
            sse += err * err
            level = alpha * z[i] + (1.0 - alpha) * level
        if sse < best_sse:
            best_sse = sse
            best_alpha = alpha
            best_level = level
    return best_level, best_alpha


@njit
def fit_damped_holt_numba(z, h, phi=0.90):
    n = len(z)
    if n <= 2:
        out = np.empty(h, dtype=np.float64)
        for j in range(h):
            out[j] = z[-1]
        return out
    best_sse = 1e308
    best_l = z[-1]
    best_b = 0.0
    k_init = min(n, 4)
    b_init = (z[k_init - 1] - z[0]) / max(1, k_init - 1)
    l_init = z[0]
    for ia in range(1, 20):
        alpha = ia * 0.05
        for ib in range(0, 10):
            beta = ib * 0.03 * alpha
            l = l_init
            b = b_init
            sse = 0.0
            for i in range(1, n):
                pred = l + phi * b
                err = z[i] - pred
                sse += err * err
                l_new = alpha * z[i] + (1.0 - alpha) * pred
                b = beta * (l_new - l) + (1.0 - beta) * phi * b
                l = l_new
            if sse < best_sse:
                best_sse = sse
                best_l = l
                best_b = b
    out = np.empty(h, dtype=np.float64)
    cum_phi = 0.0
    cur_phi = 1.0
    for j in range(h):
        cur_phi *= phi
        cum_phi += cur_phi
        out[j] = best_l + cum_phi * best_b
    return out


@njit
def theil_sen_slope_numba(z_work, max_win=36):
    n = len(z_work)
    start = max(0, n - max_win)
    sub = z_work[start:]
    m = len(sub)
    if m <= 1:
        return 0.0
    num_pairs = m * (m - 1) // 2
    slopes = np.empty(num_pairs, dtype=np.float64)
    k = 0
    for i in range(m):
        for j in range(i + 1, m):
            slopes[k] = (sub[j] - sub[i]) / (j - i)
            k += 1
    return np.median(slopes)


@njit
def compute_ewls_slope(z, decay):
    n = len(z)
    if n <= 1:
        return 0.0, 0.0
    w_sum = 0.0
    t_bar = 0.0
    z_bar = 0.0
    w = 1.0
    for i in range(n - 1, -1, -1):
        w_sum += w
        t_bar += w * i
        z_bar += w * z[i]
        w *= decay
    t_bar /= w_sum
    z_bar /= w_sum
    num = 0.0
    den = 0.0
    w = 1.0
    for i in range(n - 1, -1, -1):
        dt = i - t_bar
        dz = z[i] - z_bar
        num += w * dt * dz
        den += w * dt * dt
        w *= decay
    slope = num / den if den > 1e-12 else 0.0
    ss_tot = 0.0
    ss_res = 0.0
    intercept = z_bar - slope * t_bar
    for i in range(n):
        dz = z[i] - z_bar
        ss_tot += dz * dz
        err = z[i] - (intercept + slope * i)
        ss_res += err * err
    r2 = 1.0 - (ss_res / ss_tot) if ss_tot > 1e-12 else 0.0
    if r2 < 0.0:
        r2 = 0.0
    return slope, r2


def clean_deseasonalized(z, interior_thresh=4.0, end_thresh=5.0, end_shrink=0.5):
    z = np.asarray(z, dtype=np.float64).copy()
    n = len(z)
    if n < 6:
        return z
    lz = np.log(np.maximum(z, 1e-3))
    diffs = np.abs(np.diff(lz))
    mad = np.median(diffs) + 1e-6

    for t in range(1, n - 1):
        interp = 0.5 * (lz[t - 1] + lz[t + 1])
        dev = abs(lz[t] - interp)
        neighbor_gap = abs(lz[t + 1] - lz[t - 1])
        if dev > interior_thresh * mad and dev > 2.0 * neighbor_gap:
            lz[t] = interp

    if end_thresh > 0:
        ref = lz[-2]
        end_dev = lz[-1] - ref
        if abs(end_dev) > end_thresh * mad:
            sign = 1.0 if end_dev > 0 else -1.0
            lz[-1] = ref + sign * end_thresh * mad + (1.0 - end_shrink) * (end_dev - sign * end_thresh * mad)

    return np.exp(lz)


def extract_seasonality(y, m, shrink=0.0, robust=False):
    n = len(y)
    if m <= 1 or n < 2 * m:
        return y.copy(), np.ones(max(1, m), dtype=np.float64), False
    y_mean = np.mean(y)
    y_c = y - y_mean
    var = np.sum(y_c ** 2)
    if var <= 1e-12:
        return y.copy(), np.ones(m, dtype=np.float64), False
    r_ks = [np.sum(y_c[k:] * y_c[:-k]) / var for k in range(1, m + 1)]
    r_m = r_ks[-1]
    crit = 1.645 * np.sqrt((1.0 + 2.0 * np.sum(np.array(r_ks[:-1]) ** 2)) / n)
    is_seasonal = r_m > crit

    if m % 2 == 0:
        kernel = np.ones(m + 1, dtype=np.float64) / m
        kernel[0] = 0.5 / m
        kernel[-1] = 0.5 / m
        cma = np.convolve(y, kernel, mode="valid")
        offset = m // 2
    else:
        kernel = np.ones(m, dtype=np.float64) / m
        cma = np.convolve(y, kernel, mode="valid")
        offset = m // 2

    ratios = y[offset:offset + len(cma)] / np.maximum(cma, 1e-6)
    s_idx = np.ones(m, dtype=np.float64)
    for phase in range(m):
        vals = ratios[(np.arange(len(ratios)) + offset) % m == phase]
        if len(vals) > 0:
            s_idx[phase] = np.median(vals) if robust else np.mean(vals)
    s_idx = s_idx / np.mean(s_idx)
    if not is_seasonal:
        s_idx = np.ones(m, dtype=np.float64)
    else:
        s_idx = (1.0 - shrink) * s_idx + shrink * np.ones(m)

    s_full = np.array([s_idx[i % m] for i in range(n)], dtype=np.float64)
    z = y / np.maximum(s_full, 1e-6)
    return z, s_idx, is_seasonal


def boxcox_transform(z, lam):
    z_pos = np.maximum(z, 1e-3)
    if abs(lam) < 1e-6:
        return np.log(z_pos)
    return (z_pos ** lam - 1.0) / lam


def inv_boxcox_transform(w, lam):
    if abs(lam) < 1e-6:
        return np.exp(np.clip(w, -20.0, 20.0))
    base = np.maximum(1.0 + lam * w, 1e-6)
    return base ** (1.0 / lam)


def bc_theta_forecast(y, h, m, lam=0.0, decay=1.0, theta=2.0, phi=1.0, shrink=0.0, robust=False, clean=False):
    y_arr = np.asarray(y, dtype=np.float64)
    n = len(y_arr)
    z, s_idx, _ = extract_seasonality(y_arr, m, shrink=shrink, robust=robust)
    if clean:
        z = clean_deseasonalized(z, interior_thresh=4.0, end_thresh=5.0, end_shrink=0.5)
    z_work = boxcox_transform(z, lam)

    b, _ = compute_ewls_slope(z_work, decay)
    level, alpha = fit_ses_numba(z_work)
    w_ses = 1.0 / theta
    w_tr = 1.0 - w_ses

    steps = np.arange(1, h + 1, dtype=np.float64)
    if phi < 0.9999:
        eff_steps = phi * (1.0 - phi ** steps) / (1.0 - phi)
    else:
        eff_steps = steps

    drift_offset = eff_steps - 1.0 + (1.0 / max(alpha, 0.05))
    z_fcst_work = level + w_tr * b * drift_offset
    z_fcst = inv_boxcox_transform(z_fcst_work, lam)

    if m > 1:
        s_future = np.array([s_idx[(n + j) % m] for j in range(h)], dtype=np.float64)
        pred = z_fcst * s_future
    else:
        pred = z_fcst
    return np.maximum(pred, 1e-3)


def theilsen_theta_forecast(y, h, m, lam=0.0, theta=2.0, phi=0.95, shrink=0.05, clean=True):
    y_arr = np.asarray(y, dtype=np.float64)
    n = len(y_arr)
    z, s_idx, _ = extract_seasonality(y_arr, m, shrink=shrink, robust=True)
    if clean:
        z = clean_deseasonalized(z, interior_thresh=4.0, end_thresh=5.0, end_shrink=0.5)
    z_work = boxcox_transform(z, lam)
    b = theil_sen_slope_numba(z_work, max_win=48)
    level, alpha = fit_ses_numba(z_work)
    w_ses = 1.0 / theta
    w_tr = 1.0 - w_ses

    steps = np.arange(1, h + 1, dtype=np.float64)
    eff_steps = phi * (1.0 - phi ** steps) / (1.0 - phi) if phi < 0.9999 else steps
    drift_offset = eff_steps - 1.0 + (1.0 / max(alpha, 0.05))
    z_fcst_work = level + w_tr * b * drift_offset
    z_fcst = inv_boxcox_transform(z_fcst_work, lam)

    if m > 1:
        s_future = np.array([s_idx[(n + j) % m] for j in range(h)], dtype=np.float64)
        pred = z_fcst * s_future
    else:
        pred = z_fcst
    return np.maximum(pred, 1e-3)


def damped_holt_seasonal_forecast(y, h, m, phi=0.90, shrink=0.05, robust=False, log_transform=False):
    y_arr = np.asarray(y, dtype=np.float64)
    n = len(y_arr)
    z, s_idx, _ = extract_seasonality(y_arr, m, shrink=shrink, robust=robust)
    if log_transform:
        z_work = np.log(np.maximum(z, 1e-3))
    else:
        z_work = z
    z_fcst = fit_damped_holt_numba(z_work, h, phi=phi)
    if log_transform:
        z_fcst = np.exp(np.clip(z_fcst, -20.0, 20.0))
    if m > 1:
        s_future = np.array([s_idx[(n + j) % m] for j in range(h)], dtype=np.float64)
        pred = z_fcst * s_future
    else:
        pred = z_fcst
    return np.maximum(pred, 1e-3)


def generate_stat_component_forecasts(rows):
    n_total = len(rows)
    comp_names = [
        "DynOptTheta",
        "AutoETS",
        "AutoTheta",
        "LogTheta_95",
        "LogTheta_clean",
        "LogTheta_undamped",
        "LogTheilSen_100",
        "LogTheilSen_95",
        "BC025_Theta",
        "LogDampedHolt_90",
        "DampedHolt_90",
        "DampedHolt_85",
    ]
    preds = {k: [None] * n_total for k in comp_names}

    for i, r in enumerate(rows):
        y = r["y"]
        h = int(r["horizon"])
        m = int(r.get("season_length", 1))
        preds["LogTheta_95"][i] = bc_theta_forecast(y, h, m, lam=0.0, decay=0.97, theta=2.0, phi=0.95, shrink=0.05)
        preds["LogTheta_clean"][i] = bc_theta_forecast(y, h, m, lam=0.0, decay=0.97, theta=2.0, phi=0.95, shrink=0.05, robust=True, clean=True)
        preds["LogTheta_undamped"][i] = bc_theta_forecast(y, h, m, lam=0.0, decay=1.0, theta=2.0, phi=1.0, shrink=0.0)
        preds["LogTheilSen_100"][i] = theilsen_theta_forecast(y, h, m, lam=0.0, theta=2.0, phi=1.0, shrink=0.05, clean=True)
        preds["LogTheilSen_95"][i] = theilsen_theta_forecast(y, h, m, lam=0.0, theta=2.0, phi=0.95, shrink=0.05, clean=True)
        preds["BC025_Theta"][i] = bc_theta_forecast(y, h, m, lam=0.25, decay=0.98, theta=2.0, phi=0.97, shrink=0.0)
        preds["LogDampedHolt_90"][i] = damped_holt_seasonal_forecast(y, h, m, phi=0.90, shrink=0.05, log_transform=True)
        preds["DampedHolt_90"][i] = damped_holt_seasonal_forecast(y, h, m, phi=0.90, shrink=0.05, log_transform=False)
        preds["DampedHolt_85"][i] = damped_holt_seasonal_forecast(y, h, m, phi=0.85, shrink=0.05, log_transform=False)

    groups = {}
    for idx, r in enumerate(rows):
        key = (r.get("frequency", "OTHER"), int(r.get("season_length", 1)), int(r["horizon"]))
        groups.setdefault(key, []).append((idx, r))

    for (freq, m, h), items in sorted(groups.items()):
        uids = []
        ds_list = []
        y_list = []
        for idx, r in items:
            y = np.asarray(r["y"], dtype=np.float64)
            n = len(y)
            uids.append(idx)
            ds_list.append(np.arange(n, dtype=np.int32))
            y_list.append(y)
        df = pd.DataFrame({
            "unique_id": np.repeat(uids, [len(y) for y in y_list]),
            "ds": np.concatenate(ds_list),
            "y": np.concatenate(y_list),
        })
        models = [
            DynamicOptimizedTheta(season_length=m),
            AutoETS(season_length=m),
            AutoTheta(season_length=m),
        ]
        fallback = SeasonalNaive(season_length=m) if m > 1 else Naive()
        sf = StatsForecast(models=models, freq=1, n_jobs=8, fallback_model=fallback)
        fcst = sf.forecast(df=df, h=h)
        fcst_sorted = fcst.sort_values(["unique_id", "ds"])
        uids_sorted = sorted(uids)
        col_map = {
            "DynOptTheta": "DynamicOptimizedTheta",
            "AutoETS": "AutoETS",
            "AutoTheta": "AutoTheta",
        }
        for name, col in col_map.items():
            vals = fcst_sorted[col].to_numpy().reshape(len(items), h)
            for uid, pred in zip(uids_sorted, vals):
                y_last = rows[uid]["y"][-1] if len(rows[uid]["y"]) > 0 else 1.0
                pred = np.nan_to_num(pred, nan=y_last, posinf=y_last, neginf=y_last)
                pred = np.maximum(pred, 1e-3)
                preds[name][uid] = pred

    return preds


def blend_stat_forecasts(rows, comp_preds):
    stat_ens_weights = {
        "MONTHLY": [
            ("LogTheta_95", 0.20),
            ("LogTheta_clean", 0.10),
            ("LogTheta_undamped", 0.15),
            ("BC025_Theta", 0.15),
            ("DynOptTheta", 0.25),
            ("AutoETS", 0.10),
            ("DampedHolt_85", 0.05),
        ],
        "QUARTERLY": [
            ("AutoETS", 0.35),
            ("DynOptTheta", 0.20),
            ("LogTheilSen_100", 0.15),
            ("LogTheta_undamped", 0.15),
            ("LogDampedHolt_90", 0.08),
            ("DampedHolt_90", 0.07),
        ],
        "YEARLY": [
            ("LogTheilSen_100", 0.25),
            ("LogDampedHolt_90", 0.20),
            ("LogTheta_clean", 0.15),
            ("LogTheta_undamped", 0.15),
            ("DynOptTheta", 0.15),
            ("DampedHolt_90", 0.10),
        ],
        "OTHER": [
            ("DynOptTheta", 0.30),
            ("AutoTheta", 0.20),
            ("AutoETS", 0.20),
            ("DampedHolt_90", 0.15),
            ("LogDampedHolt_90", 0.15),
        ],
    }
    default_weights = [
        ("DynOptTheta", 0.25),
        ("LogTheta_95", 0.25),
        ("LogTheilSen_100", 0.15),
        ("AutoETS", 0.20),
        ("LogDampedHolt_90", 0.15),
    ]
    out = []
    for i, r in enumerate(rows):
        freq = r.get("frequency", "OTHER")
        w_list = stat_ens_weights.get(freq, default_weights)
        p = sum(w * comp_preds[m][i] for m, w in w_list)
        out.append(p)
    return out
