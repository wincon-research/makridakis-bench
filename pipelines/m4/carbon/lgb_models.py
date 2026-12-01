import math
import lightgbm as lgb
import numba as nb
import numpy as np

from stat_models import eb_stat_one, get_eb_seasonality


@nb.njit(cache=True)
def extract_lgb_series_rows(y: np.ndarray, t0: int, H: int, m_meta: int, fid: int, cat_id: int):
    """
    Computes (H, 23) feature matrix and (H,) base_log_pred for y[:t0].
    """
    y_sub = y[:t0]
    n = len(y_sub)
    m_eff, seas, is_seas = get_eb_seasonality(y_sub, m_meta, fid, 0.82)

    z_log = np.empty(n, dtype=np.float64)
    for t in range(n):
        val = y_sub[t] / seas[t % m_eff] if is_seas else y_sub[t]
        z_log[t] = math.log(max(1e-6, val))

    a0 = z_log[n - 1]
    z0 = z_log[0]
    long_slope = (a0 - z0) / max(1.0, float(n - 1))

    w_med = min(n, max(6, 3 * m_eff if m_eff <= 24 else 48))
    v_start = n - w_med
    t_bar = 0.5 * (w_med - 1.0)
    y_bar = 0.0
    for j in range(v_start, n):
        y_bar += z_log[j]
    y_bar /= w_med
    num = 0.0
    den = 0.0
    for j in range(v_start, n):
        dt = (j - v_start) - t_bar
        num += dt * (z_log[j] - y_bar)
        den += dt * dt
    med_slope = num / den if den > 0.0 else 0.0

    k_sh = min(n - 1, max(2, m_eff if m_eff <= 24 else 24))
    short_slope = (a0 - z_log[n - 1 - k_sh]) / float(k_sh) if k_sh >= 1 else 0.0
    curv = short_slope - med_slope

    w_vol = min(n - 1, 60)
    diffs = np.empty(w_vol, dtype=np.float64)
    abs_s = 0.0
    for j in range(w_vol):
        d = z_log[n - w_vol + j] - z_log[n - w_vol + j - 1]
        diffs[j] = d
        abs_s += abs(d)
    mad_d = abs_s / max(1, w_vol)
    std_d = np.std(diffs) if w_vol >= 2 else 0.0

    acf1 = 0.0
    if w_vol >= 4 and std_d > 1e-9:
        dm = np.mean(diffs)
        c_num = 0.0
        c_den = 0.0
        for j in range(w_vol):
            c_den += (diffs[j] - dm) ** 2
            if j >= 1:
                c_num += (diffs[j] - dm) * (diffs[j - 1] - dm)
        acf1 = c_num / c_den if c_den > 1e-12 else 0.0

    min_rec = np.min(z_log[v_start:])
    max_rec = np.max(z_log[v_start:])
    mean4 = np.mean(z_log[max(0, n - 4) :])
    mean12 = np.mean(z_log[max(0, n - 12) :])
    d_last1 = z_log[n - 1] - z_log[n - 2] if n >= 2 else 0.0
    d_last2 = z_log[n - 2] - z_log[n - 3] if n >= 3 else 0.0

    fc_dotm = eb_stat_one(y_sub, H, m_meta, fid, 0)
    fc_ari = eb_stat_one(y_sub, H, m_meta, fid, 2)

    X = np.empty((H, 23), dtype=np.float32)
    base_lp = np.empty(H, dtype=np.float64)

    for s in range(H):
        seas_s = seas[(n + s) % m_eff] if is_seas else 1.0
        log_seas = math.log(max(1e-6, seas_s))
        b_lp = a0 + log_seas
        base_lp[s] = b_lp

        dotm_lp = math.log(max(1e-6, fc_dotm[s])) - b_lp
        ari_lp = math.log(max(1e-6, fc_ari[s])) - b_lp

        idx_1m = n + s - m_eff
        lag_1m = (z_log[idx_1m] - a0) if (m_eff > 1 and 0 <= idx_1m < n) else 0.0
        idx_2m = n + s - 2 * m_eff
        lag_2m = (z_log[idx_2m] - a0) if (m_eff > 1 and 0 <= idx_2m < n) else 0.0

        X[s, 0] = float(cat_id)
        X[s, 1] = math.log(float(n))
        X[s, 2] = long_slope
        X[s, 3] = med_slope
        X[s, 4] = short_slope
        X[s, 5] = curv
        X[s, 6] = mad_d
        X[s, 7] = std_d
        X[s, 8] = acf1
        X[s, 9] = a0 - min_rec
        X[s, 10] = max_rec - a0
        X[s, 11] = a0 - mean4
        X[s, 12] = a0 - mean12
        X[s, 13] = d_last1
        X[s, 14] = d_last2
        X[s, 15] = float(s + 1)
        X[s, 16] = float(s + 1) / float(H)
        X[s, 17] = log_seas
        X[s, 18] = lag_1m
        X[s, 19] = lag_2m
        X[s, 20] = dotm_lp
        X[s, 21] = ari_lp
        X[s, 22] = dotm_lp - ari_lp

    return X, base_lp


@nb.njit(parallel=True, cache=True)
def build_lgb_train_numba(y_flat, offsets, s_idxs, t0_idxs, cat_ids, H, m_meta, fid):
    n_win = len(s_idxs)
    X_all = np.empty((n_win * H, 23), dtype=np.float32)
    Y_res = np.empty(n_win * H, dtype=np.float32)
    W_sample = np.empty(n_win * H, dtype=np.float32)

    for w_i in nb.prange(n_win):
        s_i = s_idxs[w_i]
        t0 = t0_idxs[w_i]
        y = y_flat[offsets[s_i] : offsets[s_i + 1]]
        Xw, base_lp = extract_lgb_series_rows(y, t0, H, m_meta, fid, cat_ids[s_i])
        # Weight inversely by volatile noise scale so smooth & volatile series balance OWA
        inv_vol = 1.0 / max(0.02, float(Xw[0, 6]))
        inv_vol = min(20.0, inv_vol)
        row0 = w_i * H
        for s in range(H):
            X_all[row0 + s] = Xw[s]
            yt = max(1e-6, y[t0 + s])
            res = math.log(yt) - base_lp[s]
            Y_res[row0 + s] = max(-2.5, min(2.5, res))
            W_sample[row0 + s] = inv_vol

    return X_all, Y_res, W_sample


@nb.njit(parallel=True, cache=True)
def build_lgb_infer_numba(y_flat, offsets, fmask_s, cat_ids, H, m_meta, fid):
    n_s = len(fmask_s)
    X_all = np.empty((n_s * H, 23), dtype=np.float32)
    Base_all = np.empty((n_s, H), dtype=np.float64)

    for idx_i in nb.prange(n_s):
        s_i = fmask_s[idx_i]
        y = y_flat[offsets[s_i] : offsets[s_i + 1]]
        Xw, base_lp = extract_lgb_series_rows(y, len(y), H, m_meta, fid, cat_ids[s_i])
        row0 = idx_i * H
        for s in range(H):
            X_all[row0 + s] = Xw[s]
        Base_all[idx_i] = base_lp

    return X_all, Base_all
