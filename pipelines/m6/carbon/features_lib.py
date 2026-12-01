import numpy as np
import pandas as pd


def compute_quintile_targets_1d(rets: np.ndarray) -> np.ndarray:
    m = len(rets)
    slot_q = np.zeros((m, 5), dtype=np.float64)
    a = np.arange(m, dtype=np.float64) / m
    b = (np.arange(m, dtype=np.float64) + 1.0) / m
    for k in range(5):
        lo = 0.2 * k
        hi = 0.2 * (k + 1)
        slot_q[:, k] = np.maximum(0.0, np.minimum(b, hi) - np.maximum(a, lo)) * m

    order = np.argsort(rets, kind="mergesort")
    sorted_rets = rets[order]
    targets = np.zeros((m, 5), dtype=np.float64)
    i = 0
    while i < m:
        j = i + 1
        while j < m and np.isclose(sorted_rets[j], sorted_rets[i], rtol=0.0, atol=1e-14):
            j += 1
        targets[order[i:j]] = slot_q[i:j].mean(axis=0)
        i = j
    return targets


def sinkhorn_calibrate(probs: np.ndarray, valid_mask: np.ndarray, n_iter: int = 12) -> np.ndarray:
    out = probs.copy()
    p = np.clip(out[valid_mask], 1e-6, 1.0)
    for _ in range(n_iter):
        p = p * (0.2 / np.maximum(p.mean(axis=0, keepdims=True), 1e-12))
        p = p / np.maximum(p.sum(axis=1, keepdims=True), 1e-12)
    out[valid_mask] = p
    return out


def cs_rank_norm(x: np.ndarray, valid: np.ndarray) -> np.ndarray:
    n_rows, n_cols = x.shape
    x_masked = np.where(valid & np.isfinite(x), x, np.inf)
    order = np.argsort(x_masked, axis=1, kind="mergesort")
    ranks = np.empty_like(order)
    rows = np.arange(n_rows)[:, None]
    ranks[rows, order] = np.arange(n_cols)[None, :]
    counts = np.sum(valid & np.isfinite(x), axis=1, keepdims=True)
    ok = (valid & np.isfinite(x)) & (counts > 1)
    out = np.where(ok, ranks / np.maximum(counts - 1, 1) - 0.5, 0.0)
    return out.astype(np.float32)


def rolling_mean_nan(arr: np.ndarray, win: int, min_p: int = 5) -> np.ndarray:
    valid = np.isfinite(arr)
    x = np.where(valid, arr, 0.0)
    csum = np.vstack([np.zeros((1, arr.shape[1]), dtype=np.float64), np.cumsum(x, axis=0)])
    ccnt = np.vstack([np.zeros((1, arr.shape[1]), dtype=np.float64), np.cumsum(valid.astype(np.float64), axis=0)])
    idx_hi = np.arange(1, arr.shape[0] + 1)
    idx_lo = np.maximum(0, idx_hi - win)
    s = csum[idx_hi] - csum[idx_lo]
    c = ccnt[idx_hi] - ccnt[idx_lo]
    return np.where(c >= min_p, s / np.maximum(c, 1.0), np.nan)


def rolling_std_nan(arr: np.ndarray, win: int, min_p: int = 5) -> np.ndarray:
    m1 = rolling_mean_nan(arr, win, min_p)
    m2 = rolling_mean_nan(arr * arr, win, min_p)
    return np.sqrt(np.maximum(m2 - m1 * m1, 0.0))


def safe_row_median(x: np.ndarray, mask: np.ndarray) -> np.ndarray:
    T = x.shape[0]
    out = np.zeros((T, 1), dtype=np.float64)
    xm = np.where(mask & np.isfinite(x), x, np.nan)
    has_any = np.any(np.isfinite(xm), axis=1)
    if np.any(has_any):
        out[has_any, 0] = np.nanmedian(xm[has_any], axis=1)
    return out


def build_panel_features_and_targets(prices_df: pd.DataFrame, assets: list[str], horizon: int = 20):
    vals = prices_df[assets].to_numpy(dtype=np.float64)
    T, N = vals.shape
    listed = np.isfinite(vals) & (vals > 0)

    log_rets = np.full((T, N), np.nan, dtype=np.float64)
    valid_d = listed[1:] & listed[:-1]
    log_rets[1:] = np.where(valid_d, np.log(vals[1:] / np.maximum(vals[:-1], 1e-12)), np.nan)

    cnt_d = np.sum(np.isfinite(log_rets), axis=1)
    mkt_r = np.where(cnt_d > 0, np.nansum(log_rets, axis=1) / np.maximum(cnt_d, 1), 0.0)
    mkt_r2d = mkt_r[:, None]

    vol_5 = rolling_std_nan(log_rets, 5, 3)
    vol_10 = rolling_std_nan(log_rets, 10, 5)
    vol_21 = rolling_std_nan(log_rets, 21, 10)
    vol_63 = rolling_std_nan(log_rets, 63, 20)
    vol_126 = rolling_std_nan(log_rets, 126, 30)
    vol_252 = rolling_std_nan(log_rets, 252, 40)

    ewma_var15 = np.full((T, N), np.nan, dtype=np.float64)
    ewma_var63 = np.full((T, N), np.nan, dtype=np.float64)
    a15 = 1.0 - np.exp(-np.log(2.0) / 15.0)
    a63 = 1.0 - np.exp(-np.log(2.0) / 63.0)
    v15 = np.full(N, np.nan)
    v63 = np.full(N, np.nan)
    r2 = log_rets * log_rets
    for t in range(T):
        obs = np.isfinite(r2[t])
        init = obs & ~np.isfinite(v15)
        upd = obs & np.isfinite(v15)
        v15[init] = r2[t, init]
        v63[init] = r2[t, init]
        v15[upd] = (1.0 - a15) * v15[upd] + a15 * r2[t, upd]
        v63[upd] = (1.0 - a63) * v63[upd] + a63 * r2[t, upd]
        ewma_var15[t] = v15
        ewma_var63[t] = v63
    vol_ewma15 = np.sqrt(np.maximum(ewma_var15, 0.0))
    vol_ewma63 = np.sqrt(np.maximum(ewma_var63, 0.0))

    vol_base = np.where(np.isfinite(vol_63), vol_63, np.where(np.isfinite(vol_21), vol_21, vol_10))
    vol_long = np.where(np.isfinite(vol_252), vol_252, vol_base)

    ret_5 = rolling_mean_nan(log_rets, 5, 3) * 5.0
    ret_10 = rolling_mean_nan(log_rets, 10, 5) * 10.0
    ret_21 = rolling_mean_nan(log_rets, 21, 10) * 21.0
    ret_63 = rolling_mean_nan(log_rets, 63, 20) * 63.0
    ret_126 = rolling_mean_nan(log_rets, 126, 30) * 126.0
    ret_252 = rolling_mean_nan(log_rets, 252, 40) * 252.0

    tstat_21 = ret_21 / np.maximum(vol_21 * np.sqrt(21.0), 1e-8)
    tstat_63 = ret_63 / np.maximum(vol_63 * np.sqrt(63.0), 1e-8)
    tstat_126 = ret_126 / np.maximum(vol_126 * np.sqrt(126.0), 1e-8)
    tstat_252 = ret_252 / np.maximum(vol_252 * np.sqrt(252.0), 1e-8)

    mkt_21_rep = np.repeat(mkt_r2d, N, axis=1)
    mkt_21_mean = rolling_mean_nan(mkt_21_rep, 21, 10)
    mkt_21_std = rolling_std_nan(mkt_21_rep, 21, 10)
    cov_21 = rolling_mean_nan(log_rets * mkt_r2d, 21, 10) - rolling_mean_nan(log_rets, 21, 10) * mkt_21_mean
    corr_21 = np.clip(cov_21 / np.maximum(vol_21 * mkt_21_std, 1e-10), -1.0, 1.0)
    idio_21 = vol_21 * np.sqrt(np.maximum(1.0 - corr_21 ** 2, 0.0))

    mkt_63_mean = rolling_mean_nan(mkt_21_rep, 63, 20)
    mkt_63_std = rolling_std_nan(mkt_21_rep, 63, 20)
    cov_63 = rolling_mean_nan(log_rets * mkt_r2d, 63, 20) - rolling_mean_nan(log_rets, 63, 20) * mkt_63_mean
    beta_63 = cov_63 / np.maximum(mkt_63_std ** 2, 1e-10)
    corr_63 = np.clip(cov_63 / np.maximum(vol_63 * mkt_63_std, 1e-10), -1.0, 1.0)
    r2_63 = corr_63 ** 2
    idio_63 = vol_63 * np.sqrt(np.maximum(1.0 - r2_63, 0.0))

    mkt_252_mean = rolling_mean_nan(mkt_21_rep, 252, 40)
    mkt_252_std = rolling_std_nan(mkt_21_rep, 252, 40)
    cov_252 = rolling_mean_nan(log_rets * mkt_r2d, 252, 40) - rolling_mean_nan(log_rets, 252, 40) * mkt_252_mean
    beta_252 = np.where(np.isfinite(cov_252), cov_252 / np.maximum(mkt_252_std ** 2, 1e-10), beta_63)
    corr_252 = np.where(np.isfinite(cov_252), np.clip(cov_252 / np.maximum(vol_252 * mkt_252_std, 1e-10), -1.0, 1.0), corr_63)
    r2_252 = corr_252 ** 2
    idio_252 = np.where(np.isfinite(vol_252), vol_252 * np.sqrt(np.maximum(1.0 - r2_252, 0.0)), idio_63)

    med_beta_63 = safe_row_median(beta_63, listed)
    med_beta_252 = safe_row_median(beta_252, listed)
    abs_beta_dev_63 = np.abs(beta_63 - med_beta_63)
    abs_beta_dev_252 = np.abs(beta_252 - med_beta_252)

    down_rets = np.where(np.isfinite(log_rets), np.minimum(log_rets, 0.0), np.nan)
    down_vol_63 = np.sqrt(rolling_mean_nan(down_rets ** 2, 63, 20))
    down_ratio_63 = down_vol_63 / np.maximum(vol_63, 1e-8)

    # Tail / jump features: 21d max abs return & 63d log-kurtosis
    abs_r = np.where(np.isfinite(log_rets), np.abs(log_rets), -1.0)
    max_abs_21 = np.full((T, N), np.nan, dtype=np.float64)
    for t in range(5, T):
        mx = np.max(abs_r[max(0, t - 20) : t + 1], axis=0)
        max_abs_21[t] = np.where(mx >= 0.0, mx, np.nan)
    m4_63 = rolling_mean_nan(log_rets ** 4, 63, 20)
    kurt_63 = np.log1p(np.clip(m4_63 / np.maximum(vol_63 ** 4, 1e-16), 0.0, 50.0))

    zero_ind = np.where(np.isfinite(log_rets), (np.abs(log_rets) < 1e-10).astype(np.float64), np.nan)
    zero_frac_63 = rolling_mean_nan(zero_ind, 63, 10)
    n_obs = np.cumsum(np.isfinite(log_rets).astype(np.float64), axis=0)
    log_n_obs = np.log1p(n_obs) / 7.0

    Y_q = np.full((T, N, 5), np.nan, dtype=np.float64)
    q_completed = np.full((T, N, 5), np.nan, dtype=np.float64)
    for tau in range(horizon, T):
        s_idx = tau - horizon
        valid_w = listed[s_idx] & listed[tau]
        if valid_w.sum() >= 25:
            r20 = vals[tau, valid_w] / vals[s_idx, valid_w] - 1.0
            qt = compute_quintile_targets_1d(r20)
            q_completed[tau, valid_w] = qt
            Y_q[s_idx, valid_w] = qt

    emp_fast = np.full((T, N, 5), 0.2, dtype=np.float64)
    emp_slow = np.full((T, N, 5), 0.2, dtype=np.float64)
    emp_all = np.full((T, N, 5), 0.2, dtype=np.float64)

    c_fast = np.zeros((N, 5), dtype=np.float64)
    c_slow = np.zeros((N, 5), dtype=np.float64)
    c_all = np.zeros((N, 5), dtype=np.float64)
    dfast = np.exp(-np.log(2.0) / 126.0)
    dslow = np.exp(-np.log(2.0) / 504.0)

    for t in range(T):
        obs_q = np.isfinite(q_completed[t, :, 0])
        c_fast[obs_q] = dfast * c_fast[obs_q] + q_completed[t, obs_q]
        c_slow[obs_q] = dslow * c_slow[obs_q] + q_completed[t, obs_q]
        c_all[obs_q] = c_all[obs_q] + q_completed[t, obs_q]
        ef = c_fast / horizon
        es = c_slow / horizon
        ea = c_all / horizon
        emp_fast[t] = (ef + 15.0 * 0.2) / (ef.sum(axis=1, keepdims=True) + 15.0)
        emp_slow[t] = (es + 25.0 * 0.2) / (es.sum(axis=1, keepdims=True) + 25.0)
        emp_all[t] = (ea + 35.0 * 0.2) / (ea.sum(axis=1, keepdims=True) + 35.0)

    mkt_vol_21 = mkt_21_std
    mkt_vol_63 = mkt_63_std
    mkt_vol_ratio = mkt_vol_21 / np.maximum(mkt_252_std, 1e-8)
    mkt_ret_21 = mkt_21_mean * 21.0
    cs_disp_21 = np.zeros((T, N), dtype=np.float64)
    r21_m = np.where(listed & np.isfinite(ret_21), ret_21, np.nan)
    ok_d = np.sum(np.isfinite(r21_m), axis=1) > 2
    cs_disp_21[ok_d] = np.nanstd(r21_m[ok_d], axis=1, keepdims=True)

    med_vol_21 = np.maximum(safe_row_median(vol_21, listed), 1e-6)
    med_vol_63 = np.maximum(safe_row_median(vol_63, listed), 1e-6)
    med_idio_21 = np.maximum(safe_row_median(idio_21, listed), 1e-6)
    med_idio_63 = np.maximum(safe_row_median(idio_63, listed), 1e-6)

    rel_vol_21 = np.log(np.maximum(vol_21, 1e-6) / med_vol_21)
    rel_vol_63 = np.log(np.maximum(vol_63, 1e-6) / med_vol_63)
    rel_idio_21 = np.log(np.maximum(idio_21, 1e-6) / med_idio_21)
    rel_idio_63 = np.log(np.maximum(idio_63, 1e-6) / med_idio_63)
    vol_accel = np.log(np.maximum(vol_ewma15, 1e-6) / np.maximum(vol_long, 1e-6))

    feat_dict = {
        "emp_all_0": emp_all[:, :, 0], "emp_all_1": emp_all[:, :, 1], "emp_all_2": emp_all[:, :, 2], "emp_all_3": emp_all[:, :, 3], "emp_all_4": emp_all[:, :, 4],
        "emp_slow_0": emp_slow[:, :, 0], "emp_slow_1": emp_slow[:, :, 1], "emp_slow_2": emp_slow[:, :, 2], "emp_slow_3": emp_slow[:, :, 3], "emp_slow_4": emp_slow[:, :, 4],
        "emp_fast_0": emp_fast[:, :, 0], "emp_fast_1": emp_fast[:, :, 1], "emp_fast_2": emp_fast[:, :, 2], "emp_fast_3": emp_fast[:, :, 3], "emp_fast_4": emp_fast[:, :, 4],
        "rel_vol_21": rel_vol_21, "rel_vol_63": rel_vol_63, "rel_idio_63": rel_idio_63, "vol_accel": vol_accel,
        "rank_vol_10": cs_rank_norm(vol_10, listed), "rank_vol_21": cs_rank_norm(vol_21, listed),
        "rank_vol_63": cs_rank_norm(vol_63, listed), "rank_vol_252": cs_rank_norm(vol_long, listed),
        "rank_ewma15": cs_rank_norm(vol_ewma15, listed), "rank_ewma63": cs_rank_norm(vol_ewma63, listed),
        "rank_idio_63": cs_rank_norm(idio_63, listed), "rank_idio_252": cs_rank_norm(idio_252, listed),
        "vol_21_raw": vol_21 * np.sqrt(252.0), "vol_63_raw": vol_base * np.sqrt(252.0),
        "beta_63": beta_63, "beta_252": beta_252, "abs_beta_dev_63": abs_beta_dev_63, "abs_beta_dev_252": abs_beta_dev_252,
        "corr_63": corr_63, "corr_252": corr_252, "r2_63": r2_63, "r2_252": r2_252,
        "rank_beta_63": cs_rank_norm(beta_63, listed), "rank_abs_beta_dev": cs_rank_norm(abs_beta_dev_252, listed),
        "rank_ret_5": cs_rank_norm(ret_5, listed), "rank_ret_10": cs_rank_norm(ret_10, listed),
        "rank_ret_21": cs_rank_norm(ret_21, listed), "rank_ret_63": cs_rank_norm(ret_63, listed),
        "rank_ret_126": cs_rank_norm(ret_126, listed), "rank_ret_252": cs_rank_norm(ret_252, listed),
        "tstat_21": tstat_21, "tstat_63": tstat_63, "tstat_126": tstat_126, "tstat_252": tstat_252,
        "rank_tstat_63": cs_rank_norm(tstat_63, listed), "rank_tstat_252": cs_rank_norm(tstat_252, listed),
        "down_ratio_63": down_ratio_63, "zero_frac_63": zero_frac_63, "log_n_obs": log_n_obs,
        "mkt_vol_21": mkt_vol_21 * np.sqrt(252.0), "mkt_vol_63": mkt_vol_63 * np.sqrt(252.0),
        "mkt_vol_ratio": mkt_vol_ratio, "mkt_ret_21": mkt_ret_21, "cs_disp_21": cs_disp_21,
        "beta_dev_x_mkt_vol": abs_beta_dev_252 * (mkt_vol_21 * np.sqrt(252.0)),
        # 6 Extended Tail & Short-Term Idiosyncratic Features (cols 60..65)
        "rel_idio_21": rel_idio_21,
        "rank_idio_21": cs_rank_norm(idio_21, listed),
        "rank_max_abs_21": cs_rank_norm(max_abs_21, listed),
        "kurt_63": kurt_63,
        "rank_kurt_63": cs_rank_norm(kurt_63, listed),
        "corr_21": corr_21,
    }

    feat_names = list(feat_dict.keys())
    X = np.stack([feat_dict[k] for k in feat_names], axis=-1).astype(np.float32)
    X = np.where(np.isfinite(X), X, 0.0).astype(np.float32)
    return X, Y_q, listed, log_rets, feat_names
