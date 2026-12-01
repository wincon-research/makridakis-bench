"""Shared feature builder and recursive inference for Store-Partitioned LightGBM."""

import numpy as np
import pandas as pd


REC_FEATURE_NAMES = [
    "wday", "is_wknd", "dom", "month", "woy",
    "sin_dow", "cos_dow", "sin_dom", "cos_dom", "sin_doy", "cos_doy",
    "snap", "ev1_code", "et1_code", "has_ev2", "is_christmas", "has_ev", "ev_next1", "ev_prev1",
    "dept_id", "cat_id",
    "sell_price", "price_rel_mean", "price_rel_last28", "price_norm", "price_cents",
    "price_diff_7", "price_diff_28", "release_age",
    "lag_1", "lag_2", "lag_3", "lag_7", "lag_14", "lag_21", "lag_28",
    "rmean_7", "rmean_14", "rmean_28", "rmean_56", "rmean_140",
    "rmean_7_lag7", "rmean_28_lag7",
    "rstd_7", "rstd_28", "zero_rate_28",
    "dow_m56", "dow_m112", "trend_7_28", "trend_28_140",
    "item_rmean_7", "item_rmean_28", "item_dow_m56",
    "sd_rmean_7", "sd_rmean_28",
    "y_lag_364_w7",
]

REC_CAT_FEATURES = ["wday", "ev1_code", "et1_code", "dept_id", "cat_id"]


def precompute_price_history_stats(price_mat: np.ndarray, t_end: int):
    """Precompute cumulative/trailing price stats up to t_end."""
    # Running expanding mean/min/max over weekly sampled prices or exact up to t_end
    # Since prices only change weekly, we compute per-day p_mean_hist using cumsum
    p_valid = ~np.isnan(price_mat[:, :t_end])
    p_zero = np.where(p_valid, price_mat[:, :t_end], 0.0).astype(np.float64)
    p_csum = np.cumsum(p_zero, axis=1)
    p_ccnt = np.cumsum(p_valid.astype(np.int32), axis=1)
    # Global min/max observed up to t_end (for normalization; price range is static item property)
    p_min = np.where(p_valid, price_mat[:, :t_end], 1e9).min(axis=1).astype(np.float32)
    p_max = np.where(p_valid, price_mat[:, :t_end], -1e9).max(axis=1).astype(np.float32)
    p_min = np.where(p_min > 1e8, 0.0, p_min)
    p_max = np.where(p_max < -1e8, 1.0, p_max)
    return p_csum, p_ccnt, p_min, p_max


def build_recursive_day_features(
    y_buf: np.ndarray,
    price_mat: np.ndarray,
    cal_df: pd.DataFrame,
    meta_codes: dict,
    p_csum: np.ndarray,
    p_ccnt: np.ndarray,
    p_min: np.ndarray,
    p_max: np.ndarray,
    t: int,
    t_max_price: int,
    series_mask: np.ndarray = None,
) -> np.ndarray:
    """
    Build (n_selected_series, n_features) for day t using y_buf[:, :t].
    Cross-store item & store-dept stats are computed over all series first.
    """
    n_s = y_buf.shape[0]
    rm7 = y_buf[:, t - 7:t].mean(axis=1)
    rm14 = y_buf[:, t - 14:t].mean(axis=1)
    rm28 = y_buf[:, t - 28:t].mean(axis=1)
    rm56 = y_buf[:, t - 56:t].mean(axis=1)
    k140 = min(140, t)
    rm140 = y_buf[:, t - k140:t].mean(axis=1)
    rm7_l7 = y_buf[:, t - 14:t - 7].mean(axis=1)
    rm28_l7 = y_buf[:, t - 35:t - 7].mean(axis=1)
    rs7 = y_buf[:, t - 7:t].std(axis=1)
    rs28 = y_buf[:, t - 28:t].std(axis=1)
    zr28 = (y_buf[:, t - 28:t] == 0).mean(axis=1).astype(np.float32)

    dow_idx_56 = np.arange(t - 56, t, 7)
    dow_m56 = y_buf[:, dow_idx_56].mean(axis=1)
    if t >= 112:
        dow_idx_112 = np.arange(t - 112, t, 7)
        dow_m112 = y_buf[:, dow_idx_112].mean(axis=1)
    else:
        dow_m112 = dow_m56

    # Cross-store item stats
    item_codes = meta_codes["item_id"]
    n_items = meta_codes["n_items"]
    item_cnt = np.maximum(np.bincount(item_codes, minlength=n_items).astype(np.float32), 1.0)
    item_rm7 = (np.bincount(item_codes, weights=rm7, minlength=n_items) / item_cnt)[item_codes].astype(np.float32)
    item_rm28 = (np.bincount(item_codes, weights=rm28, minlength=n_items) / item_cnt)[item_codes].astype(np.float32)
    item_dow_m56 = (np.bincount(item_codes, weights=dow_m56, minlength=n_items) / item_cnt)[item_codes].astype(np.float32)

    # Store-dept stats
    sd_codes = meta_codes["store_dept"]
    n_sd = meta_codes["n_sd"]
    sd_cnt = np.maximum(np.bincount(sd_codes, minlength=n_sd).astype(np.float32), 1.0)
    sd_rm7 = (np.bincount(sd_codes, weights=rm7, minlength=n_sd) / sd_cnt)[sd_codes].astype(np.float32)
    sd_rm28 = (np.bincount(sd_codes, weights=rm28, minlength=n_sd) / sd_cnt)[sd_codes].astype(np.float32)

    if series_mask is None:
        idx = np.arange(n_s)
    else:
        idx = np.where(series_mask)[0]
    m = len(idx)
    X = np.empty((m, len(REC_FEATURE_NAMES)), dtype=np.float32)

    # Calendar
    for ci, cname in enumerate([
        "wday", "is_wknd", "dom", "month", "woy",
        "sin_dow", "cos_dow", "sin_dom", "cos_dom", "sin_doy", "cos_doy",
    ]):
        X[:, ci] = float(cal_df[cname].values[t])

    state_codes = meta_codes["state_id"][idx]
    snap_cols = np.array([
        cal_df["snap_CA"].values[t],
        cal_df["snap_TX"].values[t],
        cal_df["snap_WI"].values[t],
    ], dtype=np.float32)
    X[:, 11] = snap_cols[state_codes]

    for ci, cname in enumerate(["ev1_code", "et1_code", "has_ev2", "is_christmas", "has_ev", "ev_next1", "ev_prev1"], start=12):
        X[:, ci] = float(cal_df[cname].values[t])

    X[:, 19] = meta_codes["dept_id"][idx]
    X[:, 20] = meta_codes["cat_id"][idx]

    # Price features (use t_ref = min(t, t_max_price - 1) for historical mean/age)
    t_ref = min(t - 1, t_max_price - 1)
    p_t = price_mat[idx, t]
    p_cnt_t = np.maximum(p_ccnt[idx, t_ref], 1).astype(np.float32)
    p_mean_t = (p_csum[idx, t_ref] / p_cnt_t).astype(np.float32)
    p_t_clean = np.where(np.isnan(p_t), p_mean_t, p_t)
    p_28_slice = price_mat[idx, max(0, t - 28):t]
    p28_v = ~np.isnan(p_28_slice)
    p_last28 = np.where(p28_v.any(axis=1), np.where(p28_v, p_28_slice, 0.0).sum(axis=1) / np.maximum(p28_v.sum(axis=1), 1), p_t_clean).astype(np.float32)
    p_m7 = price_mat[idx, max(0, t - 7)]
    p_m28 = price_mat[idx, max(0, t - 28)]

    X[:, 21] = p_t_clean
    X[:, 22] = p_t_clean / np.maximum(p_mean_t, 0.01)
    X[:, 23] = p_t_clean / np.maximum(p_last28, 0.01)
    X[:, 24] = (p_t_clean - p_min[idx]) / np.maximum(p_max[idx] - p_min[idx], 0.01)
    X[:, 25] = np.mod(p_t_clean, 1.0)
    X[:, 26] = np.where(np.isnan(p_m7), 0.0, p_t_clean - p_m7)
    X[:, 27] = np.where(np.isnan(p_m28), 0.0, p_t_clean - p_m28)
    X[:, 28] = p_ccnt[idx, t_ref].astype(np.float32) + max(0, t - t_ref)

    # Lags
    X[:, 29] = y_buf[idx, t - 1]
    X[:, 30] = y_buf[idx, t - 2]
    X[:, 31] = y_buf[idx, t - 3]
    X[:, 32] = y_buf[idx, t - 7]
    X[:, 33] = y_buf[idx, t - 14]
    X[:, 34] = y_buf[idx, t - 21]
    X[:, 35] = y_buf[idx, t - 28]

    X[:, 36] = rm7[idx]
    X[:, 37] = rm14[idx]
    X[:, 38] = rm28[idx]
    X[:, 39] = rm56[idx]
    X[:, 40] = rm140[idx]
    X[:, 41] = rm7_l7[idx]
    X[:, 42] = rm28_l7[idx]
    X[:, 43] = rs7[idx]
    X[:, 44] = rs28[idx]
    X[:, 45] = zr28[idx]
    X[:, 46] = dow_m56[idx]
    X[:, 47] = dow_m112[idx]
    X[:, 48] = (rm7[idx] + 0.1) / (rm28[idx] + 0.1)
    X[:, 49] = (rm28[idx] + 0.1) / (rm140[idx] + 0.1)

    X[:, 50] = item_rm7[idx]
    X[:, 51] = item_rm28[idx]
    X[:, 52] = item_dow_m56[idx]
    X[:, 53] = sd_rm7[idx]
    X[:, 54] = sd_rm28[idx]

    ly = t - 364
    if ly >= 3:
        X[:, 55] = y_buf[idx, ly - 3:ly + 4].mean(axis=1)
    else:
        X[:, 55] = rm140[idx]
    return X
