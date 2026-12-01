import math
import numpy as np
import lightgbm as lgb

CATEGORIES = ["DEMOGRAPHIC", "FINANCE", "INDUSTRY", "MACRO", "MICRO", "OTHER"]
CAT_TO_IDX = {c: i for i, c in enumerate(CATEGORIES)}


def _fast_ols_slope(arr: np.ndarray) -> float:
    k = len(arr)
    if k <= 1:
        return 0.0
    t = np.arange(k, dtype=np.float64) - 0.5 * (k - 1)
    return float(np.dot(t, arr) / (k * (k * k - 1.0) / 12.0))


def _deseasonalize_log(ly: np.ndarray, m: int):
    """Robust classical seasonal profile in log space."""
    n = len(ly)
    if m <= 1 or n < 2 * m:
        return ly.copy(), np.zeros(max(1, m), dtype=np.float64)

    if m % 2 == 0:
        kernel = np.ones(m + 1, dtype=np.float64) / float(m)
        kernel[0] *= 0.5
        kernel[-1] *= 0.5
        cma = np.convolve(ly, kernel, mode="valid")
        offset = m // 2
    else:
        kernel = np.ones(m, dtype=np.float64) / float(m)
        cma = np.convolve(ly, kernel, mode="valid")
        offset = m // 2

    buckets = [[] for _ in range(m)]
    for idx, tr in enumerate(cma):
        t = idx + offset
        buckets[t % m].append(ly[t] - tr)

    s = np.zeros(m, dtype=np.float64)
    for phase in range(m):
        if buckets[phase]:
            s[phase] = float(np.median(buckets[phase]))
    s -= np.mean(s)
    # Shrink slightly for short histories
    shrink = min(1.0, (n / float(m)) / 4.0)
    s *= shrink
    idx_mod = np.arange(n) % m
    return ly - s[idx_mod], s


def _extract_base_window_features(ly: np.ndarray, m: int, cat_idx: int):
    """
    Extract rich horizon-independent base statistics from log-history `ly[:end_t]`.
    Returns: (base_feats_1d, anchor, s_vec, deseason_series)
    """
    n = len(ly)
    d, s_vec = _deseasonalize_log(ly, m)
    ak = min(n, m if m > 1 else 4)
    anchor = float(np.mean(d[-ak:]))
    dn = d - anchor

    last_val = float(dn[-1])
    prev_val = float(dn[-2]) if n >= 2 else last_val

    # EMAs on deseasonalized series
    ema3, ema6, ema2 = float(dn[0]), float(dn[0]), float(dn[0])
    for val in dn[1:]:
        v = float(val)
        ema2 = 0.2 * v + 0.8 * ema2
        ema3 = 0.35 * v + 0.65 * ema3
        ema6 = 0.65 * v + 0.35 * ema6

    # Multi-horizon slopes on deseasonalized log-series
    s_3 = _fast_ols_slope(dn[-min(n, 3):])
    s_5 = _fast_ols_slope(dn[-min(n, 5):])
    s_8 = _fast_ols_slope(dn[-min(n, 8):])
    s_12 = _fast_ols_slope(dn[-min(n, 12):])
    s_24 = _fast_ols_slope(dn[-min(n, 24):])
    s_all = _fast_ols_slope(dn)

    diffs = np.diff(dn) if n >= 2 else np.zeros(1, dtype=np.float64)
    med_diff = float(np.median(diffs))
    recent_med_diff = float(np.median(diffs[-min(len(diffs), max(4, m)):]))
    rwd_slope = float((dn[-1] - dn[0]) / max(1, n - 1))

    diff_std = float(np.std(diffs)) + 1e-6
    total_std = float(np.std(dn)) + 1e-6
    snr_all = abs(s_all) * math.sqrt(n) / diff_std
    snr_8 = abs(s_8) * math.sqrt(min(n, 8)) / diff_std

    # Lag-1 autocorrelation of first differences
    if len(diffs) >= 4:
        dc = diffs - diffs.mean()
        denom = float(np.dot(dc, dc))
        acf1 = float(np.dot(dc[:-1], dc[1:]) / denom) if denom > 1e-12 else 0.0
    else:
        acf1 = 0.0

    # Seasonal amplitude
    seas_amp = float(np.std(s_vec)) if m > 1 else 0.0

    # Fixed lag offsets on deseasonalized series (padded with dn[0])
    lag_idxs = [1, 2, 3, 4, 6, 8, 12]
    lags = [float(dn[-k]) if n >= k else float(dn[0]) for k in lag_idxs]

    min_dn = float(np.min(dn))
    max_dn = float(np.max(dn))
    pos_in_range = (last_val - min_dn) / (max_dn - min_dn + 1e-6)

    base = np.array([
        last_val, prev_val, ema2, ema3, ema6,
        s_3, s_5, s_8, s_12, s_24, s_all,
        med_diff, recent_med_diff, rwd_slope,
        s_5 - s_all, s_8 - s_24,
        math.log(diff_std), math.log(total_std),
        min(snr_all, 20.0), min(snr_8, 20.0),
        acf1, seas_amp,
        min_dn, max_dn, pos_in_range,
        float(n), math.log(float(n)), float(cat_idx),
        *lags,
    ], dtype=np.float32)

    return base, anchor, s_vec, dn, ly - anchor


def _step_specific_features(base: np.ndarray, dn: np.ndarray, ly_norm: np.ndarray, s_vec: np.ndarray, m: int, h_step: int):
    """Features tailored to exact step h_step (1-indexed)."""
    n = len(dn)
    last_d = float(base[0])
    ema3 = float(base[3])
    s_5 = float(base[6])
    s_8 = float(base[7])
    s_all = float(base[10])
    rwd_slope = float(base[13])

    # Damped multipliers sum_{j=1}^h phi^j
    d80 = 0.80 * (1.0 - (0.80 ** h_step)) / 0.20
    d90 = 0.90 * (1.0 - (0.90 ** h_step)) / 0.10
    d95 = 0.95 * (1.0 - (0.95 ** h_step)) / 0.05

    proj_lin_all = ema3 + h_step * s_all
    proj_theta = ema3 + 0.5 * h_step * s_all
    proj_d80_short = last_d + d80 * s_5
    proj_d90_med = last_d + d90 * s_8
    proj_d95_all = ema3 + d95 * s_all
    proj_rwd = last_d + h_step * rwd_slope

    target_phase = (n + h_step - 1) % m
    s_hat = float(s_vec[target_phase]) if m > 1 else 0.0

    # Same-season historical observations from 1, 2, 3 seasonal cycles ago
    if m > 1:
        # Most recent index in [0..n-1] congruent to target_phase mod m
        rem = (n - 1 - target_phase) % m
        idx1 = (n - 1) - rem
        same_1 = float(ly_norm[idx1]) if idx1 >= 0 else last_d + s_hat
        same_2 = float(ly_norm[idx1 - m]) if idx1 - m >= 0 else same_1
        same_3 = float(ly_norm[idx1 - 2 * m]) if idx1 - 2 * m >= 0 else same_2
        seas_yoy = same_1 - same_2
    else:
        same_1 = float(ly_norm[-1])
        same_2 = float(ly_norm[-2]) if n >= 2 else same_1
        same_3 = float(ly_norm[-3]) if n >= 3 else same_2
        seas_yoy = same_1 - same_2

    step_f = np.array([
        float(h_step),
        proj_lin_all,
        proj_theta,
        proj_d80_short,
        proj_d90_med,
        proj_d95_all,
        proj_rwd,
        s_hat,
        same_1,
        same_2,
        same_3,
        seas_yoy,
    ], dtype=np.float32)
    return np.concatenate([base, step_f]), s_hat


def build_lgb_dataset_for_group(series_records, m: int, h: int, is_train: bool = True, max_windows: int = 32):
    X_by_step = [[] for _ in range(h)]
    y_deseas_by_step = [[] for _ in range(h)]
    y_rawlog_by_step = [[] for _ in range(h)]
    w_list = []
    meta_list = []  # (s_idx, anchor, s_vec)

    for s_idx, rec in enumerate(series_records):
        y_raw = np.asarray(rec["y"], dtype=np.float64)
        ly = np.log(np.maximum(y_raw, 1e-8))
        n = len(ly)
        cat_idx = CAT_TO_IDX.get(str(rec.get("category", "OTHER")), 5)

        if is_train:
            min_hist = max(6, m + 2)
            if n < min_hist + h:
                continue
            ends = list(range(min_hist, n - h + 1))
            if len(ends) > max_windows:
                recent = ends[-(max_windows // 2):]
                earlier = ends[:-(max_windows // 2)]
                step = max(1, len(earlier) // max(1, max_windows - len(recent)))
                ends = earlier[::step] + recent
            n_win = len(ends)
        else:
            ends = [n]
            n_win = 1

        for end_t in ends:
            hist = ly[:end_t]
            base, anchor, s_vec, dn, ly_norm = _extract_base_window_features(hist, m, cat_idx)
            s_hats = np.zeros(h, dtype=np.float64)
            for step_i in range(h):
                feat_vec, s_hat = _step_specific_features(base, dn, ly_norm, s_vec, m, step_i + 1)
                X_by_step[step_i].append(feat_vec)
                s_hats[step_i] = s_hat
                if is_train:
                    target_log = float(ly[end_t + step_i] - anchor)
                    y_rawlog_by_step[step_i].append(target_log)
                    y_deseas_by_step[step_i].append(target_log - s_hat)

            meta_list.append((s_idx, anchor, s_hats))
            if is_train:
                age = (n - h) - end_t
                w_list.append((1.0 / (n_win ** 0.75)) * (0.985 ** age))

    X_arrs = [np.stack( xl, axis=0 ) for xl in X_by_step]
    if not is_train:
        return {"X": X_arrs, "meta": meta_list}

    w_arr = np.asarray(w_list, dtype=np.float32)
    w_arr /= np.mean(w_arr)
    return {
        "X": X_arrs,
        "y_deseas": [np.asarray(yl, dtype=np.float32) for yl in y_deseas_by_step],
        "y_rawlog": [np.asarray(yl, dtype=np.float32) for yl in y_rawlog_by_step],
        "w": w_arr,
        "meta": meta_list,
    }


def train_lgb_group(series_records, m: int, h: int, mode: str = "deseas", n_jobs: int = 6, seed: int = 42):
    ds = build_lgb_dataset_for_group(series_records, m=m, h=h, is_train=True, max_windows=32)
    n_rows = len(ds["w"])
    cat_col_idx = 27  # float(cat_idx) position in base features

    params = {
        "objective": "regression_l1",
        "learning_rate": 0.045,
        "num_leaves": 31 if n_rows >= 8000 else 15,
        "min_child_samples": 40 if n_rows >= 8000 else 20,
        "subsample": 0.8,
        "subsample_freq": 1,
        "colsample_bytree": 0.8,
        "reg_alpha": 1.0,
        "reg_lambda": 2.0,
        "n_estimators": 320 if n_rows >= 8000 else 220,
        "n_jobs": n_jobs,
        "random_state": seed,
        "verbose": -1,
    }

    models = []
    targets = ds["y_deseas"] if mode == "deseas" else ds["y_rawlog"]
    for step_i in range(h):
        X_s = ds["X"][step_i].copy()
        p_step = dict(params)
        p_step["random_state"] = seed + step_i * 13
        reg = lgb.LGBMRegressor(**p_step)
        reg.fit(
            X_s,
            targets[step_i],
            sample_weight=ds["w"],
            categorical_feature=[cat_col_idx],
        )
        models.append(reg)
    return models


def predict_lgb_group(models, series_records, m: int, h: int, mode: str = "deseas"):
    ds = build_lgb_dataset_for_group(series_records, m=m, h=h, is_train=False)
    step_preds = np.zeros((len(series_records), h), dtype=np.float64)
    for step_i, reg in enumerate(models):
        step_preds[:, step_i] = reg.predict(ds["X"][step_i])

    out = [None] * len(series_records)
    for row_i, (s_idx, anchor, s_hats) in enumerate(ds["meta"]):
        y_hist = np.asarray(series_records[s_idx]["y"], dtype=np.float64)
        floor = 1e-4 * float(np.min(y_hist))
        cap = 50.0 * float(np.max(y_hist))
        log_pred = anchor + step_preds[row_i] + (s_hats if mode == "deseas" else 0.0)
        out[s_idx] = np.exp(np.clip(log_pred, math.log(floor), math.log(cap)))
    return out
