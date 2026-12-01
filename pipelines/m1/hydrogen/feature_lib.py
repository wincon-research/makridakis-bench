"""Shared feature extraction for tabular (LightGBM) and neural (PyTorch) forecasters."""

import numpy as np
import pandas as pd

FREQ_MAP = {"MONTHLY": 0, "QUARTERLY": 1, "YEARLY": 2}
CAT_MAP = {
    "DEMOGR": 0,
    "INDUST": 1,
    "INDUSTRIAL": 1,
    "MACRO1": 2,
    "MACRO2": 3,
    "MICRO1": 4,
    "MICRO2": 5,
    "MICRO3": 6,
}

MAX_W = 48
MAX_H = 18


def ols_slope(arr: np.ndarray) -> float:
    n = len(arr)
    if n < 2:
        return 0.0
    x = np.arange(n, dtype=np.float64) - (n - 1) * 0.5
    denom = float(np.sum(x * x))
    return float(np.sum(x * (arr - np.mean(arr))) / denom) if denom > 0.0 else 0.0


def safe_corr(a: np.ndarray, b: np.ndarray) -> float:
    if len(a) < 3:
        return 0.0
    sa, sb = float(np.std(a)), float(np.std(b))
    if sa < 1e-9 or sb < 1e-9:
        return 0.0
    return float(np.corrcoef(a, b)[0, 1])


def build_lgb_origin_features(log_y: np.ndarray, sl: int, horizon: int, freq_id: int, cat_id: int):
    n = len(log_y)
    anchor = float(log_y[-1])

    feats = {
        "freq_id": freq_id,
        "cat_id": cat_id,
        "sl": sl,
        "horizon": horizon,
        "hist_len": n,
        "anchor_log": anchor,
    }

    for lag in range(1, 25):
        feats[f"lag_{lag}"] = float(log_y[-1 - lag] - anchor) if n > lag else np.nan

    for alpha in [0.2, 0.5]:
        ewm = float(log_y[0])
        for v in log_y[1:]:
            ewm = alpha * float(v) + (1.0 - alpha) * ewm
        feats[f"ewm_{alpha}"] = ewm - anchor

    for w in [2, 3, 4, 6, 12, 24, 36]:
        seg = log_y[-min(n, w):] - anchor
        feats[f"rmean_{w}"] = float(np.mean(seg))
        feats[f"rmed_{w}"] = float(np.median(seg))
        feats[f"rstd_{w}"] = float(np.std(seg)) if len(seg) > 1 else 0.0
        feats[f"rmin_{w}"] = float(np.min(seg))
        feats[f"rmax_{w}"] = float(np.max(seg))

    for w in [4, 6, 12, 24, 48]:
        feats[f"slope_{w}"] = ols_slope(log_y[-min(n, w):])
    feats["slope_all"] = ols_slope(log_y)
    feats["slope_accel"] = feats["slope_6"] - feats["slope_24"]

    if n >= 3:
        diffs = np.diff(log_y)
        feats["diff1_last"] = float(diffs[-1])
        feats["diff1_mean_6"] = float(np.mean(diffs[-min(len(diffs), 6):]))
        feats["diff1_std_12"] = float(np.std(diffs[-min(len(diffs), 12):]))
        feats["diff1_abs_mean_12"] = float(np.mean(np.abs(diffs[-min(len(diffs), 12):])))
        feats["acf1"] = safe_corr(log_y[1:], log_y[:-1])
    else:
        feats["diff1_last"] = 0.0
        feats["diff1_mean_6"] = 0.0
        feats["diff1_std_12"] = 0.0
        feats["diff1_abs_mean_12"] = 0.0
        feats["acf1"] = 0.0

    season_means = np.zeros(max(sl, 1), dtype=np.float64)
    if sl > 1 and n >= sl + 2:
        sdiff = log_y[sl:] - log_y[:-sl]
        feats["sdiff_last"] = float(sdiff[-1])
        feats["sdiff_mean"] = float(np.mean(sdiff[-min(len(sdiff), sl):]))
        feats["sdiff_std"] = float(np.std(sdiff))
        feats["acf_s"] = safe_corr(log_y[sl:], log_y[:-sl])
        tail = log_y[-min(n, 3 * sl):]
        tail_centered = tail - np.mean(tail)
        for k in range(1, sl + 1):
            idxs = [
                len(tail_centered) - m * sl + k - 1
                for m in range(1, 5)
                if 0 <= len(tail_centered) - m * sl + k - 1 < len(tail_centered)
            ]
            season_means[k - 1] = float(np.mean(tail_centered[idxs])) if idxs else 0.0
        vd = float(np.var(tail_centered))
        feats["season_strength"] = float(np.var(season_means) / (vd + 1e-6)) if vd > 1e-9 else 0.0
    else:
        feats["sdiff_last"] = 0.0
        feats["sdiff_mean"] = 0.0
        feats["sdiff_std"] = 0.0
        feats["acf_s"] = 0.0
        feats["season_strength"] = 0.0

    return anchor, feats, season_means


def expand_lgb_steps(log_y: np.ndarray, sl: int, horizon: int, anchor: float, base_feats: dict, smeans: np.ndarray, max_step=None):
    n = len(log_y)
    H = horizon if max_step is None else max_step
    rows = []
    sl_safe = max(sl, 1)
    for step in range(1, H + 1):
        f = dict(base_feats)
        f["step"] = step
        f["step_frac"] = step / float(horizon)
        f["sin_s"] = float(np.sin(2.0 * np.pi * step / float(sl_safe)))
        f["cos_s"] = float(np.cos(2.0 * np.pi * step / float(sl_safe)))

        m1 = (step - 1) // sl_safe + 1
        lag_idx1 = m1 * sl_safe - step
        lag_idx2 = (m1 + 1) * sl_safe - step
        f["same_s_lag1"] = (log_y[-1 - lag_idx1] - anchor) if (0 <= lag_idx1 < n) else np.nan
        f["same_s_lag2"] = (log_y[-1 - lag_idx2] - anchor) if (0 <= lag_idx2 < n) else np.nan
        f["same_s_mean"] = smeans[(step - 1) % sl_safe] if sl > 1 else 0.0
        f["lin_extrap_12"] = f["slope_12"] * step
        f["lin_extrap_all"] = f["slope_all"] * step
        f["damp_extrap_12"] = f["slope_12"] * (1.0 - 0.90 ** step) / 0.10
        f["damp_extrap_24"] = f["slope_24"] * (1.0 - 0.90 ** step) / 0.10
        f["smoothed_prior"] = f["ewm_0.5"] + f["same_s_mean"] + f["damp_extrap_12"]
        rows.append(f)
    return rows


def make_lgb_eval_df(series_list):
    feat_rows, meta = [], []
    for r in series_list:
        y = np.asarray(r["y"], dtype=np.float64)
        log_y = np.log(np.maximum(y, 1e-6))
        sl, h = int(r["season_length"]), int(r["horizon"])
        fid = FREQ_MAP.get(r.get("frequency", "MONTHLY"), 0)
        cid = CAT_MAP.get(r.get("category", ""), -1)
        anchor, base_f, sm = build_lgb_origin_features(log_y, sl, h, fid, cid)
        s_feats = expand_lgb_steps(log_y, sl, h, anchor, base_f, sm, max_step=h)
        for k, sf in enumerate(s_feats):
            feat_rows.append(sf)
            meta.append((r["series_id"], k + 1, anchor))
    return pd.DataFrame(feat_rows), meta


def extract_nn_sample(log_y: np.ndarray, sl: int, h: int, freq_id: int, cat_id: int):
    n = len(log_y)
    anc_w = min(n, max(3, sl))
    anchor = float(np.median(log_y[-anc_w:]))

    seq = np.zeros((MAX_W, 5), dtype=np.float32)
    take = min(n, MAX_W)
    vals = log_y[-take:] - anchor
    start = MAX_W - take
    seq[start:, 0] = np.clip(vals, -4.0, 4.0)
    seq[start:, 1] = 1.0
    idx = np.arange(-take + 1, 1, dtype=np.float32)
    if sl > 1:
        seq[start:, 2] = np.sin(2.0 * np.pi * idx / float(sl))
        seq[start:, 3] = np.cos(2.0 * np.pi * idx / float(sl))
    if take >= 2:
        d = np.diff(vals, prepend=vals[0])
        seq[start:, 4] = np.clip(d, -2.0, 2.0)

    sprior = np.zeros(MAX_H, dtype=np.float32)
    sprior_med = np.zeros(MAX_H, dtype=np.float32)
    if sl > 1 and n >= sl:
        use_h = min(h, MAX_H)
        for step in range(1, use_h + 1):
            m1 = (step - 1) // sl + 1
            idxs = []
            for m in range(m1, m1 + 5):
                li = m * sl - step
                if 0 <= li < n:
                    idxs.append(log_y[-1 - li] - anchor)
            if idxs:
                sprior[step - 1] = float(np.clip(np.mean(idxs), -4.0, 4.0))
                sprior_med[step - 1] = float(np.clip(np.median(idxs), -4.0, 4.0))

    feats = []
    for w in [1, 2, 3, 6, 12, 24]:
        seg = log_y[-min(n, w):] - anchor
        feats.extend([float(np.mean(seg)), float(np.median(seg)), float(np.std(seg)) if len(seg) > 1 else 0.0])
    for w in [4, 8, 12, 24, n]:
        feats.append(ols_slope(log_y[-min(n, w):]))
    diffs = np.diff(log_y[-min(n, 24):]) if n >= 2 else np.array([0.0])
    feats.extend([
        np.log1p(n) / 5.0,
        float(sl) / 12.0,
        float(h) / 18.0,
        float(log_y[-1] - anchor),
        float(diffs[-1]),
        float(np.mean(np.abs(diffs))),
        float(np.std(diffs)),
    ])
    snum = np.clip(np.array(feats, dtype=np.float32), -5.0, 5.0)
    return anchor, seq, sprior, sprior_med, snum, freq_id, (cat_id + 1 if cat_id >= 0 else 0)
