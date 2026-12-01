"""Dynamic feature extraction for M5 forecasting (used by training and inference)."""

import numpy as np
import pandas as pd


def prepare_calendar_features(cal: pd.DataFrame) -> pd.DataFrame:
    """Build numeric/categorical calendar feature table aligned with calendar rows."""
    df = pd.DataFrame(index=np.arange(len(cal)))
    dates = pd.to_datetime(cal["date"])
    wday = cal["wday"].values.astype(np.int16)  # 1=Sat..7=Fri
    dom = dates.dt.day.values.astype(np.int16)
    month = cal["month"].values.astype(np.int16)
    woy = dates.dt.isocalendar().week.values.astype(np.int16)
    doy = dates.dt.dayofyear.values.astype(np.int16)

    df["wday"] = wday
    df["is_wknd"] = ((wday == 1) | (wday == 2)).astype(np.float32)
    df["dom"] = dom
    df["month"] = month
    df["woy"] = woy

    df["sin_dow"] = np.sin(2 * np.pi * wday / 7.0).astype(np.float32)
    df["cos_dow"] = np.cos(2 * np.pi * wday / 7.0).astype(np.float32)
    df["sin_dom"] = np.sin(2 * np.pi * dom / 31.0).astype(np.float32)
    df["cos_dom"] = np.cos(2 * np.pi * dom / 31.0).astype(np.float32)
    df["sin_doy"] = np.sin(2 * np.pi * doy / 365.25).astype(np.float32)
    df["cos_doy"] = np.cos(2 * np.pi * doy / 365.25).astype(np.float32)

    df["snap_CA"] = cal["snap_CA"].values.astype(np.float32)
    df["snap_TX"] = cal["snap_TX"].values.astype(np.float32)
    df["snap_WI"] = cal["snap_WI"].values.astype(np.float32)

    ev1 = cal["event_name_1"].fillna("None").astype(str)
    et1 = cal["event_type_1"].fillna("None").astype(str)
    ev2 = cal["event_name_2"].fillna("None").astype(str)

    ev_vocab = {
        "None": 0, "SuperBowl": 1, "ValentinesDay": 2, "PresidentsDay": 3, "LentStart": 4,
        "LentWeek2": 5, "StPatricksDay": 6, "Purim End": 7, "OrthodoxEaster": 8, "Pesach End": 9,
        "Cinco De Mayo": 10, "Mother's day": 11, "MemorialDay": 12, "NBAFinalsStart": 13,
        "NBAFinalsEnd": 14, "Father's day": 15, "IndependenceDay": 16, "Ramadan starts": 17,
        "Eid al-Fitr": 18, "LaborDay": 19, "ColumbusDay": 20, "Halloween": 21, "EidAlAdha": 22,
        "VeteransDay": 23, "Thanksgiving": 24, "Christmas": 25, "Chanukah End": 26, "NewYear": 27,
        "OrthodoxChristmas": 28, "MartinLutherKingDay": 29, "Easter": 30,
    }
    et_vocab = {"None": 0, "Sporting": 1, "Cultural": 2, "National": 3, "Religious": 4}
    df["ev1_code"] = ev1.map(lambda x: ev_vocab.get(x, 31)).astype(np.int16)
    df["et1_code"] = et1.map(lambda x: et_vocab.get(x, 5)).astype(np.int16)
    df["has_ev2"] = (ev2 != "None").astype(np.float32)
    df["is_christmas"] = ((month == 12) & (dom == 25)).astype(np.float32)
    has_ev = (ev1 != "None").values.astype(np.float32)
    df["has_ev"] = has_ev
    df["ev_next1"] = np.roll(has_ev, -1)
    df.loc[df.index[-1], "ev_next1"] = 0.0
    df["ev_prev1"] = np.roll(has_ev, 1)
    df.loc[df.index[0], "ev_prev1"] = 0.0
    return df


def prepare_meta_codes(meta: pd.DataFrame) -> dict:
    """Encode hierarchy metadata into integer codes and group indices."""
    codes = {}
    for col in ["item_id", "dept_id", "cat_id", "store_id", "state_id"]:
        uniq = sorted(meta[col].unique().tolist())
        mapping = {v: i for i, v in enumerate(uniq)}
        codes[col] = meta[col].map(mapping).values.astype(np.int32)
    sd = meta["store_id"] + "_" + meta["dept_id"]
    uniq_sd = sorted(sd.unique().tolist())
    sd_map = {v: i for i, v in enumerate(uniq_sd)}
    codes["store_dept"] = sd.map(sd_map).values.astype(np.int32)
    codes["n_items"] = int(codes["item_id"].max() + 1)
    codes["n_sd"] = int(codes["store_dept"].max() + 1)
    return codes


def compute_origin_features(
    y: np.ndarray,
    price_mat: np.ndarray,
    cal_df: pd.DataFrame,
    meta_codes: dict,
    t0: int,
) -> dict:
    """Compute series-level features strictly from y[:, :t0] and prices[:, :t0]."""
    n_s = y.shape[0]
    y_hist = y[:, :t0]

    def tail_mean(w):
        k = min(w, t0)
        return y_hist[:, -k:].mean(axis=1)

    def tail_std(w):
        k = min(w, t0)
        return y_hist[:, -k:].std(axis=1)

    m7 = tail_mean(7)
    m14 = tail_mean(14)
    m28 = tail_mean(28)
    m56 = tail_mean(56)
    m112 = tail_mean(112)
    m364 = tail_mean(364)

    s7 = tail_std(7)
    s28 = tail_std(28)
    s56 = tail_std(56)

    k28 = min(28, t0)
    k56 = min(56, t0)
    z28 = (y_hist[:, -k28:] == 0).mean(axis=1).astype(np.float32)
    z56 = (y_hist[:, -k56:] == 0).mean(axis=1).astype(np.float32)
    nz_cnt56 = (y_hist[:, -k56:] > 0).sum(axis=1).astype(np.float32)
    nz_mean56 = y_hist[:, -k56:].sum(axis=1) / np.maximum(nz_cnt56, 1.0)

    k180 = min(180, t0)
    rev_nz = (y_hist[:, -k180:][:, ::-1] > 0)
    has_nz = rev_nz.any(axis=1)
    consec_zeros = np.where(has_nz, np.argmax(rev_nz, axis=1), k180).astype(np.float32)

    k120 = min(120, t0)
    w_fast = np.power(0.85, np.arange(k120 - 1, -1, -1, dtype=np.float32))
    w_fast /= w_fast.sum()
    ewm_fast = (y_hist[:, -k120:] * w_fast[None, :]).sum(axis=1)
    w_slow = np.power(0.95, np.arange(k120 - 1, -1, -1, dtype=np.float32))
    w_slow /= w_slow.sum()
    ewm_slow = (y_hist[:, -k120:] * w_slow[None, :]).sum(axis=1)

    k56d = min(56, t0)
    k140d = min(140, t0)
    wday_56 = cal_df["wday"].values[t0 - k56d:t0] - 1
    wday_140 = cal_df["wday"].values[t0 - k140d:t0] - 1
    dow_mean_56 = np.zeros((n_s, 7), dtype=np.float32)
    dow_mean_140 = np.zeros((n_s, 7), dtype=np.float32)
    for d in range(7):
        mk56 = (wday_56 == d)
        dow_mean_56[:, d] = y_hist[:, t0 - k56d:t0][:, mk56].mean(axis=1) if mk56.any() else m56
        mk140 = (wday_140 == d)
        dow_mean_140[:, d] = y_hist[:, t0 - k140d:t0][:, mk140].mean(axis=1) if mk140.any() else m112

    state_codes = meta_codes["state_id"]
    snap_hist = np.zeros((n_s, k180), dtype=np.float32)
    for st_i, col in enumerate(["snap_CA", "snap_TX", "snap_WI"]):
        mk = (state_codes == st_i)
        if mk.any():
            snap_hist[mk] = cal_df[col].values[t0 - k180:t0][None, :]
    y180 = y_hist[:, -k180:]
    snap_cnt = np.maximum(snap_hist.sum(axis=1), 1.0)
    nonsnap_cnt = np.maximum((1.0 - snap_hist).sum(axis=1), 1.0)
    snap_mean = (y180 * snap_hist).sum(axis=1) / snap_cnt
    nonsnap_mean = (y180 * (1.0 - snap_hist)).sum(axis=1) / nonsnap_cnt
    snap_lift = (snap_mean + 0.1) / (nonsnap_mean + 0.1)

    # Cross-store item aggregates
    item_codes = meta_codes["item_id"]
    n_items = meta_codes["n_items"]
    item_cnt = np.maximum(np.bincount(item_codes, minlength=n_items).astype(np.float32), 1.0)
    item_m7 = (np.bincount(item_codes, weights=m7, minlength=n_items) / item_cnt)[item_codes].astype(np.float32)
    item_m28 = (np.bincount(item_codes, weights=m28, minlength=n_items) / item_cnt)[item_codes].astype(np.float32)
    item_m112 = (np.bincount(item_codes, weights=m112, minlength=n_items) / item_cnt)[item_codes].astype(np.float32)
    item_dow_56 = np.zeros((n_s, 7), dtype=np.float32)
    for d in range(7):
        item_dow_56[:, d] = (np.bincount(item_codes, weights=dow_mean_56[:, d], minlength=n_items) / item_cnt)[item_codes]

    # Store-dept aggregates
    sd_codes = meta_codes["store_dept"]
    n_sd = meta_codes["n_sd"]
    sd_cnt = np.maximum(np.bincount(sd_codes, minlength=n_sd).astype(np.float32), 1.0)
    sd_m7 = (np.bincount(sd_codes, weights=m7, minlength=n_sd) / sd_cnt)[sd_codes].astype(np.float32)
    sd_m28 = (np.bincount(sd_codes, weights=m28, minlength=n_sd) / sd_cnt)[sd_codes].astype(np.float32)
    sd_m112 = (np.bincount(sd_codes, weights=m112, minlength=n_sd) / sd_cnt)[sd_codes].astype(np.float32)

    # Fast price stats (sample weekly for speed over history since prices are weekly!)
    p_hist_w = price_mat[:, :t0:7]
    p_valid_w = ~np.isnan(p_hist_w)
    release_age = (p_valid_w.sum(axis=1) * 7.0).astype(np.float32)
    p_zero = np.where(p_valid_w, p_hist_w, 0.0)
    p_cnt = np.maximum(p_valid_w.sum(axis=1), 1).astype(np.float32)
    p_last = np.where(np.isnan(price_mat[:, t0 - 1]), 0.0, price_mat[:, t0 - 1]).astype(np.float32)
    p_mean = np.where(p_valid_w.any(axis=1), p_zero.sum(axis=1) / p_cnt, p_last).astype(np.float32)
    p_min = np.where(p_valid_w.any(axis=1), np.where(p_valid_w, p_hist_w, 1e9).min(axis=1), p_last).astype(np.float32)
    p_max = np.where(p_valid_w.any(axis=1), np.where(p_valid_w, p_hist_w, -1e9).max(axis=1), p_last).astype(np.float32)

    p28 = price_mat[:, max(0, t0 - 28):t0]
    p28_v = ~np.isnan(p28)
    p_last28 = np.where(p28_v.any(axis=1), np.where(p28_v, p28, 0.0).sum(axis=1) / np.maximum(p28_v.sum(axis=1), 1), p_last).astype(np.float32)

    # RMSSE scale denominator (last 730d or full history)
    k_sc = min(t0, 730)
    y_sc = y_hist[:, -k_sc:]
    nz_any = (y_sc != 0).any(axis=1)
    first_nz = np.argmax(y_sc != 0, axis=1)
    d2 = np.diff(y_sc, axis=1) ** 2
    csum_d2 = np.concatenate([np.zeros((n_s, 1), dtype=np.float32), np.cumsum(d2, axis=1)], axis=1)
    denom_len = np.maximum(k_sc - 1 - first_nz, 1).astype(np.float32)
    scale = np.where(nz_any, (csum_d2[:, -1] - csum_d2[np.arange(n_s), np.minimum(first_nz, k_sc - 1)]) / denom_len, 1.0)
    scale = np.maximum(scale, 1e-4).astype(np.float32)

    return {
        "m7": m7, "m14": m14, "m28": m28, "m56": m56, "m112": m112, "m364": m364,
        "s7": s7, "s28": s28, "s56": s56,
        "z28": z28, "z56": z56, "nz_mean56": nz_mean56, "consec_zeros": consec_zeros,
        "ewm_fast": ewm_fast, "ewm_slow": ewm_slow,
        "trend_7_28": (m7 + 0.1) / (m28 + 0.1),
        "trend_28_112": (m28 + 0.1) / (m112 + 0.1),
        "trend_56_364": (m56 + 0.1) / (m364 + 0.1),
        "dow_mean_56": dow_mean_56,
        "dow_mean_140": dow_mean_140,
        "item_dow_56": item_dow_56,
        "snap_lift": snap_lift,
        "item_m7": item_m7, "item_m28": item_m28, "item_m112": item_m112,
        "sd_m7": sd_m7, "sd_m28": sd_m28, "sd_m112": sd_m112,
        "sd_trend": (sd_m28 + 0.1) / (sd_m112 + 0.1),
        "release_age": release_age,
        "p_mean": p_mean, "p_min": p_min, "p_max": p_max, "p_last28": p_last28,
        "scale_sqrt": np.sqrt(scale).astype(np.float32),
        "dollar_28": (m28 * 28.0 * p_last28).astype(np.float32),
    }


DIRECT_FEATURE_NAMES = [
    "step", "wday", "is_wknd", "dom", "month", "woy",
    "sin_dow", "cos_dow", "sin_dom", "cos_dom", "sin_doy", "cos_doy",
    "snap", "ev1_code", "et1_code", "has_ev2", "is_christmas", "has_ev", "ev_next1", "ev_prev1",
    "dept_id", "cat_id", "store_id", "state_id", "store_dept",
    "sell_price", "price_rel_mean", "price_rel_last28", "price_norm", "price_cents",
    "price_diff_7", "price_diff_28", "release_age",
    "m7", "m14", "m28", "m56", "m112", "m364",
    "s7", "s28", "s56",
    "z28", "z56", "nz_mean56", "consec_zeros",
    "ewm_fast", "ewm_slow",
    "trend_7_28", "trend_28_112", "trend_56_364",
    "dow_m56", "dow_m140", "dow_ratio_56", "item_dow_m56",
    "snap_lift", "snap_x_lift",
    "item_m7", "item_m28", "item_m112", "sd_m7", "sd_m28", "sd_m112", "sd_trend",
    "y_lag_364_w7", "scale_sqrt",
]

CAT_FEATURES = ["wday", "ev1_code", "et1_code", "dept_id", "cat_id", "store_id", "state_id", "store_dept"]


def build_direct_matrix_for_origin(
    y: np.ndarray,
    price_mat: np.ndarray,
    cal_df: pd.DataFrame,
    meta_codes: dict,
    t0: int,
    steps: np.ndarray,
    orig_feats: dict = None,
) -> np.ndarray:
    """Build (n_series * len(steps), n_features) float32 matrix for one origin t0 and given steps (1-indexed)."""
    if orig_feats is None:
        orig_feats = compute_origin_features(y, price_mat, cal_df, meta_codes, t0)

    n_s = y.shape[0]
    n_steps = len(steps)
    n_rows = n_s * n_steps
    n_cols = len(DIRECT_FEATURE_NAMES)
    X = np.empty((n_rows, n_cols), dtype=np.float32)

    state_codes = meta_codes["state_id"]
    snap_cols = np.column_stack([
        cal_df["snap_CA"].values,
        cal_df["snap_TX"].values,
        cal_df["snap_WI"].values,
    ]).astype(np.float32)

    cal_arrs = {k: cal_df[k].values.astype(np.float32) for k in [
        "wday", "is_wknd", "dom", "month", "woy",
        "sin_dow", "cos_dow", "sin_dom", "cos_dom", "sin_doy", "cos_doy",
        "ev1_code", "et1_code", "has_ev2", "is_christmas", "has_ev", "ev_next1", "ev_prev1",
    ]}

    for j, h in enumerate(steps):
        t_tgt = t0 + int(h) - 1
        sl = slice(j * n_s, (j + 1) * n_s)

        X[sl, 0] = float(h)
        for ci, cname in enumerate(["wday", "is_wknd", "dom", "month", "woy",
                                    "sin_dow", "cos_dow", "sin_dom", "cos_dom", "sin_doy", "cos_doy",
                                    "ev1_code", "et1_code", "has_ev2", "is_christmas", "has_ev", "ev_next1", "ev_prev1"], start=1):
            X[sl, ci] = cal_arrs[cname][t_tgt]

        snap_val = snap_cols[t_tgt, state_codes]
        X[sl, 12] = snap_val

        X[sl, 20] = meta_codes["dept_id"]
        X[sl, 21] = meta_codes["cat_id"]
        X[sl, 22] = meta_codes["store_id"]
        X[sl, 23] = state_codes
        X[sl, 24] = meta_codes["store_dept"]

        p_t = price_mat[:, t_tgt]
        p_t_clean = np.where(np.isnan(p_t), orig_feats["p_last28"], p_t)
        p_m7 = price_mat[:, max(0, t_tgt - 7)]
        p_m28 = price_mat[:, max(0, t_tgt - 28)]
        X[sl, 25] = p_t_clean
        X[sl, 26] = p_t_clean / np.maximum(orig_feats["p_mean"], 0.01)
        X[sl, 27] = p_t_clean / np.maximum(orig_feats["p_last28"], 0.01)
        X[sl, 28] = (p_t_clean - orig_feats["p_min"]) / np.maximum(orig_feats["p_max"] - orig_feats["p_min"], 0.01)
        X[sl, 29] = np.mod(p_t_clean, 1.0)
        X[sl, 30] = np.where(np.isnan(p_m7), 0.0, p_t_clean - p_m7)
        X[sl, 31] = np.where(np.isnan(p_m28), 0.0, p_t_clean - p_m28)
        X[sl, 32] = orig_feats["release_age"] + float(h)

        for ci, fname in enumerate([
            "m7", "m14", "m28", "m56", "m112", "m364",
            "s7", "s28", "s56",
            "z28", "z56", "nz_mean56", "consec_zeros",
            "ewm_fast", "ewm_slow",
            "trend_7_28", "trend_28_112", "trend_56_364",
        ], start=33):
            X[sl, ci] = orig_feats[fname]

        wday_idx = int(cal_arrs["wday"][t_tgt]) - 1
        dm56 = orig_feats["dow_mean_56"][:, wday_idx]
        dm140 = orig_feats["dow_mean_140"][:, wday_idx]
        X[sl, 51] = dm56
        X[sl, 52] = dm140
        X[sl, 53] = (dm56 + 0.05) / (orig_feats["m56"] + 0.05)
        X[sl, 54] = orig_feats["item_dow_56"][:, wday_idx]

        X[sl, 55] = orig_feats["snap_lift"]
        X[sl, 56] = snap_val * orig_feats["snap_lift"]

        for ci, fname in enumerate(["item_m7", "item_m28", "item_m112", "sd_m7", "sd_m28", "sd_m112", "sd_trend"], start=57):
            X[sl, ci] = orig_feats[fname]

        ly_center = t_tgt - 364
        if ly_center >= 3 and ly_center + 4 <= t0:
            X[sl, 64] = y[:, ly_center - 3:ly_center + 4].mean(axis=1)
        elif ly_center >= 0 and ly_center < t0:
            X[sl, 64] = y[:, max(0, ly_center - 3):min(t0, ly_center + 4)].mean(axis=1)
        else:
            X[sl, 64] = orig_feats["m364"]

        X[sl, 65] = orig_feats["scale_sqrt"]

    return X
