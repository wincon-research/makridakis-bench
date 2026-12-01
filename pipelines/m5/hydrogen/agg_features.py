"""Shared hierarchy builder and aggregate feature extractor (Levels 0..8)."""

import numpy as np
import pandas as pd
import scipy.sparse as sp


def build_hierarchy_matrix(meta: pd.DataFrame):
    """Build sparse (n_agg, n_bottom) aggregation matrix and level slices."""
    n_bottom = len(meta)
    levels_cols = [
        [],
        ["state_id"],
        ["store_id"],
        ["cat_id"],
        ["dept_id"],
        ["state_id", "cat_id"],
        ["state_id", "dept_id"],
        ["store_id", "cat_id"],
        ["store_id", "dept_id"],
        ["item_id"],
        ["item_id", "state_id"],
        ["series_id"],
    ]
    rows, cols, level_slices = [], [], []
    level_names = [
        "Total", "State", "Store", "Category", "Department",
        "State_Category", "State_Dept", "Store_Category", "Store_Dept",
        "Item", "Item_State", "Bottom"
    ]
    cur_row = 0
    bottom_idx = np.arange(n_bottom, dtype=np.int32)
    for lvl_cols in levels_cols:
        start = cur_row
        if not lvl_cols:
            rows.append(np.zeros(n_bottom, dtype=np.int32))
            cols.append(bottom_idx)
            cur_row += 1
        elif lvl_cols == ["series_id"]:
            rows.append(np.arange(cur_row, cur_row + n_bottom, dtype=np.int32))
            cols.append(bottom_idx)
            cur_row += n_bottom
        else:
            key = pd.MultiIndex.from_frame(meta[lvl_cols]) if len(lvl_cols) > 1 else meta[lvl_cols[0]]
            codes, _ = pd.factorize(key, sort=True)
            n_grp = int(codes.max()) + 1
            rows.append(cur_row + codes.astype(np.int32))
            cols.append(bottom_idx)
            cur_row += n_grp
        level_slices.append((start, cur_row))

    S = sp.csr_matrix(
        (np.ones(len(np.concatenate(rows)), dtype=np.float32), (np.concatenate(rows), np.concatenate(cols))),
        shape=(cur_row, n_bottom)
    )
    return S, level_slices, level_names


def compute_agg_snap(S_agg, meta: pd.DataFrame, cal_df: pd.DataFrame) -> np.ndarray:
    """Compute state-weighted SNAP exposure (n_agg, n_cal) for Levels 0..8."""
    st_codes = pd.factorize(meta["state_id"], sort=True)[0]
    st_onehot = np.eye(3, dtype=np.float32)[st_codes]
    agg_snap_w = (S_agg @ st_onehot) / np.maximum(S_agg.sum(axis=1).A, 1.0)
    snap_mat = cal_df[["snap_CA", "snap_TX", "snap_WI"]].values.astype(np.float32)
    return (agg_snap_w @ snap_mat.T).astype(np.float32)


def build_agg_features_for_origin(
    agg_y: np.ndarray,
    agg_snap: np.ndarray,
    agg_lvl: np.ndarray,
    cal_df: pd.DataFrame,
    t0: int,
    steps: np.ndarray,
):
    """Build normalized ratio features for Levels 0..8 at origin t0."""
    e_agg = agg_y.shape[0]
    k56 = min(56, t0)
    m56 = np.maximum(agg_y[:, t0 - k56:t0].mean(axis=1), 1.0)
    m7 = agg_y[:, t0 - min(7, t0):t0].mean(axis=1) / m56
    m14 = agg_y[:, t0 - min(14, t0):t0].mean(axis=1) / m56
    m28 = agg_y[:, t0 - min(28, t0):t0].mean(axis=1) / m56
    m112 = agg_y[:, t0 - min(112, t0):t0].mean(axis=1) / m56
    m364 = agg_y[:, t0 - min(364, t0):t0].mean(axis=1) / m56

    wday_56 = cal_df["wday"].values[t0 - k56:t0] - 1
    k140 = min(140, t0)
    wday_140 = cal_df["wday"].values[t0 - k140:t0] - 1
    dow56 = np.zeros((e_agg, 7), dtype=np.float32)
    dow140 = np.zeros((e_agg, 7), dtype=np.float32)
    for d in range(7):
        mk56 = (wday_56 == d)
        dow56[:, d] = agg_y[:, t0 - k56:t0][:, mk56].mean(axis=1) / m56 if mk56.any() else 1.0
        mk140 = (wday_140 == d)
        dow140[:, d] = agg_y[:, t0 - k140:t0][:, mk140].mean(axis=1) / m56 if mk140.any() else m112

    k180 = min(180, t0)
    snap_180 = agg_snap[:, t0 - k180:t0]
    y180_norm = agg_y[:, t0 - k180:t0] / m56[:, None]
    snap_lift = (
        (y180_norm * snap_180).sum(axis=1) / np.maximum(snap_180.sum(axis=1), 1.0)
        - (y180_norm * (1.0 - snap_180)).sum(axis=1) / np.maximum((1.0 - snap_180).sum(axis=1), 1.0)
    )

    rows = []
    for h in steps:
        t_tgt = t0 + int(h) - 1
        wd = int(cal_df["wday"].values[t_tgt]) - 1
        ly = t_tgt - 364
        ly_val = agg_y[:, ly - 3:ly + 4].mean(axis=1) / m56 if (ly >= 3 and ly + 4 <= t0) else m364
        X = np.column_stack([
            np.full(e_agg, float(h), dtype=np.float32),
            np.full(e_agg, float(cal_df["wday"].values[t_tgt]), dtype=np.float32),
            np.full(e_agg, float(cal_df["dom"].values[t_tgt]), dtype=np.float32),
            np.full(e_agg, float(cal_df["month"].values[t_tgt]), dtype=np.float32),
            np.full(e_agg, float(cal_df["woy"].values[t_tgt]), dtype=np.float32),
            np.full(e_agg, float(cal_df["sin_dow"].values[t_tgt]), dtype=np.float32),
            np.full(e_agg, float(cal_df["cos_dow"].values[t_tgt]), dtype=np.float32),
            np.full(e_agg, float(cal_df["sin_dom"].values[t_tgt]), dtype=np.float32),
            np.full(e_agg, float(cal_df["cos_dom"].values[t_tgt]), dtype=np.float32),
            np.full(e_agg, float(cal_df["sin_doy"].values[t_tgt]), dtype=np.float32),
            np.full(e_agg, float(cal_df["cos_doy"].values[t_tgt]), dtype=np.float32),
            agg_snap[:, t_tgt],
            agg_snap[:, t_tgt] * snap_lift,
            snap_lift,
            np.full(e_agg, float(cal_df["ev1_code"].values[t_tgt]), dtype=np.float32),
            np.full(e_agg, float(cal_df["et1_code"].values[t_tgt]), dtype=np.float32),
            np.full(e_agg, float(cal_df["has_ev"].values[t_tgt]), dtype=np.float32),
            np.full(e_agg, float(cal_df["ev_next1"].values[t_tgt]), dtype=np.float32),
            np.full(e_agg, float(cal_df["ev_prev1"].values[t_tgt]), dtype=np.float32),
            np.full(e_agg, float(cal_df["is_christmas"].values[t_tgt]), dtype=np.float32),
            agg_lvl.astype(np.float32),
            np.arange(e_agg, dtype=np.float32),
            np.log1p(m56),
            m7, m14, m28, m112, m364,
            dow56[:, wd], dow140[:, wd],
            ly_val,
        ])
        rows.append(X)
    return np.vstack(rows).astype(np.float32), m56
