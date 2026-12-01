"""Shared feature construction for recursive daily forecasts."""
import json
import numpy as np
import pandas as pd

N_FEAT = 26

def build_price_day(meta_store, meta_item, cal, price_csv):
    sp = pd.read_csv(price_csv)
    n = len(meta_store)
    meta = pd.DataFrame({"sid": np.arange(n), "store_id": meta_store, "item_id": meta_item})
    m = meta.merge(sp, on=["store_id", "item_id"], how="left")
    weeks = cal["wm_yr_wk"].to_numpy()
    uniq, wk_inv = np.unique(weeks, return_inverse=True)
    wmap = {int(w): i for i, w in enumerate(uniq)}
    n_w = len(uniq)
    pw = np.full((n, n_w), np.nan, dtype=np.float32)
    m = m.dropna(subset=["sell_price"])
    cols = m["wm_yr_wk"].astype(int).map(wmap).to_numpy()
    pw[m["sid"].to_numpy(), cols] = m["sell_price"].to_numpy(dtype=np.float32)
    dfp = pd.DataFrame(pw).T.ffill().bfill().T
    pw = dfp.to_numpy(dtype=np.float32)
    pw = np.where(np.isfinite(pw), pw, 1.0).astype(np.float32)
    return pw[:, wk_inv]

def calendar_arrays(cal, state_ids, key_json):
    keys = json.loads(open(key_json).read())
    snap_cols = np.column_stack([
        cal["snap_CA"].to_numpy(),
        cal["snap_TX"].to_numpy(),
        cal["snap_WI"].to_numpy(),
    ]).astype(np.float32)
    colname_to_i = {"snap_CA": 0, "snap_TX": 1, "snap_WI": 2}
    state_to_col = {st: colname_to_i[keys[st]] for st in keys}
    series_col = np.array([state_to_col[s] for s in state_ids], dtype=np.int32)
    et = cal["event_type_1"].fillna("").to_numpy()
    et_map = {"": 0, "Cultural": 1, "National": 2, "Religious": 3, "Sporting": 4}
    et_code = np.array([et_map.get(x, 5) for x in et], dtype=np.int32)
    return {
        "wday": cal["wday"].to_numpy().astype(np.int32),
        "month": cal["month"].to_numpy().astype(np.int32),
        "et": et_code,
        "is_event": (et_code > 0).astype(np.float32),
        "snap_cols": snap_cols,
        "series_snap_col": series_col,
    }

def make_features(ext, t, cal, price_day, cat_mat):
    def lag(k):
        if t - k < 0:
            return np.zeros(ext.shape[0], dtype=np.float32)
        return ext[:, t - k]

    n = ext.shape[0]
    f = np.empty((n, N_FEAT), dtype=np.float32)
    f[:, 0] = lag(7)
    f[:, 1] = lag(14)
    f[:, 2] = lag(21)
    f[:, 3] = lag(28)
    f[:, 4] = lag(35)
    f[:, 5] = lag(56)
    f[:, 6] = lag(364) if t >= 364 else 0.0
    f[:, 7] = ext[:, t - 7:t].mean(axis=1)
    f[:, 8] = ext[:, t - 28:t].mean(axis=1)
    f[:, 9] = ext[:, t - 56:t].mean(axis=1)
    f[:, 10] = ext[:, t - 14:t].mean(axis=1)
    window = ext[:, t - 28:t]
    f[:, 11] = window.std(axis=1)
    f[:, 12] = (lag(7) + lag(14) + lag(21) + lag(28)) * 0.25
    f[:, 13] = (lag(7) + lag(14) + lag(21) + lag(28) + lag(35) + lag(42) + lag(49) + lag(56)) * 0.125
    seas = (
        0.30 * lag(7) + 0.22 * lag(14) + 0.16 * lag(21)
        + 0.12 * lag(28) + 0.10 * lag(35) + 0.10 * lag(42)
    )
    f[:, 14] = seas
    f[:, 15] = cal["wday"][t]
    f[:, 16] = cal["month"][t]
    f[:, 17] = cal["snap_cols"][t, cal["series_snap_col"]]
    f[:, 18] = cal["is_event"][t]
    f[:, 19] = cal["et"][t]
    pr = price_day[:, t]
    f[:, 20] = pr
    f[:, 21] = f[:, 8]
    f[:, 22] = (window == 0).mean(axis=1)
    f[:, 23] = pr * seas
    older = ext[:, t - 56:t - 28].mean(axis=1)
    recent = f[:, 8]
    ratio = np.ones(n, dtype=np.float32)
    msk = older > 0.2
    ratio[msk] = recent[msk] / np.maximum(older[msk], 1e-3)
    f[:, 24] = np.clip(ratio, 0.5, 2.0)
    f[:, 25] = lag(42)
    return np.concatenate([f, cat_mat], axis=1)
