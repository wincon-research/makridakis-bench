"""Inference for recursive and direct LightGBM models."""
from pathlib import Path
import numpy as np
import pandas as pd
import lightgbm as lgb
from features import build_price_day, calendar_arrays, make_features
from train_direct import feats_at_origin

def _codes(arr):
    _, inv = np.unique(arr, return_inverse=True)
    return inv.astype(np.int32)

def prepare(Y, metas, in_dir):
    in_dir = Path(in_dir)
    Y = np.asarray(Y, dtype=np.float32)
    n, T = Y.shape
    caldf = pd.read_csv(in_dir / "calendar.csv")
    cal = calendar_arrays(caldf, metas["state_id"], in_dir / "calendar_state_keys.json")
    price_day = build_price_day(metas["store_id"], metas["item_id"], caldf, in_dir / "sell_prices.csv")
    dept, cat, store, state, item = [
        _codes(metas[k]) for k in ("dept_id", "cat_id", "store_id", "state_id", "item_id")
    ]
    cat_mat = np.column_stack([dept, cat, store, state, item]).astype(np.float32)
    return Y, cal, price_day, cat_mat

def lgb_forecast(Y, metas, in_dir, horizon):
    Y, cal, price_day, cat_mat = prepare(Y, metas, in_dir)
    n, T = Y.shape
    if price_day.shape[1] < T + horizon:
        pad = np.repeat(price_day[:, -1:], T + horizon - price_day.shape[1], axis=1)
        price_day = np.concatenate([price_day, pad], axis=1)
    rec = dir_ = None
    model = Path("/work/lgbm_model.txt")
    if model.exists():
        bst = lgb.Booster(model_file=str(model))
        ext = np.zeros((n, T + horizon), dtype=np.float32)
        ext[:, :T] = Y
        for h in range(horizon):
            t = T + h
            ph = bst.predict(make_features(ext, t, cal, price_day, cat_mat))
            ext[:, t] = np.clip(ph, 0, None).astype(np.float32)
        rec = ext[:, T:T + horizon]
    ddir = Path("/work/direct_models")
    if (ddir / "h0.txt").exists():
        # direct models expect calendar/price to cover T+horizon-1
        Xs = feats_at_origin(Y, T, cal, price_day, cat_mat, horizon)
        cols = []
        for h in range(horizon):
            bst = lgb.Booster(model_file=str(ddir / f"h{h}.txt"))
            cols.append(np.clip(bst.predict(Xs[h]), 0, None))
        dir_ = np.column_stack(cols).astype(np.float32)
    return rec, dir_
