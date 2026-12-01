#!/usr/bin/env python3
"""
Production forecasting entrypoint for hierarchical retail forecasting (M5).
Combines three distinct model families:
  1. Store-Partitioned Recursive LightGBM (Tweedie regression)
  2. Hierarchy-Aware PyTorch Neural Forecaster (FastHierarchyNet, WRMSSE-trained)
  3. Dedicated Aggregate Forecaster (Levels 0..8 LightGBM) with hierarchical reconciliation
"""

import argparse
import json
import os
import sys

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

import lightgbm as lgb
import numpy as np
import pandas as pd
import torch

from agg_features import build_agg_features_for_origin, build_hierarchy_matrix, compute_agg_snap
from features import compute_origin_features, prepare_calendar_features, prepare_meta_codes
from nn_fast import FastHierarchyNet, build_fast_nn_inputs
from recursive_lgb import build_recursive_day_features, precompute_price_history_stats


def load_input_packet(input_dir: str):
    """Load task.json, train.jsonl, calendar.csv, and sell_prices.csv from input_dir."""
    with open(os.path.join(input_dir, "task.json"), "r") as f:
        task = json.load(f)
    cal = pd.read_csv(os.path.join(input_dir, "calendar.csv"))
    prices = pd.read_csv(os.path.join(input_dir, "sell_prices.csv"))

    records = []
    with open(os.path.join(input_dir, "train.jsonl"), "r") as f:
        for line in f:
            records.append(json.loads(line))

    meta = pd.DataFrame([{
        "series_id": r["series_id"],
        "item_id": r["item_id"],
        "dept_id": r["dept_id"],
        "cat_id": r["cat_id"],
        "store_id": r["store_id"],
        "state_id": r["state_id"],
    } for r in records])

    y = np.asarray([r["y"] for r in records], dtype=np.float32)
    n_series = len(records)
    n_cal = len(cal)
    price_mat = np.full((n_series, n_cal), np.nan, dtype=np.float32)

    meta_idx = meta[["store_id", "item_id"]].copy()
    meta_idx["s_idx"] = np.arange(n_series, dtype=np.int32)
    pm = prices.merge(meta_idx, on=["store_id", "item_id"], how="inner")
    wk_df = pd.DataFrame({"wm_yr_wk": cal["wm_yr_wk"].values, "d_idx": np.arange(n_cal, dtype=np.int32)})
    pw = pm.merge(wk_df, on="wm_yr_wk", how="inner")
    price_mat[pw["s_idx"].values, pw["d_idx"].values] = pw["sell_price"].values.astype(np.float32)

    return task, records, meta, y, cal, price_mat


def predict_recursive_lgb(y, price_mat, cal_df, mc, T: int, horizon: int) -> np.ndarray:
    """Run 28-day store-partitioned recursive LightGBM inference."""
    n_s = y.shape[0]
    store_codes = mc["store_id"]
    n_stores = int(store_codes.max() + 1)

    store_models = {}
    for st in range(n_stores):
        path = os.path.join(BASE_DIR, "artifacts", f"rec_st_{st}.txt")
        if not os.path.exists(path):
            path = os.path.join(BASE_DIR, "artifacts", "rec_st_0.txt")
        store_models[st] = lgb.Booster(model_file=path)

    p_csum, p_ccnt, p_min, p_max = precompute_price_history_stats(price_mat, T)
    y_buf = np.zeros((n_s, T + horizon), dtype=np.float32)
    y_buf[:, :T] = y

    for h in range(horizon):
        t = T + h
        Xt = build_recursive_day_features(
            y_buf, price_mat, cal_df, mc, p_csum, p_ccnt, p_min, p_max,
            t=t, t_max_price=T, series_mask=None
        )
        preds_t = np.zeros(n_s, dtype=np.float32)
        for st in range(n_stores):
            mk = (store_codes == st)
            if mk.any():
                preds_t[mk] = np.clip(store_models[st].predict(Xt[mk]), 0.0, None)
        y_buf[:, t] = preds_t

    return y_buf[:, T:T + horizon]


def predict_nn_fast(y, price_mat, cal_df, mc, orig_feats, T: int, horizon: int) -> np.ndarray:
    """Run FastHierarchyNet inference (GPU if available, else CPU)."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = FastHierarchyNet(hidden_dim=128).to(device)
    ckpt_path = os.path.join(BASE_DIR, "artifacts", "nn_fast.pt")
    state_dict = torch.load(ckpt_path, map_location=device, weights_only=True)
    model.load_state_dict(state_dict)
    model.eval()

    x_seq, x_num, x_cat, anchor = build_fast_nn_inputs(
        y, price_mat, cal_df, mc, orig_feats, T, horizon=horizon, seq_len=56
    )
    n_s = y.shape[0]
    chunk_size = 5100
    outs = []
    with torch.no_grad():
        for s in range(0, n_s, chunk_size):
            e = min(s + chunk_size, n_s)
            xs = torch.from_numpy(x_seq[s:e]).to(device)
            xn = torch.from_numpy(x_num[s:e]).to(device)
            xc = torch.from_numpy(x_cat[s:e]).to(device)
            anc = torch.from_numpy(anchor[s:e]).to(device)
            out = model(xs, xn, xc, anc).float().cpu().numpy()
            outs.append(out)
    return np.clip(np.vstack(outs), 0.0, None)


def predict_agg_lgb(y, meta, cal_df, S, slices, T: int, horizon: int) -> np.ndarray:
    """Predict aggregate Levels 0..8 using dedicated AggLGB model."""
    e_agg = slices[8][1]
    S_agg = S[:e_agg]
    agg_y = (S_agg @ y).astype(np.float32)
    agg_snap = compute_agg_snap(S_agg, meta, cal_df)
    agg_lvl = np.zeros(e_agg, dtype=np.int32)
    for li, (s, e) in enumerate(slices[:9]):
        agg_lvl[s:e] = li

    steps = np.arange(1, horizon + 1, dtype=np.int32)
    X_agg, m56 = build_agg_features_for_origin(agg_y, agg_snap, agg_lvl, cal_df, T, steps)
    model_agg = lgb.Booster(model_file=os.path.join(BASE_DIR, "artifacts", "agg_lgb.txt"))
    pred_ratio = np.clip(model_agg.predict(X_agg), 0.0, None).reshape(horizon, e_agg).T
    return pred_ratio * m56[:, None]


def proportional_reconcile(p_bot: np.ndarray, S_lvl, target_lvl: np.ndarray, alpha: float) -> np.ndarray:
    """Proportionally reconcile bottom-level forecasts toward target aggregate forecasts."""
    cur = S_lvl @ p_bot
    tgt = (1.0 - alpha) * cur + alpha * target_lvl
    ratio = np.where(cur > 1e-6, tgt / cur, 1.0)
    return np.clip(p_bot * (S_lvl.T @ ratio), 0.0, None)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, help="Input directory containing task.json, train.jsonl, calendar.csv, sell_prices.csv")
    parser.add_argument("--output", required=True, help="Output CSV path")
    args = parser.parse_args()

    task, records, meta, y, cal, price_mat = load_input_packet(args.input)
    origin_id = task["origin_id"]
    series_ids = [r["series_id"] for r in records]
    horizons = [int(r["horizon"]) for r in records]
    horizon = max(horizons)
    T = y.shape[1]

    cal_df = prepare_calendar_features(cal)
    mc = prepare_meta_codes(meta)
    S, slices, _ = build_hierarchy_matrix(meta)
    orig_feats = compute_origin_features(y, price_mat, cal_df, mc, T)

    # 1. Store-Partitioned Recursive LightGBM
    p_rec = predict_recursive_lgb(y, price_mat, cal_df, mc, T, horizon)

    # 2. PyTorch FastHierarchyNet
    p_nn = predict_nn_fast(y, price_mat, cal_df, mc, orig_feats, T, horizon)

    # 3. Blend bottom-level families (CV-validated weights: 0.85 Rec-LGB + 0.15 NN)
    p_blend = 0.85 * p_rec + 0.15 * p_nn

    # 4. Aggregate LightGBM + Multi-level proportional reconciliation (Store_Dept alpha=0.20, Store alpha=0.25)
    p_agg = predict_agg_lgb(y, meta, cal_df, S, slices, T, horizon)
    S8 = S[slices[8][0]:slices[8][1]]
    S2 = S[slices[2][0]:slices[2][1]]
    agg8 = p_agg[slices[8][0]:slices[8][1]]
    agg2 = p_agg[slices[2][0]:slices[2][1]]

    p_final = proportional_reconcile(p_blend, S8, agg8, alpha=0.15)
    p_final = proportional_reconcile(p_final, S2, agg2, alpha=0.35)
    p_final = np.nan_to_num(np.clip(p_final, 0.0, None), nan=0.0, posinf=0.0, neginf=0.0)

    n_series = len(records)
    if len(set(horizons)) == 1:
        steps = np.tile(np.arange(1, horizon + 1, dtype=np.int32), n_series)
        sids = np.repeat(np.asarray(series_ids), horizon)
        df = pd.DataFrame({
            "origin_id": origin_id,
            "series_id": sids,
            "step": steps,
            "prediction": p_final.ravel(),
        })
    else:
        rows = []
        for i, (sid, h_i) in enumerate(zip(series_ids, horizons)):
            for s in range(1, h_i + 1):
                rows.append((origin_id, sid, s, float(p_final[i, s - 1])))
        df = pd.DataFrame(rows, columns=["origin_id", "series_id", "step", "prediction"])

    df.to_csv(args.output, index=False, float_format="%.6f")


if __name__ == "__main__":
    main()
