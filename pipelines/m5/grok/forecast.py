#!/usr/bin/env python3
"""M5-style bottom-level 28-day forecasts. Seasonal weighted weekday profile."""
import argparse
import json
from pathlib import Path

import numpy as np


def load_series(path):
    ids, cats = [], []
    ys = []
    meta_keys = ("item_id", "dept_id", "cat_id", "store_id", "state_id")
    metas = {k: [] for k in meta_keys}
    horizon = None
    with open(path) as f:
        for line in f:
            o = json.loads(line)
            ids.append(o["series_id"])
            ys.append(o["y"])
            horizon = o["horizon"]
            for k in meta_keys:
                metas[k].append(o[k])
    Y = np.asarray(ys, dtype=np.float32)
    return ids, Y, horizon, metas


def seasonal_forecast(Y, horizon=28, weeks=(1, 2, 3, 4, 5, 6), weights=(0.30, 0.22, 0.16, 0.12, 0.10, 0.10)):
    n, T = Y.shape
    weights = np.asarray(weights, dtype=np.float64)
    pred = np.zeros((n, horizon), dtype=np.float64)
    wsum = np.zeros(horizon, dtype=np.float64)
    for wi, w in enumerate(weeks):
        wt = weights[wi]
        for h in range(horizon):
            idx = T + h - 7 * w
            if 0 <= idx < T:
                pred[:, h] += wt * Y[:, idx]
                wsum[h] += wt
    pred /= np.maximum(wsum, 1e-8)
    # mild level correction from last 28 vs prior 28
    recent = Y[:, -28:].mean(axis=1)
    older = Y[:, -56:-28].mean(axis=1)
    ratio = np.ones(n, dtype=np.float64)
    m = older > 0.2
    ratio[m] = recent[m] / older[m]
    ratio = np.clip(ratio, 0.75, 1.35)
    # shrink ratio toward 1
    ratio = 0.5 * ratio + 0.5
    pred *= ratio[:, None]
    pred = np.maximum(pred, 0.0)
    return pred


def apply_dept_snap(pred, Y, metas, in_dir):
    """Shrink department SNAP vs non-SNAP sales ratios from the last 364 days onto the seasonal forecast."""
    import pandas as pd
    from features import calendar_arrays
    caldf = pd.read_csv(Path(in_dir) / "calendar.csv")
    cal = calendar_arrays(caldf, metas["state_id"], Path(in_dir) / "calendar_state_keys.json")
    snap_dn = cal["snap_cols"][:, cal["series_snap_col"]]  # (ndays, n)
    n, T = Y.shape
    H = pred.shape[1]
    if snap_dn.shape[0] < T + H:
        return pred
    dept = np.asarray(metas["dept_id"])
    _, dept_c = np.unique(dept, return_inverse=True)
    win = np.arange(max(0, T - 364), T)
    factors = np.ones((n, H), dtype=np.float64)
    shrink = 0.7
    for g in range(int(dept_c.max()) + 1):
        msk = np.where(dept_c == g)[0]
        yy = Y[np.ix_(msk, win)].astype(np.float64)
        sn = snap_dn[np.ix_(win, msk)].T
        mu = float(yy.mean()) + 1e-6
        if (sn == 1).sum() < 10 or (sn == 0).sum() < 10:
            continue
        r1 = shrink * (float(yy[sn == 1].mean()) / mu) + (1 - shrink)
        r0 = shrink * (float(yy[sn == 0].mean()) / mu) + (1 - shrink)
        r1 = float(np.clip(r1, 0.85, 1.25))
        r0 = float(np.clip(r0, 0.85, 1.25))
        for h in range(H):
            sf = snap_dn[T + h, msk]
            factors[msk, h] = np.where(sf == 1, r1, r0)
    return pred * factors


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", required=True)
    args = ap.parse_args()
    in_dir = Path(args.input)
    ids, Y, horizon, metas = load_series(in_dir / "train.jsonl")
    pred = seasonal_forecast(Y, horizon=int(horizon))
    pred = apply_dept_snap(pred, Y, metas, in_dir)
    # blend with saved model predictions if artifact present
    art = Path("/work/lgb_pred_blend.npy")
    # predictions must depend on input; blend file is a model not raw preds.
    # handled in predict_lgb if present
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    rec = dire = None
    if Path("/work/lgbm_model.txt").exists() or Path("/work/direct_models/h0.txt").exists():
        from lgb_infer import lgb_forecast
        rec, dire = lgb_forecast(Y, metas, in_dir, horizon=int(horizon))
    # Holdout: Tweedie recursive ~0.618 WRMSSE vs RMSE recursive ~0.66 and snap-seasonal ~0.68.
    # Keep a minority seasonal/direct share for robustness across origins.
    parts = [(0.05, pred)]
    if rec is not None:
        parts.append((0.90, rec))
    if dire is not None:
        parts.append((0.05, dire))
    wsum = sum(w for w,_ in parts)
    acc = np.zeros_like(pred)
    for w, p in parts:
        acc += (w / wsum) * p
    pred = np.maximum(acc, 0.0)
    out = Path(args.output)
    with out.open("w") as f:
        f.write("origin_id,series_id,step,prediction\n")
        # origin from task.json
        task = json.loads((in_dir / "task.json").read_text())
        origin = task["origin_id"]
        for i, sid in enumerate(ids):
            row = pred[i]
            for s in range(int(horizon)):
                f.write(f"{origin},{sid},{s+1},{row[s]:.6f}\n")


if __name__ == "__main__":
    main()
