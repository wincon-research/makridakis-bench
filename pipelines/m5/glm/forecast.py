#!/usr/bin/env python3
# M5-style forecasting: LightGBM (lag>=28 direct) + backcast bias calibration + weekday-mean blend.
# Self-contained: fully refits on the supplied training directory.
import argparse, json, os, sys, time
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fc_common import load_packet, price_matrix
import model_lgbm as M


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--input', required=True)
    ap.add_argument('--output', required=True)
    ap.add_argument('--stride', type=int, default=5)
    ap.add_argument('--start-day', type=int, default=700)
    ap.add_argument('--rounds', type=int, default=350)
    ap.add_argument('--lr', type=float, default=0.07)
    ap.add_argument('--leaves', type=int, default=128)
    ap.add_argument('--obj', default='l2')
    ap.add_argument('--wb', type=float, default=0.0)
    ap.add_argument('--cal-c', type=float, default=80.0)
    ap.add_argument('--alpha', type=float, default=1.0)
    args = ap.parse_args()
    t00 = time.time()

    pack = load_packet(args.input)
    Y, meta, cal = pack['Y'], pack['meta'], pack['cal']
    n, T = Y.shape
    horizon = int(meta['horizon'].iloc[0])
    origin_id = 'origin_0'
    tj = os.path.join(args.input, 'task.json')
    if os.path.exists(tj):
        with open(tj) as f:
            origin_id = json.load(f).get('origin_id', origin_id)
    print('data: Y=%s horizon=%d (%.0fs)' % (Y.shape, horizon, time.time()-t00), flush=True)

    PM, _, _ = price_matrix(pack)
    snap_file = os.path.join(args.input, 'calendar_state_keys.json')
    snap_map = json.load(open(snap_file)) if os.path.exists(snap_file) else {}

    ctx = M.FeatureCtx(Y, meta, cal, PM, snap_map)
    ctx.set_hist(np.concatenate([Y, np.zeros((n, horizon), dtype=np.float32)], axis=1))

    params = dict(objective=args.obj, metric='rmse', learning_rate=args.lr, num_leaves=args.leaves,
                  feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=1,
                  min_data_in_leaf=50, verbosity=-1, num_threads=8, seed=11, max_bin=127)

    days = list(range(args.start_day, T, args.stride))
    X, y = M.build_train(ctx, days, minlag=horizon)
    print('main X', X.shape, '(%.0fs)' % (time.time()-t00), flush=True)
    model = M.train_lgbm(X, y, params, args.rounds)
    del X, y
    pred = M.direct_predict(ctx, model, T, horizon, minlag=horizon)
    print('main pred total %.0f (%.0fs)' % (pred.sum(), time.time()-t00), flush=True)

    hist = ctx.hist
    wday = cal['wday'].values
    base = np.zeros_like(pred)
    K = 8
    for s in range(horizon):
        idxs = [T + s - 7 * k for k in range(1, K + 1)]
        idxs = [i for i in idxs if i >= 0]
        cols = [hist[:, i] if i < T else base[:, i - T] for i in idxs]
        base[:, s] = np.mean(cols, axis=0)
    base = np.maximum(base, 0.0)

    blend = (1 - args.wb) * pred + args.wb * base

    if T - horizon - 1 > args.start_day + 60:
        ctx2 = M.FeatureCtx(Y, meta, cal, PM, snap_map)
        ctx2.set_hist(Y.copy())
        cal_days = list(range(args.start_day, T - horizon, args.stride))
        Xc, yc = M.build_train(ctx2, cal_days, minlag=horizon)
        print('calib X', Xc.shape, '(%.0fs)' % (time.time()-t00), flush=True)
        cmodel = M.train_lgbm(Xc, yc, params, args.rounds)
        del Xc, yc
        bc = M.direct_predict(ctx2, cmodel, T - horizon, horizon, minlag=horizon)
        A = Y[:, T - horizon:T].astype(np.float64).sum(axis=1)
        P = bc.sum(axis=1).astype(np.float64)
        c = args.cal_c
        r = np.clip((A + c) / (P + c), 0.6, 1.6)
        print('calib ratio mean %.3f median %.3f bc tot %.0f act tot %.0f' % (
            r.mean(), np.median(r), P.sum(), A.sum()), flush=True)
        blend = blend * r[:, None]
    if args.alpha != 1.0:
        blend = blend * args.alpha

    blend = np.maximum(blend, 0.0)
    df = pd.DataFrame({
        'origin_id': origin_id,
        'series_id': np.repeat(np.array(pack['ids']), horizon),
        'step': np.tile(np.arange(1, horizon + 1), n),
        'prediction': blend.reshape(-1),
    })
    df.to_csv(args.output, index=False)
    print('wrote', args.output, df.shape, 'total %.0f (%.0fs)' % (blend.sum(), time.time()-t00), flush=True)


if __name__ == '__main__':
    main()
