#!/usr/bin/env python3
#Point forecaster: statistical (Theta/Holt-damped/naive) + LightGBM + PyTorch MLP blend.
# Everything is derived from the input directory (source refit).
import argparse, json, os, sys, time
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lib_forecast import theta, holt_damped, snaive, naive2, ses_pred, theilsen_drift, theta_shrunk
from common import load_rows, smape_vec

def stats_predict(y, h, m):
    out = {}
    for name, fn in (('theta', theta), ('holt_damped', holt_damped), ('snaive', snaive), ('naive2', naive2), ('ses', ses_pred), ('theilsen', theilsen_drift), ('theta_shr', theta_shrunk)):
        try:
            out[name] = np.maximum(np.asarray(fn(list(y), h, m), float), 0.0)
        except Exception:
            out[name] = np.full(h, float(y[-1]))
    return out

def nn_fit_predict(rows, trunc, seeds=(0, 1, 2), epochs=150):
    import fc_nn
    data_full, data_trunc = [], []
    for i, r in enumerate(rows):
        y = list(map(float, r['y'])); h = int(r['horizon']); m = int(r.get('season_length') or 1)
        fr = r.get('frequency', 'OTHER'); cat = r.get('category', 'OTHER')
        data_full.append((y, m, h, fr, cat))
        data_trunc.append((y[:-h] if trunc else y, m, h, fr, cat))
    nets = []
    for s in seeds:
        try:
            n = fc_nn.train(data_trunc, epochs=epochs, seed=s)
            if n is not None:
                nets.append(n)
        except Exception as e:
            print('nn seed failed', s, e)
    preds_by_series = None
    if nets:
        allp = None
        for n in nets:
            p = fc_nn.predict(n, [(y, h, m, fr, cat) for y, m, h, fr, cat in data_full])
            allp = [np.asarray(q, float) for q in p] if allp is None else [a + np.asarray(q, float) for a, q in zip(allp, p)]
        preds_by_series = [a / len(nets) for a in allp]
    return preds_by_series

def lgbm_fit_predict(rows, trunc):
    import fc_lgbm
    byfreq = {}
    for i, r in enumerate(rows):
        y = list(map(float, r['y'])); h = int(r['horizon']); m = int(r.get('season_length') or 1)
        fr = r.get('frequency', 'OTHER')
        if trunc:
            y = y[:-h]
        byfreq.setdefault(fr, []).append((y, m, h, i, r.get('category', 'OTHER')))
    out = [None] * len(rows)
    for fr, items in byfreq.items():
        try:
            data = [(y, m, h, fr) for y, m, h, i, c in items]
            bst = fc_lgbm.train_group(data, fr)
            for y, m, h, i, c in items:
                out[i] = np.maximum(fc_lgbm.predict(bst, y, m, h, fr), 0.0)
        except Exception as e:
            print('lgbm failed for', fr, e)
    return out

def main():
    import contextlib
    ap = argparse.ArgumentParser()
    ap.add_argument('--input', required=True)
    ap.add_argument('--output', required=True)
    ap.add_argument('--seeds', default='0,1,2')
    ap.add_argument('--epochs', type=int, default=220)
    ap.add_argument('--skip-calib', action='store_true')
    args = ap.parse_args()
    t00 = time.time()
    rows = load_rows(os.path.join(args.input, 'train.jsonl'))
    origin_id = 'origin_0'
    tp = os.path.join(args.input, 'task.json')
    if os.path.exists(tp):
        try:
            origin_id = json.load(open(tp)).get('origin_id', origin_id)
        except Exception:
            pass
    seeds = tuple(int(s) for s in args.seeds.split(',') if s != '')

    MODELS = ['theta', 'holt_damped', 'snaive', 'naive2', 'ses', 'theilsen', 'theta_shr', 'nn', 'lgbm']
    # ---------- Stage A: chronological holdout calibration ----------
    calib_w = None
    if not args.skip_calib:
        try:
            stats_preds = []
            yvs = []
            for r in rows:
                y = list(map(float, r['y'])); h = int(r['horizon']); m = int(r.get('season_length') or 1)
                yt, yv = y[:-h], y[-h:]
                stats_preds.append(stats_predict(yt, h, m))
                yvs.append(np.asarray(yv, float))
            rows_trunc = [dict(r, y=list(map(float, r['y']))[:-int(r['horizon'])]) for r in rows]
            nn_val = nn_fit_predict(rows_trunc, trunc=False, seeds=seeds, epochs=args.epochs)
            lgbm_val = lgbm_fit_predict(rows_trunc, trunc=False)
            cand = []
            for i in range(len(rows)):
                d = stats_preds[i]
                row = [d['theta'], d['holt_damped'], d['snaive'], d['naive2'], d['ses'], d['theilsen'], d['theta_shr'],
                       nn_val[i] if nn_val is not None else d['theta'],
                       lgbm_val[i] if lgbm_val[i] is not None else d['theta']]
                cand.append(row)
            freqs = [r.get('frequency', 'OTHER') for r in rows]
            calib_w = calibrate(cand, yvs, freqs, MODELS)
            print('calibration weights:', calib_w, flush=True)
        except Exception as e:
            print('calibration failed, using fallback weights', e)
            calib_w = None
    if calib_w is None:
        calib_w = {'DEFAULT': {m: (1.0 if m == 'theta' else 0.0) for m in MODELS}}

    # ---------- Stage B: final refit on full history ----------
    stats_preds = []
    for r in rows:
        y = list(map(float, r['y'])); h = int(r['horizon']); m = int(r.get('season_length') or 1)
        stats_preds.append(stats_predict(y, h, m))
    print('stats done', time.time() - t00, flush=True)
    nn_fin = nn_fit_predict(rows, trunc=False, seeds=seeds, epochs=args.epochs)
    print('nn done', time.time() - t00, flush=True)
    lgbm_fin = lgbm_fit_predict(rows, trunc=False)
    print('lgbm done', time.time() - t00, flush=True)

    lines = ['origin_id,series_id,step,prediction']
    for i, r in enumerate(rows):
        h = int(r['horizon']); fr = r.get('frequency', 'OTHER')
        w = calib_w.get(fr, calib_w['DEFAULT'])
        d = stats_preds[i]
        comps = [d['theta'], d['holt_damped'], d['snaive'], d['naive2'], d['ses'], d['theilsen'], d['theta_shr'],
                 nn_fin[i] if nn_fin is not None else d['theta'],
                 lgbm_fin[i] if lgbm_fin[i] is not None else d['theta']]
        tot = sum(w.values()) or 1.0
        pred = sum(w[MODELS[j]] * comps[j] for j in range(len(MODELS))) / tot
        pred = np.maximum(np.nan_to_num(pred, nan=0.0), 0.0)
        sid = r['series_id']
        for k, p in enumerate(pred):
            lines.append(f'{origin_id},{sid},{k+1},{p:.6g}')
    with open(args.output, 'w') as f:
        f.write('\n'.join(lines) + '\n')
    print(f'wrote {len(lines)-1} rows in {time.time()-t00:.1f}s')

def calibrate(cand, yvs, freqs, MODELS):
    # per-frequency simplex grid search (step 0.25) minimizing mean per-series sMAPE
    STEPS = 4
    uniq = sorted(set(freqs))
    weights = {}
    for fr in uniq + ['DEFAULT']:
        idxs = [i for i in range(len(freqs)) if freqs[i] == fr] if fr != 'DEFAULT' else list(range(len(freqs)))
        best_e, best_w = 1e18, None
        n = len(MODELS)
        def rec(i, rem, cur):
            nonlocal best_e, best_w
            if i == n - 1:
                w = cur + [rem]
                if sum(w) == 0:
                    return
                ws = np.array(w) / STEPS
                tot = 0.0
                for i2 in idxs:
                    pred = sum(ws[j] * cand[i2][j] for j in range(n)) / ws.sum()
                    tot += smape_vec(yvs[i2], pred).mean()
                e = tot / len(idxs)
                if e < best_e:
                    best_e, best_w = e, dict(zip(MODELS, ws))
                return
            for s in range(rem + 1):
                rec(i + 1, rem - s, cur + [s])
        rec(0, STEPS, [])
        weights[fr] = best_w
        print(f'  calib {fr}: {best_e:.4f}', flush=True)
    return weights

if __name__ == '__main__':
    main()
