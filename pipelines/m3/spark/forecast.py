"""Final: per-frequency statistical ensemble (Theta/AutoETS/AutoCES/SeasonalNaive/RWD,
weights hedged over two chronological holdouts) blended with a global recursive LightGBM.
LGB weights per frequency: YEARLY .2 / QUARTERLY .15 / MONTHLY .15 / OTHER 0.
Stats refit on full history at inference; LGB loaded from artifact lgb_full.txt."""
import argparse, json, os, csv
import numpy as np
import pandas as pd
import lightgbm as lgb
from statsforecast import StatsForecast
from statsforecast.models import Theta, AutoETS, AutoCES, SeasonalNaive, RandomWalkWithDrift

W = {
    'YEARLY':    {'Theta': 0.1, 'AutoETS': 0.1, 'CES': 0.5, 'SeasonalNaive': 0.1, 'RWD': 0.2},
    'QUARTERLY': {'Theta': 0.2, 'AutoETS': 0.5, 'CES': 0.3, 'SeasonalNaive': 0.0, 'RWD': 0.0},
    'MONTHLY':   {'Theta': 0.4, 'AutoETS': 0.2, 'CES': 0.2, 'SeasonalNaive': 0.2, 'RWD': 0.0},
    'OTHER':     {'Theta': 0.4, 'AutoETS': 0.6, 'CES': 0.0, 'SeasonalNaive': 0.0, 'RWD': 0.0},
}
ORDER = ['Theta', 'AutoETS', 'CES', 'SeasonalNaive', 'RWD']
LGB_W = {'YEARLY': 0.2, 'QUARTERLY': 0.15, 'MONTHLY': 0.15, 'OTHER': 0.0}
FREQMAP = {'YEARLY': 0, 'QUARTERLY': 1, 'MONTHLY': 2, 'OTHER': 3}
MAXLAG = 24

def build_models(m):
    return [Theta(season_length=m), AutoETS(season_length=m, model='ZZZ'), AutoCES(season_length=m),
            SeasonalNaive(season_length=m), RandomWalkWithDrift()]

def lgb_feats(hist, m, fr, n, t):
    w = np.asarray(hist[max(0, t - MAXLAG):t], dtype=float)
    lags = [hist[t - k] if t - k >= 0 else hist[0] for k in range(1, MAXLAG + 1)]
    last = lags[0]
    mval = float(np.mean(w)) if len(w) else last
    f = list(lags) + [float(np.mean(w)) if len(w) else last,
                      float(np.std(w)) if len(w) else 0.0,
                      float(np.min(w)) if len(w) else last,
                      float(np.max(w)) if len(w) else last,
                      float(np.median(w)) if len(w) else last,
                      last - mval, (last / (mval + 1e-9) - 1),
                      t, t % (m if m > 1 else 2), m, fr, n]
    if m > 1:
        sm = hist[t - m] if t - m >= 0 else hist[0]
        f += [sm, last - sm]
    else:
        f += [last, 0.0]
    return f

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--input', required=True)
    ap.add_argument('--output', required=True)
    a = ap.parse_args()
    inp = a.input
    train_path = os.path.join(inp, 'train.jsonl') if os.path.isdir(inp) else inp
    task_path = os.path.join(inp, 'task.json') if os.path.isdir(inp) else None
    origin_id = 'origin_0'
    if task_path and os.path.exists(task_path):
        try:
            with open(task_path) as f:
                origin_id = json.load(f).get('origin_id', origin_id)
        except Exception:
            pass
    recs = []
    with open(train_path) as f:
        for line in f:
            recs.append(json.loads(line))
    hmap = {r['series_id']: r['horizon'] for r in recs}
    fmap = {r['series_id']: r.get('frequency', 'OTHER') for r in recs}
    preds = {}
    for m in [12, 4, 1]:
        sub = [r for r in recs if r.get('season_length', 1) == m]
        if not sub:
            continue
        rows = []
        for r in sub:
            for t, v in enumerate(r['y']):
                rows.append((r['series_id'], t, float(v)))
        df = pd.DataFrame(rows, columns=['unique_id', 'ds', 'y'])
        sf = StatsForecast(models=build_models(m), freq=1, n_jobs=8)
        hmax = max(r['horizon'] for r in sub)
        try:
            fc = sf.forecast(df=df, h=hmax)
            cols = [c for c in fc.columns if c not in ('unique_id', 'ds')]
        except Exception:
            fc, cols = None, []
        for r in sub:
            sid = r['series_id']
            last = float(r['y'][-1]) if len(r['y']) else 0.0
            if fc is None:
                preds[sid] = np.full(hmap[sid], last)
                continue
            w = W.get(fmap[sid], {'Theta': 0.5, 'AutoETS': 0.5})
            fcs = fc[fc['unique_id'] == sid]
            acc = None
            wsum = 0.0
            for name in ORDER:
                wt = w.get(name, 0.0)
                if wt == 0 or name not in cols:
                    continue
                v = fcs[name].values[:hmap[sid]].astype(float)
                v = np.where(np.isfinite(v), v, np.nan)
                acc = v * wt if acc is None else acc + v * wt
                wsum += wt
            if acc is None or wsum == 0:
                preds[sid] = np.full(hmap[sid], last)
            else:
                acc = acc / wsum
                preds[sid] = np.where(np.isfinite(acc), acc, last)
    # LightGBM recursive blend
    art = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'lgb_full.txt')
    if not os.path.exists(art):
        art = 'lgb_full.txt'
    if os.path.exists(art):
        booster = lgb.Booster(model_file=art)
        for r in recs:
            sid = r['series_id']
            aw = LGB_W.get(fmap[sid], 0.0)
            if aw <= 0:
                continue
            y = [float(v) for v in r['y']]
            h = hmap[sid]
            m = r.get('season_length', 1)
            fr = FREQMAP.get(fmap[sid], 3)
            n = len(y)
            hist = list(y)
            ps = []
            for step in range(h):
                t = len(hist)
                f = lgb_feats(hist, m, fr, n, t)
                p = float(booster.predict(np.asarray(f, dtype=float).reshape(1, -1))[0])
                if not np.isfinite(p):
                    p = hist[-1]
                ps.append(p)
                hist.append(p)
            sta = np.asarray(preds[sid], dtype=float)
            lg = np.asarray(ps, dtype=float)
            preds[sid] = (1 - aw) * sta + aw * lg
    with open(a.output, 'w', newline='') as f:
        wr = csv.writer(f)
        wr.writerow(['origin_id', 'series_id', 'step', 'prediction'])
        for r in recs:
            sid = r['series_id']
            for step, p in enumerate(preds[sid], start=1):
                p = float(p)
                if not np.isfinite(p):
                    p = 0.0
                wr.writerow([origin_id, sid, step, p])

if __name__ == '__main__':
    main()
