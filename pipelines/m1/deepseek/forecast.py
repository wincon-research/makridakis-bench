#!/usr/bin/env python
"""Forecast entrypoint: LightGBM stack over a robust statistical candidate library."""
import argparse, csv, json, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import models  # noqa: E402
from feats import make_feats, all_keys  # noqa: E402

EPS = 1e-9
KEYS = all_keys()
FREQS = ('MONTHLY', 'QUARTERLY', 'YEARLY')
DEF_W = np.ones(len(models.CNAMES)) / len(models.CNAMES)

def load_params():
    p = os.path.join(HERE, 'params.json')
    if os.path.exists(p):
        try:
            return json.load(open(p))
        except Exception:
            return {}
    return {}

def get_models(params):
    files = params.get('model_files') or [params.get('model_file', 'lgb_final.txt')]
    out = []
    try:
        import lightgbm as lgb
    except Exception:
        return out
    for fn in files:
        path = fn if os.path.isabs(fn) else os.path.join(HERE, fn)
        if os.path.exists(path):
            try:
                out.append(lgb.Booster(model_file=path))
            except Exception:
                pass
    return out

def get_nn():
    path = os.path.join(HERE, 'mlp_final.pt')
    if not os.path.exists(path):
        return None
    try:
        import torch
        import torch.nn as nn
    except Exception:
        return None
    class MLP(nn.Module):
        def __init__(self, d):
            super().__init__()
            self.net = nn.Sequential(nn.Linear(d, 256), nn.GELU(), nn.Dropout(0.1),
                                     nn.Linear(256, 192), nn.GELU(), nn.Dropout(0.1),
                                     nn.Linear(192, 64), nn.GELU(), nn.Linear(64, 1))
        def forward(self, x):
            return self.net(x).squeeze(-1)
    try:
        st = torch.load(path, map_location='cpu', weights_only=False)
        m = MLP(st['d']); m.load_state_dict(st['state']); m.eval()
        return (m, st['mu'], st['sd'])
    except Exception:
        return None

def clean(y):
    y = np.asarray(y, float)
    y = np.where(np.isfinite(y) & (y > 0), y, np.nan)
    if np.all(np.isnan(y)):
        return np.ones(1)
    idx = np.where(~np.isnan(y))[0]
    if idx[0] > 0:
        y[:idx[0]] = y[idx[0]]
    for i in range(1, len(y)):
        if np.isnan(y[i]):
            y[i] = y[i - 1]
    return y

def weights_for(params, freq):
    per = params.get('weights_by_freq') or {}
    w = per.get(freq) or params.get('weights_global') or DEF_W
    w = np.asarray(w, float)
    nc = len(models.CNAMES)
    if w.shape[0] != nc or not np.all(np.isfinite(w)):
        w = DEF_W.copy()
    w = np.maximum(w, 0.0)
    if w.sum() <= 0:
        w = DEF_W.copy()
    return w / w.sum()

def series_forecast(y, h, s, freq, cat, params, model, cats, nnb=None):
    y = clean(y)
    if len(y) < 2:
        return np.repeat(max(y[-1], EPS), h)
    P = models.all_cands(y, h, s)
    wstat = weights_for(params, freq)
    stat = models.blend(P, wstat)
    CLall = np.log(np.maximum(P, EPS)) - np.log(max(float(y[-1]), EPS))
    if model is None:
        return np.maximum(stat, EPS)
    T = len(y) - 1
    fcode = FREQS.index(freq) if freq in FREQS else 3
    ccode = cats.get(cat, 0)
    rows = []
    for k in range(1, h + 1):
        f = make_feats(y, s, T, k)
        f['freq_code'] = fcode
        f['cat_code'] = ccode
        rows.append([f[key] for key in KEYS] + list(CLall[k - 1]))
    X = np.array(rows, float)
    X = np.where(np.isfinite(X), X, 0.0)
    if isinstance(model, list):
        try:
            lps = [m.predict(X) for m in model]
            lp = np.mean(lps, axis=0)
        except Exception:
            return np.maximum(stat, EPS)
    else:
        try:
            lp = model.predict(X, num_iteration=getattr(model, 'best_iteration', None) or None)
        except Exception:
            return np.maximum(stat, EPS)
    pl = y[-1] * np.exp(lp)
    if nnb is not None:
        m, mu, sd = nnb
        try:
            import torch
            Xs = np.clip((X - mu) / sd, -8, 8).astype(np.float32)
            with torch.no_grad():
                lpn = m(torch.tensor(Xs)).numpy()
            pnn = y[-1] * np.exp(lpn)
            b = float(params.get('mix_nn', 0.4))
            pl = np.exp((1 - b) * np.log(np.maximum(pl, EPS)) + b * np.log(np.maximum(pnn, EPS)))
        except Exception:
            pass
    a = float(params.get('mix_lgb', 0.65))
    a = min(max(a, 0.0), 1.0)
    out = np.exp(a * np.log(np.maximum(pl, EPS)) + (1 - a) * np.log(np.maximum(stat, EPS)))
    out = np.where(np.isfinite(out) & (out > 0), out, np.maximum(stat, EPS))
    out = out * float(params.get('mult', 1.0))
    c = float(params.get('clip', 0.0))
    if c > 1.0:
        lg = np.clip(np.log(np.maximum(out, EPS)), np.log(max(y[-1], EPS)) - np.log(c),
                     np.log(max(y[-1], EPS)) + np.log(c))
        out = np.exp(lg)
    return out

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--input', default='/task')
    ap.add_argument('--output', default='/work/submission.csv')
    args = ap.parse_args()
    params = load_params()
    model = get_models(params)
    if not model:
        model = None
    nnb = get_nn()
    if nnb is None:
        print('warning: MLP not available', file=sys.stderr)
    cats = params.get('cats') or {}
    origin_default = ''
    tj = os.path.join(args.input, 'task.json')
    if os.path.exists(tj):
        try:
            origin_default = json.load(open(tj)).get('origin_id', '')
        except Exception:
            origin_default = ''
    recs = []
    with open(os.path.join(args.input, 'train.jsonl')) as f:
        for line in f:
            line = line.strip()
            if line:
                recs.append(json.loads(line))
    os.makedirs(os.path.dirname(os.path.abspath(args.output)) or '.', exist_ok=True)
    nrows = 0
    with open(args.output, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['origin_id', 'series_id', 'step', 'prediction'])
        for r in recs:
            y = r['y']; h = int(r['horizon'])
            s = int(r.get('season_length') or 1)
            freq = r.get('frequency', '')
            cat = r.get('category', '')
            oid = r.get('origin_id') or origin_default
            try:
                p = series_forecast(y, h, s, freq, cat, params, model, cats, nnb)
            except Exception:
                p = np.repeat(max(float(np.asarray(y, float)[-1]), EPS), h)
            for i in range(h):
                w.writerow([oid, r['series_id'], i + 1, format(float(p[i]), '.6f')])
                nrows += 1
    print('wrote %d rows' % nrows)

if __name__ == '__main__':
    main()
