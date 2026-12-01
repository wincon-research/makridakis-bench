"""v6: per-step median; long series (n>=78): median(stat,stat,rawAvg,scAvg,NN); short: median(stat,rawAvg,scAvg). Fallback to pure stat."""
import argparse, json, csv, os
import numpy as np

LAG = 24
NN_LAG = 36
NN_H = 18
NN_MIN_LEN = 78
W_SN, W_SM, W_TH, W_HW1, W_HW2 = 2/8, 1/8, 3/8, 1/8, 1/8

def snaive_fc(y, h, m):
    n = len(y); p = np.zeros(h)
    for k in range(h):
        idx = n - m + (k % m)
        p[k] = y[idx] if idx >= 0 else y[-1]
    return p

def smean_fc(y, h, m, seasons=5):
    n = len(y); p = np.zeros(h)
    for k in range(h):
        idxs = list(range(n - m + (k % m), -1, -m))[:seasons]
        p[k] = float(np.mean([y[i] for i in idxs])) if idxs else y[-1]
    return p

def theta2_fc(y, h, m, alpha=0.1, damp=0.7):
    n = len(y)
    x = np.arange(n, dtype=float)
    xm = x.mean(); ym = y.mean(); d = ((x - xm) ** 2).sum()
    b = (((x - xm) * (y - ym)).sum() / d) if d > 0 else 0.0
    b_d = b * damp
    a = ym - b * xm
    trend = a + b_d * (np.arange(n, n + h, dtype=float))
    l = y[0]
    for v in y[1:]:
        l = alpha * v + (1 - alpha) * l
    base = 0.5 * (trend + np.full(h, l))
    fit = a + b * x
    resid = y - fit
    seas = np.zeros(h)
    for k in range(h):
        idxs = list(range(n - m + (k % m), -1, -m))[:3]
        seas[k] = float(np.mean([resid[i] for i in idxs])) if idxs else 0.0
    return base + seas

def hw_fc(y, h, m, alpha=0.3, beta=0.05, gamma=0.3):
    n = len(y)
    if n < 2 * m:
        return snaive_fc(y, h, m)
    s0 = y[:m]; s1 = y[m:2 * m]
    lev = float(s0.mean()); tr = float((s1.mean() - s0.mean()) / m)
    seas = np.array(s0 - lev, dtype=float)
    for t in range(m, n):
        j = t % m
        prev = lev
        lev = alpha * (y[t] - seas[j]) + (1 - alpha) * (lev + tr)
        tr = beta * (lev - prev) + (1 - beta) * tr
        seas[j] = gamma * (y[t] - lev) + (1 - gamma) * seas[j]
    p = np.zeros(h)
    for k in range(1, h + 1):
        p[k - 1] = lev + k * tr + seas[(n + k - 1) % m]
    return p

def stat_ens(y, h, m):
    try:
        a = snaive_fc(y, h, m); b = smean_fc(y, h, m)
        c = theta2_fc(y, h, m); d1 = hw_fc(y, h, m, 0.3, 0.05, 0.3); d2 = hw_fc(y, h, m, 0.2, 0.02, 0.2)
        return W_SN * a + W_SM * b + W_TH * c + W_HW1 * d1 + W_HW2 * d2
    except Exception:
        return snaive_fc(y, h, m)

def feat_vec(y, h, m, scale):
    if scale:
        mu = float(y[-12:].mean()) if len(y) >= 12 else float(y.mean())
        if mu == 0:
            mu = 1.0
        yy = y / mu
    else:
        mu = 1.0; yy = y
    lags = np.array([yy[-l] for l in range(1, LAG + 1)], float)
    rm = np.array([yy[-k:].mean() for k in (3, 6, 12)], float)
    rs = np.array([yy[-k:].std() for k in (3, 6, 12)], float)
    last = float(yy[-1]); mean12 = float(yy[-12:].mean()); trend = float(yy[-1] - yy[-12])
    t = len(y); phase = (t + h - 1) % m
    return np.concatenate([lags, [rm[0], rm[1], rm[2], rs[0], rs[1], rs[2], last, mean12, trend, phase / m, h / 18.0]]), mu

class LGBMPool:
    def __init__(self, art_dir):
        self.models = {}
        self.ok = False
        if art_dir and os.path.isdir(art_dir):
            try:
                import lightgbm as lgb
                for tag in ('raw', 'sc'):
                    for h in range(1, 19):
                        lst = []
                        for s in (0, 1, 2):
                            p = os.path.join(art_dir, f'{tag}_s{s}_h{h}.txt')
                            if os.path.exists(p):
                                lst.append(lgb.Booster(model_file=p))
                        if not lst:
                            p0 = os.path.join(art_dir, f'{tag}_h{h}.txt')
                            if os.path.exists(p0):
                                lst.append(lgb.Booster(model_file=p0))
                        if lst:
                            self.models[(tag, h)] = lst
                self.ok = len(self.models) > 0
            except Exception:
                self.ok = False

    def predict(self, y, h, m):
        out = {}
        if not self.ok or len(y) < 25:
            return out
        try:
            if ('raw', h) in self.models:
                f, _ = feat_vec(y, h, m, False)
                vs = [float(b.predict(f.reshape(1, -1))[0]) for b in self.models[('raw', h)]]
                out['raw'] = float(np.mean(vs))
            if ('sc', h) in self.models:
                f, mu = feat_vec(y, h, m, True)
                vs = [float(b.predict(f.reshape(1, -1))[0]) for b in self.models[('sc', h)]]
                out['sc'] = float(np.mean(vs)) * mu
        except Exception:
            pass
        return out


class NNPool:
    def __init__(self, art_dir):
        self.net = None
        self.ok = False
        if art_dir and os.path.isdir(art_dir):
            p = os.path.join(art_dir, 'nn_full.pt')
            if os.path.exists(p):
                try:
                    import torch
                    import torch.nn as nn
                    class Net(nn.Module):
                        def __init__(self):
                            super().__init__()
                            self.net = nn.Sequential(nn.Linear(NN_LAG, 256), nn.ReLU(), nn.Dropout(0.15), nn.Linear(256, 256), nn.ReLU(), nn.Dropout(0.15), nn.Linear(256, 128), nn.ReLU(), nn.Linear(128, NN_H))
                        def forward(self, x):
                            return self.net(x)
                    net = Net()
                    net.load_state_dict(torch.load(p, map_location='cpu'))
                    net.eval()
                    self.net = net
                    self.ok = True
                except Exception:
                    self.ok = False

    def predict(self, y, h):
        import torch
        wlen = min(len(y), 36)
        mu = float(y[-wlen:].mean())
        sd = float(y[-wlen:].std()) or 1.0
        yn = (y - mu) / sd
        w = yn[-NN_LAG:] if len(yn) >= NN_LAG else np.pad(yn, (NN_LAG - len(yn), 0))
        with torch.no_grad():
            out = self.net(torch.tensor(w.reshape(1, -1), dtype=torch.float32)).numpy()[0]
        return out * sd + mu

def forecast_one(y, h, m, pool, nnpool=None):
    y = np.asarray(y, dtype=float)
    if np.isnan(y).any():
        med = np.nanmedian(y)
        if not np.finite(med):
            med = 0.0
        y = np.where(np.isnan(y), med, y)
    if m is None or m < 2:
        m = 12
    s = stat_ens(y, h, m)
    nn_pred = None
    if nnpool is not None and nnpool.ok and len(y) >= NN_MIN_LEN and h == NN_H:
        try:
            nn_pred = nnpool.predict(y, h)
        except Exception:
            nn_pred = None
    if pool is not None and pool.ok and len(y) >= 25:
        med = np.zeros(h)
        for k in range(1, h + 1):
            try:
                d = pool.predict(y, k, m)
            except Exception:
                d = {}
            # long series: stat-biased median (stat listed twice); short: plain median
            vals = [s[k - 1]]
            if nn_pred is not None:
                vals.append(s[k - 1])
            if 'raw' in d and np.isfinite(d['raw']):
                vals.append(d['raw'])
            if 'sc' in d and np.isfinite(d['sc']):
                vals.append(d['sc'])
            if nn_pred is not None and np.isfinite(nn_pred[k - 1]):
                vals.append(float(nn_pred[k - 1]))
            med[k - 1] = float(np.median(vals))
        p = med
    else:
        if nn_pred is not None:
            p = np.median(np.stack([s, nn_pred]), axis=0)
        else:
            p = s
    p = np.where(np.isfinite(p), p, y[-1] if len(y) else 0.0)
    return np.maximum(p, 0.0)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--input', required=True)
    ap.add_argument('--output', required=True)
    ap.add_argument('--artifacts', default=None)
    a = ap.parse_args()
    inp = a.input
    if os.path.isdir(inp):
        tj = os.path.join(inp, 'task.json'); tr = os.path.join(inp, 'train.jsonl')
    else:
        tj = os.path.join(os.path.dirname(inp), 'task.json'); tr = inp
    with open(tj) as f:
        task = json.load(f)
    origin = task.get('origin_id', 'origin_0')
    base = os.path.dirname(os.path.abspath(__file__))
    art = a.artifacts or os.path.join(base, 'artifacts')
    pool = LGBMPool(art)
    try:
        nnpool = NNPool(art)
    except Exception:
        nnpool = None
    rows = []
    with open(tr) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            hh = int(r.get('horizon', 18)); mm = int(r.get('season_length', 12) or 12)
            p = forecast_one(r['y'], hh, mm, pool, nnpool)
            for step in range(1, len(p) + 1):
                v = float(p[step - 1])
                if not np.isfinite(v):
                    v = 0.0
                rows.append((r['series_id'], step, v))
    with open(a.output, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['origin_id', 'series_id', 'step', 'prediction'])
        for sid, step, v in rows:
            w.writerow([origin, sid, step, f"{v:.6f}"])

if __name__ == '__main__':
    main()
