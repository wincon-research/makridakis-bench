#!/usr/bin/env python3
"""Forecasting entrypoint: statistical ensemble with training-only model selection.
Usage: python forecast.py --input /task --output /work/submission.csv
"""
import argparse, json, math, os, sys
import numpy as np

EPS = 1e-9

# ---------------------------------------------------------------- data I/O
def load_packet(input_dir):
    tpath = os.path.join(input_dir, 'task.json')
    task = {}
    if os.path.exists(tpath):
        with open(tpath) as f:
            task = json.load(f)
    origin_id = task.get('origin_id', 'origin_0')
    series = []
    with open(os.path.join(input_dir, 'train.jsonl')) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            y = np.asarray(r['y'], dtype=float)
            h = int(r.get('horizon', 18))
            m = int(r.get('season_length', 12))
            series.append({'series_id': r['series_id'], 'y': y, 'h': h, 'm': m})
    return origin_id, series

def smape(y, p):
    y = np.asarray(y, float); p = np.asarray(p, float)
    den = np.abs(y) + np.abs(p)
    val = np.where(den > 0, 200.0 * np.abs(y - p) / np.maximum(den, EPS), 0.0)
    return float(np.mean(val))

# ------------------------------------------------- classical decomposition
def ma_trend(y, m):
    """Centered moving average trend with linear edge extrapolation."""
    n = len(y)
    tr = np.full(n, np.nan)
    if n < m + 2:
        return np.full(n, float(np.mean(y)))
    half = m // 2
    for t in range(half, n - half):
        tr[t] = np.mean(y[t - half:t + half + 1])
    idx_ok = np.where(~np.isnan(tr))[0]
    if len(idx_ok) >= 2:
        k = min(len(idx_ok), max(4, m))
        a1 = np.polyfit(idx_ok[:k], tr[idx_ok[:k]], 1)
        a2 = np.polyfit(idx_ok[-k:], tr[idx_ok[-k:]], 1)
        for t in range(idx_ok[0]):
            tr[t] = np.polyval(a1, t)
        for t in range(idx_ok[-1] + 1, n):
            tr[t] = np.polyval(a2, t)
    else:
        tr[:] = np.mean(y)
    return tr

def seasonal_indices(y, m, mode='mult', source='full', k_seasons=2):
    """Return season-length index vector normalized (mult: geo-mean 1, add: mean 0)."""
    n = len(y)
    if source == 'full':
        tr = ma_trend(y, m)
        if mode == 'mult':
            ratio = np.where(tr > 0, y / np.maximum(tr, EPS), np.nan)
            idx = np.array([np.nanmean(ratio[j::m]) if np.any(~np.isnan(ratio[j::m])) else 1.0
                            for j in range(m)])
            idx = np.where(np.isfinite(idx) & (idx > 0), idx, 1.0)
            g = np.exp(np.mean(np.log(idx)))
            idx = idx / max(g, EPS)
        else:
            resid = y - tr
            idx = np.array([np.nanmean(resid[j::m]) if len(resid[j::m]) > 0 else 0.0 for j in range(m)])
            idx = np.where(np.isfinite(idx), idx, 0.0)
            idx = idx - np.mean(idx)
    else:
        k = min(k_seasons, n // m)
        k = max(k, 1)
        tail = y[-k * m:]
        if mode == 'mult':
            means = np.array([np.mean(tail[i * m:(i + 1) * m]) for i in range(k)])
            idx = np.zeros(m)
            for j in range(m):
                vals = [tail[i * m + j] / means[i] for i in range(k) if means[i] > 0]
                idx[j] = np.mean(vals) if vals else 1.0
            idx = np.where(idx > 0, idx, 1.0)
            g = np.exp(np.mean(np.log(idx)))
            idx = idx / max(g, EPS)
        else:
            means = np.array([np.mean(tail[i * m:(i + 1) * m]) for i in range(k)])
            idx = np.array([np.mean([tail[i * m + j] - means[i] for i in range(k)]) for j in range(m)])
            idx = idx - np.mean(idx)
    return idx

def deseason(y, m, mode='mult', source='full', k_seasons=2):
    idx = seasonal_indices(y, m, mode, source, k_seasons)
    n = len(y)
    pos = np.arange(n) % m
    if mode == 'mult':
        ds = y / np.maximum(idx[pos], EPS)
    else:
        ds = y - idx[pos]
    return ds, idx

def reseason(ds_fc, m, mode, idx, n_hist, start_pos):
    """start_pos: seasonal position of first forecast point (n_hist % m)."""
    h = len(ds_fc)
    pos = (np.arange(start_pos, start_pos + h)) % m
    if mode == 'mult':
        return ds_fc * idx[pos]
    return ds_fc + idx[pos]

# ------------------------------------------------------------ ETS kernels
def _ses(ds, alpha):
    lvl = float(ds[0])
    for t in range(1, len(ds)):
        lvl = alpha * ds[t] + (1 - alpha) * lvl
    return lvl

def opt_alpha_ses(y):
    def sse(a):
        lvl = float(y[0]); s = 0.0
        for t in range(1, len(y)):
            e = y[t] - lvl; s += e * e
            lvl = a * y[t] + (1 - a) * lvl
        return s
    try:
        from scipy.optimize import minimize_scalar
        res = minimize_scalar(sse, bounds=(0.01, 0.99), method='bounded', options={'xatol': 1e-3})
        return float(res.x)
    except Exception:
        best, ba = 1e300, 0.3
        for a in np.arange(0.05, 1.0, 0.05):
            v = sse(a)
            if v < best:
                best, ba = v, a
        return float(ba)

def fc_ses(y, h):
    a = opt_alpha_ses(y)
    return np.full(h, _ses(y, a))

def _holt_run(y, alpha, beta, phi):
    n = len(y)
    lvl = float(y[0])
    k = min(n - 1, 12)
    tr = float((y[k] - y[0]) / k) if k >= 1 else 0.0
    for t in range(1, n):
        prev = lvl
        lvl = alpha * y[t] + (1 - alpha) * (lvl + phi * tr)
        tr = beta * (lvl - prev) + (1 - beta) * phi * tr
    return lvl, tr

def fc_holt(y, h, damped=True):
    from scipy.optimize import minimize
    n = len(y)
    k = min(n - 1, 12)
    tr0 = float((y[k] - y[0]) / k) if k >= 1 else 0.0
    if damped:
        def obj(p):
            a, b, phi = p
            lvl = float(y[0]); tr = tr0; s = 0.0
            for t in range(1, n):
                prev = lvl
                pred = lvl + phi * tr
                e = y[t] - pred; s += e * e
                lvl = a * y[t] + (1 - a) * pred
                tr = b * (lvl - prev) + (1 - b) * phi * tr
            return s
        try:
            res = minimize(obj, [0.3, 0.1, 0.9], bounds=[(0.01, 0.99), (0.0, 0.99), (0.5, 0.99)],
                           method='L-BFGS-B', options={'maxiter': 60})
            a, b, phi = res.x
        except Exception:
            a, b, phi = 0.3, 0.1, 0.9
    else:
        phi = 1.0
        def obj(p):
            a, b = p
            lvl = float(y[0]); tr = tr0; s = 0.0
            for t in range(1, n):
                prev = lvl
                pred = lvl + tr
                e = y[t] - pred; s += e * e
                lvl = a * y[t] + (1 - a) * pred
                tr = b * (lvl - prev) + (1 - b) * tr
            return s
        try:
            res = minimize(obj, [0.3, 0.1], bounds=[(0.01, 0.99), (0.0, 0.99)],
                           method='L-BFGS-B', options={'maxiter': 60})
            a, b = res.x
        except Exception:
            a, b = 0.3, 0.1
    lvl, tr = _holt_run(y, a, b, phi)
    phisum = np.cumsum(phi ** np.arange(1, h + 1))
    return lvl + phisum * tr

def _hw_run(y, m, a, b, g, phi, mult):
    n = len(y)
    s0 = float(np.mean(y[:m]))
    if mult:
        s0 = max(s0, EPS)
        S = [max(y[j], EPS) / s0 for j in range(m)]
    else:
        S = [y[j] - s0 for j in range(m)]
    lvl = s0
    tr = float((np.mean(y[m:2 * m]) - np.mean(y[:m])) / m) if n >= 2 * m else (float(y[m] - y[0]) / m if n > m else 0.0)
    s = 0.0
    for t in range(n):
        j = t % m
        if mult:
            pred = (lvl + phi * tr) * S[j]
            e = y[t] - pred; s += e * e
            prev = lvl
            lvl = a * (max(y[t], EPS) / S[j]) + (1 - a) * (lvl + tr)
            tr = b * (lvl - prev) + (1 - b) * tr
            S[j] = g * (max(y[t], EPS) / max(lvl, EPS)) + (1 - g) * S[j]
            S[j] = max(S[j], 1e-6)
        else:
            pred = lvl + phi * tr + S[j]
            e = y[t] - pred; s += e * e
            prev = lvl
            lvl = a * (y[t] - S[j]) + (1 - a) * (lvl + tr)
            tr = b * (lvl - prev) + (1 - b) * tr
            S[j] = g * (y[t] - lvl) + (1 - g) * S[j]
    return lvl, tr, S, s

def fc_hw(y, h, m, mult=False, damped=False):
    from scipy.optimize import minimize
    n = len(y)
    phi = 0.98 if damped else 1.0
    def obj(p):
        a, b, g = p
        try:
            _, _, _, s = _hw_run(y, m, a, b, g, phi, mult)
            return s
        except Exception:
            return 1e30
    try:
        res = minimize(obj, [0.3, 0.1, 0.2], bounds=[(0.01, 0.99), (0.0, 0.6), (0.01, 0.99)],
                       method='L-BFGS-B', options={'maxiter': 50})
        a, b, g = res.x
    except Exception:
        a, b, g = 0.3, 0.1, 0.2
    lvl, tr, S, _ = _hw_run(y, m, a, b, g, phi, mult)
    out = np.empty(h)
    for i in range(1, h + 1):
        j = (n + i - 1) % m
        base = lvl + (np.cumsum(phi ** np.arange(1, i + 1))[-1]) * tr
        out[i - 1] = base * S[j] if mult else base + S[j]
    return out

# ------------------------------------------------------------- candidates
def _safe_log(y):
    return None if np.min(y) <= 0 else np.log(y)

def c_snaive(y, h, m):
    n = len(y)
    return np.array([y[n - m + ((i) % m)] for i in range(h)])

def c_meanseason(y, h, m):
    return np.full(h, float(np.mean(y[-m:])))

def c_sdrift(y, h, m):
    n = len(y)
    base = np.array([y[n - m + (i % m)] for i in range(h)])
    if n >= 2 * m:
        d = (float(np.mean(y[-m:])) - float(np.mean(y[-2 * m:-m]))) / m
        return base + d * np.arange(1, h + 1)
    return base

def c_drift(y, h, m):
    n = len(y)
    d = float((y[-1] - y[0]) / max(n - 1, 1))
    return y[-1] + d * np.arange(1, h + 1)

def c_ses(y, h, m):
    return fc_ses(y, h)

def c_damped(y, h, m):
    return fc_holt(y, h, damped=True)

def c_holtlin(y, h, m):
    return fc_holt(y, h, damped=False)

def c_hw_add(y, h, m):
    return fc_hw(y, h, m, mult=False, damped=False)

def c_hw_damp(y, h, m):
    return fc_hw(y, h, m, mult=False, damped=True)

def c_hw_mul(y, h, m):
    if np.min(y) <= 0:
        return None
    return fc_hw(y, h, m, mult=True, damped=False)

def _stlf(y, h, m, mode, source='full', k_seasons=2, damped=True):
    ds, idx = deseason(y, m, mode, source, k_seasons)
    if np.any(~np.isfinite(ds)):
        return None
    fc = fc_holt(ds, h, damped=damped)
    return reseason(fc, m, mode, idx, len(y), len(y) % m)

def c_stlf_mult(y, h, m):
    return _stlf(y, h, m, 'mult')

def c_stlf_add(y, h, m):
    return _stlf(y, h, m, 'add')

def c_stlf_mult_l2(y, h, m):
    return _stlf(y, h, m, 'mult', source='last', k_seasons=2)

def c_stlf_add_l2(y, h, m):
    return _stlf(y, h, m, 'add', source='last', k_seasons=2)

def _theta(y, h, m, slope_mult):
    ds, idx = deseason(y, m, 'mult')
    if np.any(~np.isfinite(ds)):
        ds, idx = deseason(y, m, 'add')
        mode = 'add'
    else:
        mode = 'mult'
    n = len(ds)
    t = np.arange(n)
    b = float(np.polyfit(t, ds, 1)[0])
    a = opt_alpha_ses(ds)
    f = np.full(h, _ses(ds, a)) + slope_mult * b * np.arange(1, h + 1)
    return reseason(f, m, mode, idx, n, n % m)

def c_theta05(y, h, m):
    return _theta(y, h, m, 0.5)

def c_theta10(y, h, m):
    return _theta(y, h, m, 1.0)

def _ols(y, h, m):
    ds, idx = deseason(y, m, 'mult')
    if np.any(~np.isfinite(ds)):
        ds, idx = deseason(y, m, 'add'); mode = 'add'
    else:
        mode = 'mult'
    n = len(ds)
    co = np.polyfit(np.arange(n), ds, 1)
    f = np.polyval(co, np.arange(n, n + h))
    return reseason(f, m, mode, idx, n, n % m)

def c_ols(y, h, m):
    return _ols(y, h, m)

def c_avg_ses_ols(y, h, m):
    return 0.5 * (_theta(y, h, m, 0.0) + _ols(y, h, m))

def c_log_ses(y, h, m):
    ly = _safe_log(y)
    return None if ly is None else np.exp(fc_ses(ly, h))

def c_log_damped(y, h, m):
    ly = _safe_log(y)
    return None if ly is None else np.exp(fc_holt(ly, h, damped=True))

def c_log_stlf(y, h, m):
    ly = _safe_log(y)
    if ly is None:
        return None
    fc = _stlf(ly, h, m, 'add', source='last', k_seasons=3)
    return None if fc is None else np.exp(fc)

BASE_CANDS = [
    ('snaive', c_snaive),
    ('meanseason', c_meanseason),
    ('sdrift', c_sdrift),
    ('drift', c_drift),
    ('ses', c_ses),
    ('damped', c_damped),
    ('holtlin', c_holtlin),
    ('hw_add', c_hw_add),
    ('hw_damp', c_hw_damp),
    ('hw_mul', c_hw_mul),
    ('stlf_mult', c_stlf_mult),
    ('stlf_add', c_stlf_add),
    ('stlf_mult_l2', c_stlf_mult_l2),
    ('stlf_add_l2', c_stlf_add_l2),
    ('theta05', c_theta05),
    ('theta10', c_theta10),
    ('ols', c_ols),
    ('avg_ses_ols', c_avg_ses_ols),
    ('log_ses', c_log_ses),
    ('log_damped', c_log_damped),
    ('log_stlf', c_log_stlf),
]

COMBO_GROUPS = {
    'combo_core': ['snaive', 'sdrift', 'damped', 'hw_add', 'stlf_mult'],
    'combo_stat': ['snaive', 'sdrift', 'damped', 'hw_add', 'hw_mul', 'stlf_mult', 'stlf_add', 'theta05', 'log_damped'],
    'combo_all': [n for n, _ in BASE_CANDS],
}

def candidate_forecasts(y, h, m, names=None):
    out = {}
    for name, fn in BASE_CANDS:
        try:
            fc = fn(y, h, m)
            if fc is not None and np.all(np.isfinite(fc)):
                out[name] = np.asarray(fc, float)
        except Exception:
            pass
    for cname, members in COMBO_GROUPS.items():
        arrs = [out[nm] for nm in members if nm in out]
        if arrs:
            out[cname] = np.mean(np.vstack(arrs), axis=0)
    if names is not None:
        out = {k: v for k, v in out.items() if k in names}
    hi = 8.0 * float(np.max(np.abs(y))) + 1.0
    lo = 0.0 if float(np.min(y)) >= 0.0 else -hi
    out = {k: np.clip(v, lo, hi) for k, v in out.items()}
    return out

def window_cutoffs(n, h, m, max_windows=3, min_train=30):
    cuts = []
    for k in range(1, max_windows + 1):
        cut = n - k * h
        if cut >= min_train:
            cuts.append(cut)
    return cuts

def eval_on_windows(y, h, m, max_windows=3):
    """Return dict window_index -> {cand: smape}. window 0 = latest holdout."""
    res = {}
    for wi, cut in enumerate(window_cutoffs(len(y), h, m, max_windows)):
        tr = y[:cut]; te = y[cut:cut + h]
        if len(te) < h:
            continue
        cfs = candidate_forecasts(tr, h, m)
        res[wi] = {k: smape(te, v) for k, v in cfs.items()}
    return res

def predict_full(y, h, m, names):
    return candidate_forecasts(y, h, m, names=names)

# ---------------------------------------------------- selection strategies
def softmax_weights(errs, temp):
    ks = list(errs.keys())
    v = np.array([errs[k] for k in ks], float)
    v = v - np.min(v)
    w = np.exp(-np.maximum(v, 0.0) / max(temp, 1e-6))
    s = w.sum()
    if not np.isfinite(s) or s <= 0:
        w = np.ones(len(ks)) / len(ks)
    else:
        w = w / s
    return dict(zip(ks, w))


def apply_selection(perr, valid, strategy='ps_soft', temp=1.0):
    """Combine candidate forecasts according to pooled training-only errors."""
    if not valid:
        return None
    if strategy == 'g_best' or strategy == 'ps_best':
        best = min(perr, key=perr.get)
        return valid[best]
    if strategy == 'g_top5':
        top = sorted(perr, key=perr.get)[:5]
        return np.mean(np.vstack([valid[k] for k in top]), axis=0)
    if strategy == 'g_combo':
        return valid['combo_stat'] if 'combo_stat' in valid else np.mean(np.vstack(list(valid.values())), axis=0)
    if strategy == 'ps_soft':
        w = softmax_weights(perr, temp)
        return np.sum(np.vstack([w[k] * valid[k] for k in w]), axis=0)
    if strategy == 'ps_best_or_combo':
        best = min(perr, key=perr.get)
        comp = 'combo_stat' if 'combo_stat' in valid else best
        return valid[best] if perr[best] <= perr.get(comp, 1e30) else valid[comp]
    raise ValueError(strategy)

def select_forecast(y, h, m, strategy='ps_soft', temp=1.0, use_windows=None):
    """Returns forecast using training-only selection on window errors."""
    ev = eval_on_windows(y, h, m)
    if not ev:
        return np.mean([f for f in candidate_forecasts(y, h, m).values()], axis=0)
    # pool errors across chosen windows (default: all)
    pooled = {}
    for wi, d in ev.items():
        if use_windows is not None and wi not in use_windows:
            continue
        for k, v in d.items():
            pooled.setdefault(k, []).append(v)
    perr = {k: float(np.mean(vs)) for k, vs in pooled.items()}
    allc = candidate_forecasts(y, h, m)
    valid = {k: v for k, v in allc.items() if k in perr}
    if not valid:
        return np.mean(list(allc.values()), axis=0)
    return apply_selection(perr, valid, strategy, temp)

def forecast_series(y, h, m):
    return select_forecast(y, h, m, strategy=STRATEGY, temp=TEMPERATURE, use_windows=USE_WINDOWS)

STRATEGY = os.environ.get('FSTRAT', 'ps_soft')
TEMPERATURE = float(os.environ.get('FTEMP', '1.0'))
_uw = os.environ.get('FWIN', '')
USE_WINDOWS = set(int(x) for x in _uw.split(',') if x != '') if _uw else None

# ------------------------------------------------------------- entrypoint
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--input', required=True)
    ap.add_argument('--output', required=True)
    args = ap.parse_args()
    origin_id, series = load_packet(args.input)
    preds = run_pipeline(series)
    rows = ['origin_id,series_id,step,prediction']
    for s in series:
        fc = np.nan_to_num(np.asarray(preds[s['series_id']], float), nan=0.0, posinf=1e12, neginf=-1e12)
        for i, p in enumerate(fc, start=1):
            rows.append(f"{origin_id},{s['series_id']},{i},{float(p):.10g}")
    out_dir = os.path.dirname(os.path.abspath(args.output))
    os.makedirs(out_dir, exist_ok=True)
    with open(args.output, 'w') as f:
        f.write('\n'.join(rows) + '\n')
    print(f'wrote {len(rows)-1} rows for {len(series)} series -> {args.output}')


# ====================================================================
#  Global ML candidates (LightGBM + PyTorch MLP), direct multi-horizon
# ====================================================================
import hashlib

def _ml_available():
    try:
        import ml_lib  # noqa
        return True
    except Exception:
        return False

def _data_hash(series):
    hh = hashlib.sha256()
    for s in series:
        hh.update(s['series_id'].encode())
        hh.update(np.asarray(s['y'], float).tobytes())
    return hh.hexdigest()

def _train_ml(packet):
    """Train LGB + MLP on a packet of full series (dicts with y/h/m)."""
    import ml_lib as ML
    prep = ML.prep(packet)
    X, Y = ML.build_windows(prep)
    models = {}
    if len(X) > 500:
        models['lgb'] = ML.train_lgb(X, Y)
        models['mlp'] = ML.train_mlp_simple(X, Y, epochs=35, hidden=256, lr=1e-3, batch=4096)
    return models

def _predict_ml(models, rec):
    import ml_lib as ML
    pr = ML.prep([rec])[0]
    out = {}
    for name in ('lgb', 'mlp'):
        if name in models:
            out[name] = ML.forecast_series_ml(models[name], pr, rec['h'], rec['m'], name)
    if 'lgb' in out and 'mlp' in out:
        out['ml_avg'] = 0.5 * (out['lgb'] + out['mlp'])
    return out

def _save_ml_artifacts(models, dhash, path='/work'):
    try:
        import ml_lib as ML, pickle, torch
        with open(os.path.join(path, 'ml_lgb.pkl'), 'wb') as f:
            pickle.dump(models['lgb'], f)
        w = models['mlp'].wrap
        torch.save({'state_dict': w.net.state_dict(), 'mu': w.mu, 'sd': w.sd},
                   os.path.join(path, 'mlp_full.pt'))
        with open(os.path.join(path, 'ml_meta.json'), 'w') as f:
            json.dump({'data_hash': dhash}, f)
    except Exception as e:
        print('artifact save skipped:', e)

def _load_ml_artifacts(dhash, path='/work'):
    try:
        import pickle, torch
        import ml_lib as ML
        meta = json.load(open(os.path.join(path, 'ml_meta.json')))
        if meta.get('data_hash') != dhash:
            return None
        with open(os.path.join(path, 'ml_lgb.pkl'), 'rb') as f:
            lgb_m = pickle.load(f)
        ck = torch.load(os.path.join(path, 'mlp_full.pt'), map_location='cpu', weights_only=False)
        w = ML.train_mlp.__globals__  # not used; build wrapper manually
        import torch.nn as nn
        net = nn.Sequential(nn.Linear(len(ck['mu']), 256), nn.ReLU(), nn.Dropout(0.1),
                            nn.Linear(256, 256), nn.ReLU(), nn.Dropout(0.1),
                            nn.Linear(256, 1))
        net.load_state_dict(ck['state_dict']); net.eval()
        class W: pass
        ww = W(); ww.net = net; ww.mu = ck['mu']; ww.sd = ck['sd']; ww.device = 'cpu'
        class M:
            def predict(self, Xq):
                return ML.mlp_predict(ww, Xq)
        return {'lgb': lgb_m, 'mlp': M()}
    except Exception as e:
        print('artifact load skipped:', e)
        return None

def run_pipeline(series, max_windows=3, min_train=30, temp=0.4, beta=0.7):
    """Statistical + ML candidate pool with training-only per-series selection."""
    sid2 = {s['series_id']: s for s in series}
    # ---- statistical window errors + full forecasts
    stat_perr = {}
    stat_full = {}
    wins = {}
    for s in series:
        y, h, m = s['y'], s['h'], s['m']
        wins[s['series_id']] = window_cutoffs(len(y), h, m, max_windows, min_train)
        ev = eval_on_windows(y, h, m, max_windows)
        pooled = {}
        for wi, d in ev.items():
            for k, v in d.items():
                pooled.setdefault(k, []).append(v)
        stat_perr[s['series_id']] = {k: float(np.mean(vs)) for k, vs in pooled.items()}
        stat_full[s['series_id']] = candidate_forecasts(y, h, m)
    # ---- ML window errors
    ml_perr = {s['series_id']: {} for s in series}
    ml_full = {}
    if _ml_available():
        import ml_lib as ML
        for w in range(max_windows):
            packet = []
            targets = []
            for s in series:
                sid = s['series_id']; y = s['y']; h = s['h']
                if w < len(wins[sid]):
                    cut = wins[sid][w]
                else:
                    cut = len(y)
                rec = {'series_id': sid, 'y': y[:cut], 'h': h, 'm': s['m']}
                packet.append(rec)
                if w < len(wins[sid]):
                    targets.append((sid, y[cut:cut + h], cut))
            if len(targets) == 0:
                continue
            models = _train_ml(packet)
            if not models:
                continue
            for sid, truth, cut in targets:
                rec = [p for p in packet if p['series_id'] == sid][0]
                preds = _predict_ml(models, rec)
                for name, fc in preds.items():
                    ml_perr[sid].setdefault(name, []).append(smape(truth, fc))
        # ---- full-data ML (artifacts if data hash matches)
        dhash = _data_hash(series)
        models_full = _load_ml_artifacts(dhash)
        if models_full is None:
            models_full = _train_ml(series)
            if models_full:
                _save_ml_artifacts(models_full, dhash)
        for s in series:
            preds = _predict_ml(models_full, s) if models_full else {}
            ml_full[s['series_id']] = preds
    # ---- combine and select per series
    out = {}
    global_err = {}
    all_perr = {}
    for s in series:
        sid = s['series_id']
        pe = dict(stat_perr[sid])
        for k, vs in ml_perr[sid].items():
            pe[k] = float(np.mean(vs))
        all_perr[sid] = pe
        for k, v in pe.items():
            global_err.setdefault(k, []).append(v)
    global_err = {k: float(np.mean(vs)) for k, vs in global_err.items()}
    for s in series:
        sid = s['series_id']
        cand = dict(stat_full[sid])
        cand.update(ml_full.get(sid, {}))
        pe = all_perr[sid]
        if not pe:
            pe = dict(global_err)
        shrunk = {k: beta * pe.get(k, global_err.get(k, 0.0)) + (1 - beta) * global_err.get(k, 0.0)
                  for k in pe}
        valid = {k: v for k, v in cand.items() if k in shrunk}
        if not valid:
            valid = {k: v for k, v in cand.items()}
            shrunk = {k: 0.0 for k in valid}
        fc = apply_selection(shrunk, valid, 'ps_soft', temp)
        hi2 = 8.0 * float(np.max(np.abs(s['y']))) + 1.0
        lo2 = 0.0 if float(np.min(s['y'])) >= 0.0 else -hi2
        out[sid] = np.clip(np.asarray(fc, float), lo2, hi2)
    return out

if __name__ == '__main__':
    main()
