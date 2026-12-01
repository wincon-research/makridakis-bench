"""v4 (v3 + yearly LightGBM blend): per-frequency statistical ensemble.
MONTHLY: geometric-mean(theta, deseasonalized-drift, ETS-AIC, seasonal-naive); QUARTERLY: median of same four;
YEARLY: deseasonalized-drift (trend; m==1 -> drift).
All fitted on provided history only; deterministic; no artifacts."""
import argparse, os, json, csv
import numpy as np
import warnings
warnings.filterwarnings('ignore')
import sys as _sys
_sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

def ses_forecast(y, h):
    n = len(y)
    if n == 1:
        return np.full(h, y[0])
    best_a, best_sse = 0.2, np.inf
    for a in (0.05,0.1,0.15,0.2,0.3,0.4,0.5,0.6,0.7,0.8,0.9,0.95):
        level = y[0]; sse = 0.0
        for t in range(1, n):
            e = y[t]-level; sse += e*e; level = a*y[t]+(1-a)*level
        if sse < best_sse:
            best_sse, best_a = sse, a
    level = y[0]
    for t in range(1, n):
        level = best_a*y[t]+(1-best_a)*level
    return np.full(h, level)

def theta_fc(y, h, m):
    y = np.asarray(y, float); n = len(y)
    t = np.arange(n)
    A = np.vstack([np.ones(n), t]).T
    try:
        (b0, b1), _, _, _ = np.linalg.lstsq(A, y, rcond=None)
    except Exception:
        b0, b1 = y[0], 0.0
    trend_in = b0 + b1*t
    trend_f = b0 + b1*np.arange(n, n+h)
    f = 0.5*(trend_f + ses_forecast(2*y - trend_in, h))
    if m > 1 and n >= 2*m:
        detr = y - trend_in
        seas = np.zeros(m); cnt = np.zeros(m)
        for i in range(n):
            seas[i % m] += detr[i]; cnt[i % m] += 1
        seas = seas/np.maximum(cnt, 1); seas -= seas.mean()
        for k in range(h):
            f[k] += seas[(n+k) % m]
    return f

def naive2_fc(y, h, m):
    y = np.asarray(y, float); n = len(y)
    if m <= 1 or n < 2:
        d = (y[-1]-y[0])/(n-1) if n > 1 else 0.0
        return y[-1] + d*np.arange(1, h+1)
    t = np.arange(n)
    A = np.vstack([np.ones(n), t]).T
    try:
        (b0, b1), _, _, _ = np.linalg.lstsq(A, y, rcond=None)
    except Exception:
        b0, b1 = y[0], 0.0
    trend = b0 + b1*t
    detr = y - trend
    seas = np.zeros(m); cnt = np.zeros(m)
    for i in range(n):
        seas[i % m] += detr[i]; cnt[i % m] += 1
    seas = seas/np.maximum(cnt, 1); seas -= seas.mean()
    adj = y - seas[np.arange(n) % m]
    d = (adj[-1]-adj[0])/(n-1)
    base = adj[-1] + d*np.arange(1, h+1)
    sf = np.array([seas[(n+k) % m] for k in range(h)])
    return base + sf

def snaive_fc(y, h, m):
    y = np.asarray(y, float); n = len(y)
    if m <= 1:
        return np.full(h, y[-1])
    mm = min(m, n)
    return np.array([y[n-mm+(k % mm)] for k in range(h)], float)

def ets_fc(y, h, m):
    y = np.asarray(y, float)
    try:
        from statsmodels.tsa.holtwinters import ExponentialSmoothing
        if m <= 1 or len(y) < 2*m:
            cfgs = [{'trend':'add'}, {'trend':'add','damped_trend':True}, {'trend':None}]
        else:
            cfgs = [{'trend':'add','seasonal':'add','seasonal_periods':m},
                    {'trend':'add','damped_trend':True,'seasonal':'add','seasonal_periods':m},
                    {'trend':'add','seasonal':'mul','seasonal_periods':m},
                    {'trend':None,'seasonal':'add','seasonal_periods':m}]
        best, bestaic = None, np.inf
        for c in cfgs:
            try:
                fit = ExponentialSmoothing(y, **c).fit(optimized=True, use_brute=True)
                if np.isfinite(fit.aic) and fit.aic < bestaic:
                    bestaic, best = fit.aic, fit
            except Exception:
                continue
        if best is None:
            return theta_fc(y, h, m)
        return np.asarray(best.forecast(h), float)
    except Exception:
        return theta_fc(y, h, m)

def forecast_series(y, h, m, freq, yearly_model=None):
    cands = [theta_fc(y,h,m), naive2_fc(y,h,m), ets_fc(y,h,m), snaive_fc(y,h,m)]
    if freq == 'YEARLY':
        f0 = np.asarray(naive2_fc(y, h, m), float)
        if yearly_model is not None:
            try:
                from yearly_lgbm import predict_yearly
                f1 = predict_yearly(yearly_model, y, h)
                f = 0.5*(f0 + f1)
            except Exception:
                f = f0
        else:
            f = f0
    elif freq == 'MONTHLY':
        arr = np.maximum(np.array(cands), 1e-6)
        f = np.exp(np.mean(np.log(arr), axis=0))
    else:
        f = np.median(np.array(cands), axis=0)
    f = np.asarray(f, float)
    if min(y) > 0:
        f = np.maximum(f, max(min(y)*0.1, 1e-2))
    bad = ~np.isfinite(f)
    if np.any(bad):
        f[bad] = np.mean(y)
    return f

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--input', required=True)
    ap.add_argument('--output', required=True)
    a = ap.parse_args()
    recs = []
    for name in ('train.jsonl', 'prices.csv', 'context.json'):
        p = os.path.join(a.input, name)
        if os.path.exists(p) and name == 'train.jsonl':
            with open(p) as fh:
                for line in fh:
                    line = line.strip()
                    if line:
                        recs.append(json.loads(line))
            break
    if not recs:
        for fn in os.listdir(a.input):
            if fn.endswith('.jsonl'):
                with open(os.path.join(a.input, fn)) as fh:
                    for line in fh:
                        line = line.strip()
                        if line:
                            recs.append(json.loads(line))
                break
    origin = 'origin_0'
    tj = os.path.join(a.input, 'task.json')
    if os.path.exists(tj):
        try:
            origin = json.load(open(tj)).get('origin_id', origin)
        except Exception:
            pass
    yearly_model = None
    try:
        yh = [np.asarray(d['y'], float) for d in recs if d.get('frequency', '') == 'YEARLY']
        if len(yh) > 0:
            from yearly_lgbm import train_yearly
            yearly_model = train_yearly(yh)
    except Exception:
        yearly_model = None
    rows = []
    for d in recs:
        sid = d['series_id']; y = d['y']; h = int(d['horizon']); m = int(d.get('season_length', 1))
        freq = d.get('frequency', '')
        f = forecast_series(y, h, m, freq, yearly_model)
        for k in range(h):
            rows.append((sid, k+1, float(f[k])))
    with open(a.output, 'w', newline='') as out:
        w = csv.writer(out)
        w.writerow(['origin_id','series_id','step','prediction'])
        for sid, step, pred in rows:
            w.writerow([origin, sid, step, pred])

if __name__ == '__main__':
    main()
