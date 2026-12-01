import numpy as np, warnings
warnings.filterwarnings("ignore")

def acf(x, k):
    x = np.asarray(x, float); m = x.mean(); d = ((x-m)**2).sum()
    if d <= 0: return 0.0
    return ((x[k:]-m)*(x[:-k]-m)).sum()/d

def is_seasonal(y, m):
    n = len(y)
    if m <= 1 or n < 3*m: return False
    r = np.array([acf(y, k) for k in range(1, m+1)])
    lim = 1.645*np.sqrt((1+2*(r[:-1]**2).sum())/n)
    return abs(r[-1]) > lim

def seas_indices(y, m, mult=True):
    n = len(y)
    # centered moving average
    if m % 2 == 0:
        w = np.r_[0.5, np.ones(m-1), 0.5]/m
    else:
        w = np.ones(m)/m
    ma = np.convolve(y, w, mode='valid'); off = (len(w)-1)//2
    tr = np.full(n, np.nan); tr[off:off+len(ma)] = ma
    r = y/tr if mult else y-tr
    idx = np.array([np.nanmean(r[i::m]) if np.isfinite(r[i::m]).any() else (1.0 if mult else 0.0) for i in range(m)])
    idx = idx/idx.mean() if mult else idx-idx.mean()
    return idx

def deseason(y, m):
    y = np.asarray(y, float); n = len(y)
    mult = (y.min() > 0)
    if is_seasonal(y, m):
        idx = seas_indices(y, m, mult)
        if mult and (idx.min() <= 0.05): idx = np.ones(m)
    else:
        idx = np.ones(m) if mult else np.zeros(m)
    s_in = idx[np.arange(n) % m]
    return (y/s_in if mult else y-s_in), idx, mult

def reseason(f, idx, mult, n, m):
    s = idx[(n+np.arange(len(f))) % m]
    return f*s if mult else f+s

def ses_fit(y):
    best = (np.inf, 0.5, y[0])
    for a in np.linspace(0.02, 0.99, 50):
        l = y[0]; sse = 0.0
        for t in range(1, len(y)):
            e = y[t]-l; sse += e*e; l += a*e
        if sse < best[0]: best = (sse, a, l)
    return best[1], best[2]

def theta(y, h, m, th=2.0):
    y = np.asarray(y, float); n = len(y)
    d, idx, mult = deseason(y, m)
    t = np.arange(n); b, a0 = np.polyfit(t, d, 1)
    line = a0+b*t
    tl = th*d+(1-th)*line
    a, l = ses_fit(tl)
    w = 1.0/th
    f = w*(l) + (1-w)*(a0+b*(n+np.arange(h)))
    # SES drift correction omitted (std M4 benchmark form)
    return reseason(f, idx, mult, n, m)

def snaive(y, h, m):
    y = np.asarray(y, float)
    if len(y) < m: return np.repeat(y[-1], h)
    return np.array([y[len(y)-m+(i % m)] for i in range(h)])

def snaive_avg(y, h, m, k=3):
    """seasonal naive averaged over the last k seasonal cycles with linearly decaying weights (k, k-1, ..., 1)"""
    y = np.asarray(y, float)
    if m <= 1 or len(y) < m: return snaive(y, h, m)
    w = np.arange(k, 0, -1, dtype=float); k = max(1, min(k, len(y)//m)); w = w[:k]/w[:k].sum()
    out = np.zeros(h)
    for c in range(k):
        seg = y[len(y)-(c+1)*m:len(y)-c*m]
        out += w[c]*seg[np.arange(h) % m]
    return out

def naive2(y, h, m):
    y = np.asarray(y, float); d, idx, mult = deseason(y, m)
    return reseason(np.repeat(d[-1], h), idx, mult, len(y), m)

def ses_s(y, h, m):
    y = np.asarray(y, float); d, idx, mult = deseason(y, m)
    a, l = ses_fit(d)
    return reseason(np.repeat(l, h), idx, mult, len(y), m)

def damped_s(y, h, m):
    y = np.asarray(y, float); d, idx, mult = deseason(y, m); n = len(d)
    best = None
    b0 = (d[min(n-1, m)]-d[0])/max(1, min(n-1, m))
    for a in (0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 0.9):
        for be in (0.01, 0.05, 0.1, 0.2, 0.4):
            for phi in (0.8, 0.9, 0.95, 0.98):
                l, b = d[0], b0; sse = 0.0
                for t in range(1, n):
                    p = l+phi*b; e = d[t]-p; sse += e*e
                    ln = p+a*e; b = phi*b+a*be*e; l = ln
                if best is None or sse < best[0]: best = (sse, l, b, phi)
    _, l, b, phi = best
    f = l + b*np.cumsum(phi**np.arange(1, h+1))
    return reseason(f, idx, mult, n, m)

def ets_sm(y, h, m):
    from statsmodels.tsa.holtwinters import ExponentialSmoothing
    y = np.asarray(y, float)
    try:
        seas = 'mul' if (y.min() > 0) else 'add'
        if len(y) < 2*m+2 or m <= 1:
            mod = ExponentialSmoothing(y, trend='add', damped_trend=True)
        else:
            mod = ExponentialSmoothing(y, trend='add', damped_trend=True, seasonal=seas, seasonal_periods=m)
        f = np.asarray(mod.fit().forecast(h))
        if not np.all(np.isfinite(f)): raise ValueError
        return f
    except Exception:
        return damped_s(y, h, m)

def arima_sm(y, h, m):
    from statsmodels.tsa.statespace.sarimax import SARIMAX
    y = np.asarray(y, float)
    try:
        pos = y.min() > 0
        z = np.log(y) if pos else y
        if len(y) >= 3*m and m > 1:
            mod = SARIMAX(z, order=(0,1,1), seasonal_order=(0,1,1,m))
        else:
            mod = SARIMAX(z, order=(0,1,1))
        f = np.asarray(mod.fit(disp=False, maxiter=50).forecast(h))
        f = np.exp(f) if pos else f
        if not np.all(np.isfinite(f)) or np.abs(f).max() > 20*np.abs(y).max(): raise ValueError
        return f
    except Exception:
        return theta(y, h, m)

STAT = {'theta': theta, 'snaive': snaive, 'naive2': naive2, 'ses': ses_s, 'damped': damped_s, 'ets': ets_sm}

def smape(y, p):
    y = np.asarray(y, float); p = np.asarray(p, float)
    den = np.abs(y)+np.abs(p)
    return np.mean(np.where(den == 0, 0, 200*np.abs(y-p)/np.where(den == 0, 1, den)))
