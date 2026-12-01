import numpy as np
from scipy.optimize import minimize

def acf(x, k):
    m = x.mean(); d = x - m
    return np.sum(d[:-k]*d[k:]) / np.sum(d*d) if np.sum(d*d) > 0 else 0.0

def seasonality_test(y, m):
    if m <= 1 or len(y) < 3*m: return False
    r = np.array([acf(y, k) for k in range(1, m+1)])
    lim = 1.645*np.sqrt((1+2*np.sum(r[:-1]**2))/len(y))
    return abs(r[m-1]) > lim

def seasonal_indices(y, m):
    n = len(y)
    if m % 2 == 0:
        w = np.r_[0.5, np.ones(m-1), 0.5]/m
    else:
        w = np.ones(m)/m
    ma = np.convolve(y, w, mode='valid')
    off = (len(w)-1)//2
    ratio = np.full(n, np.nan)
    ratio[off:off+len(ma)] = y[off:off+len(ma)]/ma
    si = np.array([np.nanmean(ratio[i::m]) for i in range(m)])
    si = si/np.mean(si)
    return si  # index by position mod m

def ses_fit(y):
    best = None
    for a in np.linspace(0.05, 1.0, 20):
        l = y[0]; sse = 0
        for t in range(1, len(y)):
            e = y[t]-l; sse += e*e; l += a*e
        if best is None or sse < best[0]: best = (sse, a, l)
    return best

def ses(y, h):
    _, a, l = ses_fit(y)
    return np.full(h, l)

def _holt_sse(p, y, damped):
    a, b = p[0], p[1]; phi = p[2] if damped else 1.0
    l = y[0]; tr = y[1]-y[0] if len(y) > 1 else 0; sse = 0
    for t in range(1, len(y)):
        f = l + phi*tr; e = y[t]-f; sse += e*e
        ln = f + a*e; tr = phi*tr + a*b*e; l = ln
    return sse, l, tr

def holt(y, h, damped=False):
    best = None
    phis = [0.8, 0.9, 0.95, 0.98] if damped else [1.0]
    for a in [0.1, 0.3, 0.5, 0.8, 1.0]:
        for b in [0.01, 0.05, 0.1, 0.3]:
            for phi in phis:
                s, l, tr = _holt_sse([a, b, phi], y, True)
                if best is None or s < best[0]: best = (s, l, tr, phi)
    _, l, tr, phi = best
    steps = np.cumsum(phi**np.arange(1, h+1))
    return l + steps*tr

def theta(y, h):
    n = len(y); t = np.arange(n)
    b = np.polyfit(t, y, 1)[0]
    _, a, l = ses_fit(y)
    return l + 0.5*b*(np.arange(1, h+1) - 1 + 1/a - ((1-a)**n)/a)

def naive(y, h):
    return np.full(h, y[-1])

def deseason(y, m):
    if seasonality_test(y, m):
        si = seasonal_indices(y, m)
        n = len(y)
        sin = si[np.arange(n) % m]
        return y/sin, si, True
    return y.copy(), None, False

def reseason(f, si, n, m):
    if si is None: return f
    return f*si[(n+np.arange(len(f))) % m]

def all_methods(y, h, m):
    y = np.asarray(y, float)
    n = len(y)
    yd, si, _ = deseason(y, m)
    out = {}
    out['naive2'] = reseason(naive(yd, h), si, n, m)
    out['ses'] = reseason(ses(yd, h), si, n, m)
    out['holt'] = reseason(holt(yd, h, False), si, n, m)
    out['damped'] = reseason(holt(yd, h, True), si, n, m)
    out['theta'] = reseason(theta(yd, h), si, n, m)
    if m > 1 and n > m:
        out['snaive'] = y[n-m+np.arange(h) % m]
    else:
        out['snaive'] = out['naive2']
    out['comb'] = (out['ses']+out['holt']+out['damped'])/3
    return out
