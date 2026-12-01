import numpy as np
from scipy.optimize import minimize_scalar, minimize

def seas_test(y, m):
    n = len(y)
    if m <= 1 or n < 3 * m: return False
    yc = y - y.mean()
    d = (yc ** 2).sum()
    if d <= 0: return False
    ac = np.array([(yc[k:] * yc[:-k]).sum() / d for k in range(1, m + 1)])
    lim = 1.645 * np.sqrt((1 + 2 * (ac[:-1] ** 2).sum()) / n)
    return abs(ac[-1]) > lim

def seas_idx(y, m):
    """classical multiplicative decomposition indices (length m, aligned to position i%m)"""
    n = len(y)
    if m % 2 == 0:
        w = np.r_[0.5, np.ones(m - 1), 0.5] / m
    else:
        w = np.ones(m) / m
    ma = np.convolve(y, w, mode='valid')
    off = (len(w) - 1) // 2
    ratio = y[off:off + len(ma)] / np.maximum(ma, 1e-8)
    idx = np.ones(m)
    pos = (np.arange(len(ma)) + off) % m
    for k in range(m):
        r = ratio[pos == k]
        if len(r): idx[k] = r.mean()
    idx = idx / idx.mean()
    return idx

def deseason(y, m):
    n = len(y)
    if np.min(y) > 0 and seas_test(y, m):
        idx = seas_idx(y, m)
        if np.all(np.isfinite(idx)) and idx.min() > 0.05:
            return y / idx[np.arange(n) % m], idx
    return y, np.ones(max(m, 1))

def ses_fit(y):
    def sse(a):
        l = y[0]; e = 0.0
        for v in y[1:]:
            e += (v - l) ** 2; l = a * v + (1 - a) * l
        return e
    r = minimize_scalar(sse, bounds=(0.01, 0.99), method='bounded')
    a = r.x; l = y[0]
    for v in y[1:]: l = a * v + (1 - a) * l
    return a, l

def theta_fc(y, h, theta=2.0):
    n = len(y)
    t = np.arange(n)
    b = np.polyfit(t, y, 1)[0] if n > 1 else 0.0
    a, l = ses_fit(y)
    drift = b * (1 - 1 / theta)
    hh = np.arange(1, h + 1)
    return l + drift * ((1 - (1 - a) ** n) / a + hh - 1)

def damped_fc(y, h):
    n = len(y)
    if n < 4: return np.full(h, y[-1])
    def run(p):
        a, b, phi = p
        l = y[0]; t = y[1] - y[0]; e = 0.0
        for v in y[1:]:
            f = l + phi * t; e += (v - f) ** 2
            ln = a * v + (1 - a) * f
            t = b * (ln - l) + (1 - b) * phi * t; l = ln
        return e, l, t
    best = None
    for x0 in [(0.3, 0.1, 0.9), (0.8, 0.1, 0.95)]:
        r = minimize(lambda p: run(p)[0], x0, method='L-BFGS-B', bounds=[(0.01, 0.99), (0.001, 0.99), (0.7, 0.98)])
        if best is None or r.fun < best.fun: best = r
    a, b, phi = best.x
    _, l, t = run(best.x)
    hh = np.arange(1, h + 1)
    return l + t * np.cumsum(phi ** hh)

def ses_fc(y, h):
    return np.full(h, ses_fit(y)[1])

def base_models(y, h, m):
    y = np.asarray(y, float); n = len(y)
    yd, idx = deseason(y, m)
    si = idx[(n + np.arange(h)) % len(idx)]
    out = {}
    out['naive2'] = yd[-1] * si
    out['ses'] = ses_fc(yd, h) * si
    out['theta'] = theta_fc(yd, h) * si
    out['damped'] = damped_fc(yd, h) * si
    return out
