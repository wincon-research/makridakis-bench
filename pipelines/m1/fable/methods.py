import numpy as np
from scipy.optimize import minimize

def seasonality_test(y, m):
    """M4-style seasonality test using ACF at lag m."""
    n = len(y)
    if m <= 1 or n < 3 * m:
        return False
    ym = y - y.mean()
    denom = (ym ** 2).sum()
    if denom <= 0:
        return False
    acf = np.array([(ym[:n - k] * ym[k:]).sum() / denom for k in range(1, m + 1)])
    limit = 1.645 * np.sqrt((1 + 2 * (acf[:-1] ** 2).sum()) / n)
    return abs(acf[-1]) > limit

def seasonal_indices(y, m):
    """Classical multiplicative decomposition seasonal indices (length m, aligned to y[0])."""
    n = len(y)
    if m % 2 == 0:
        w = np.r_[0.5, np.ones(m - 1), 0.5] / m
    else:
        w = np.ones(m) / m
    trend = np.convolve(y, w, mode='valid')
    off = (len(w) - 1) // 2
    ratio = np.full(n, np.nan)
    ratio[off:off + len(trend)] = y[off:off + len(trend)] / np.where(trend == 0, np.nan, trend)
    si = np.array([np.nanmean(ratio[i::m]) for i in range(m)])
    si = np.where(np.isnan(si), 1.0, si)
    si = si / si.mean()
    return si

def deseasonalize(y, m, h):
    n = len(y)
    if m > 1 and seasonality_test(y, m):
        si = seasonal_indices(y, m)
        in_s = si[np.arange(n) % m]
        out_s = si[np.arange(n, n + h) % m]
        return y / in_s, out_s, True
    return y.copy(), np.ones(h), False

def ses(y, h, alpha=None):
    n = len(y)
    def run(a):
        l = y[0]; sse = 0.0
        for t in range(1, n):
            e = y[t] - l; sse += e * e; l = l + a * e
        return sse, l
    if alpha is None:
        best = None
        for a in np.linspace(0.02, 1.0, 50):
            s, l = run(a)
            if best is None or s < best[0]:
                best = (s, a, l)
        alpha = best[1]; level = best[2]
    else:
        _, level = run(alpha)
    return np.full(h, level), alpha

def theta(y, h, m):
    yd, out_s, _ = deseasonalize(y, m, h)
    n = len(yd)
    t = np.arange(n)
    b, a = np.polyfit(t, yd, 1)
    f_ses, alpha = ses(yd, h)
    drift = b * 0.5 * (np.arange(1, h + 1) + (1 - (1 - alpha) ** n) / alpha)
    f = f_ses + drift
    return np.maximum(f * out_s, 0)

def holt(y, h, m, damped=True):
    yd, out_s, _ = deseasonalize(y, m, h)
    n = len(yd)
    if n < 3:
        return np.maximum(np.full(h, yd[-1]) * out_s, 0)
    # vectorized grid search over (alpha, beta, phi)
    A = np.array([0.1, 0.2, 0.35, 0.5, 0.7, 0.9])
    B = np.array([0.02, 0.05, 0.1, 0.2, 0.4])
    P = np.array([0.8, 0.88, 0.94, 0.98]) if damped else np.array([1.0])
    a, b, phi = np.meshgrid(A, B, P, indexing='ij'); a = a.ravel(); b = b.ravel(); phi = phi.ravel()
    l = np.full(a.shape, yd[0]); tr = np.full(a.shape, yd[1] - yd[0]); sse = np.zeros(a.shape)
    for t in range(1, n):
        f = l + phi * tr; e = yd[t] - f; sse += e * e
        l, tr = f + a * e, phi * tr + a * b * e
    i = int(np.argmin(sse))
    steps = np.arange(1, h + 1)
    damp = np.cumsum(phi[i] ** steps) if damped else steps
    f = l[i] + damp * tr[i]
    return np.maximum(f * out_s, 0)

def naive(y, h, m):
    return np.full(h, y[-1])

def snaive(y, h, m):
    n = len(y)
    if m > 1 and n >= m:
        return np.array([y[n - m + (i % m)] for i in range(h)])
    return naive(y, h, m)

def ses_seasonal(y, h, m):
    yd, out_s, _ = deseasonalize(y, m, h)
    f, _ = ses(yd, h)
    return np.maximum(f * out_s, 0)

def naive2(y, h, m):
    yd, out_s, _ = deseasonalize(y, m, h)
    return np.maximum(yd[-1] * out_s, 0)

def comb(y, h, m):
    return (ses_seasonal(y, h, m) + holt(y, h, m, damped=False) + holt(y, h, m, damped=True)) / 3

METHODS = {'naive': naive, 'snaive': snaive, 'naive2': naive2, 'ses': ses_seasonal,
           'theta': theta, 'holt': lambda y, h, m: holt(y, h, m, False),
           'damped': lambda y, h, m: holt(y, h, m, True), 'comb': comb}

def log_ses(y, h, m):
    yd, out_s, _ = deseasonalize(y, m, h)
    f, _ = ses(np.log(np.maximum(yd, 1e-6)), h)
    return np.exp(f) * out_s
