import warnings, numpy as np
warnings.filterwarnings("ignore")

# ---------------- helpers ----------------
def _pos(y):
    return np.all(np.asarray(y, float) > 0)

def seasonal_idx(y, m):
    """classical multiplicative seasonal indices from last full seasons"""
    y = np.asarray(y, float)
    n = len(y)
    k = n // m
    if k < 2:
        return None
    z = y[n - k * m:]
    mat = z.reshape(k, m)
    means = mat.mean(axis=1, keepdims=True)
    means[means == 0] = 1.0
    si = (mat / means).mean(axis=0)
    si = si / si.mean()
    return np.where(np.isfinite(si) & (si > 0.01), si, 1.0)

def deseason_mul(y, m):
    si = seasonal_idx(y, m)
    if si is None:
        return np.asarray(y, float), np.ones(m)
    y = np.asarray(y, float)
    n = len(y)
    out = y.copy()
    for i in range(n):
        idx = (i - (n - m * (n // m))) % m
        out[i] = y[i] / si[idx]
    return out, si

def reseason(f, si, m, h):
    fr = np.asarray(f, float)
    for i in range(h):
        fr[i] = fr[i] * si[i % m]
    return fr

# ---------------- model families ----------------
def ets_damped(y, h, m, season="mul"):
    from statsmodels.tsa.holtwinters import ExponentialSmoothing
    y = np.asarray(y, float)
    n = len(y)
    cands = []
    if m and n >= 2 * m + 2:
        if season == "mul" and _pos(y):
            cands.append(dict(trend="add", damped_trend=True, seasonal="mul", seasonal_periods=m))
        cands.append(dict(trend="add", damped_trend=True, seasonal="add", seasonal_periods=m))
    cands.append(dict(trend="add", damped_trend=True, seasonal=None))
    cands.append(dict(trend="add", damped_trend=False, seasonal=None))
    for c in cands:
        try:
            res = ExponentialSmoothing(y, initialization_method="estimated", **c).fit(optimized=True, remove_bias=False)
            f = np.asarray(res.forecast(h), float)
            if np.all(np.isfinite(f)):
                return f
        except Exception:
            continue
    return snaive(y, h, m)

def snaive(y, h, m):
    y = np.asarray(y, float)
    n = len(y)
    if m and n >= m:
        sl = y[-m:]
        rep = np.tile(sl, h // m + 2)[:h]
        # drift per season from seasonal naive one-year change
        if n >= 2 * m:
            prev = y[-2 * m:-m]
            d = (sl - prev) / np.maximum(np.abs(prev), 1e-9)
            d = np.clip(d, -0.5, 0.5)
            rep = rep * (1 + d[np.arange(h) % m])
        return rep
    if n >= 2:
        d = (y[-1] - y[0]) / (n - 1)
        return y[-1] + d * np.arange(1, h + 1)
    return np.full(h, y[-1] if n else 0.0)

def theta_fc(y, h, m, theta=2.0, alpha=0.5):
    y = np.asarray(y, float)
    n = len(y)
    if not (m and n >= 2 * m):
        yd, si = y, np.ones(1)
        m_ = 0
    else:
        yd, si = deseason_mul(y, m)
        m_ = m
    # SES
    lvl = yd[0]
    for v in yd[1:]:
        lvl = alpha * v + (1 - alpha) * lvl
    # slope via OLS on last window
    w = min(n, max(6, 2 * (m_ or 1)))
    t = np.arange(w)
    yy = yd[-w:]
    if w >= 2 and np.ptp(yy) > 0:
        b = np.polyfit(t, yy, 1)[0]
    else:
        b = 0.0
    f = lvl + (theta / 2.0) * b * np.arange(1, h + 1)
    if m_:
        f = reseason(f, si, m_, h)
    return np.maximum(f, 1e-9) if _pos(y) else f

def loglin_fc(y, h, m, kmax=None, damp=1.0):
    """OLS on log y with damped linear trend + Fourier harmonics."""
    y = np.asarray(y, float)
    n = len(y)
    if not _pos(y):
        return snaive(y, h, m)
    ly = np.log(y)
    t = np.arange(n, dtype=float)
    use_seas = bool(m and n >= 2 * m)
    K = (kmax if kmax is not None else (2 if m >= 12 else 1)) if use_seas else 0
    X = [np.ones(n), t]
    for k in range(1, K + 1):
        X.append(np.sin(2 * np.pi * k * t / m)); X.append(np.cos(2 * np.pi * k * t / m))
    X = np.vstack(X).T
    try:
        beta, *_ = np.linalg.lstsq(X, ly, rcond=None)
    except Exception:
        return snaive(y, h, m)
    a, b = beta[0], beta[1]
    steps = np.cumsum(damp ** np.arange(1, h + 1))
    tf = n + np.arange(h, dtype=float) - 1
    fit = a + b * (n - 1) + b * steps
    for k in range(1, K + 1):
        fit = fit + beta[2 + 2 * (k - 1)] * np.sin(2 * np.pi * k * tf / m) + beta[3 + 2 * (k - 1)] * np.cos(2 * np.pi * k * tf / m)
    return np.exp(fit)

def stl_ets(y, h, m):
    from statsmodels.tsa.seasonal import STL
    from statsmodels.tsa.holtwinters import ExponentialSmoothing
    y = np.asarray(y, float)
    n = len(y)
    if not (m and n >= 2 * m + 1):
        return ets_damped(y, h, m, season=None) if True else snaive(y, h, m)
    try:
        if _pos(y):
            res = STL(np.log(y), period=m, robust=True).fit()
            sa = np.exp(res.trend + res.resid)
        else:
            res = STL(y, period=m, robust=True).fit()
            sa = res.trend + res.resid
    except Exception:
        return ets_damped(y, h, m)
    f_seas = res.seasonal[-m:]
    # ETS on seasonally adjusted
    fa = ets_damped(sa, h, 0, season=None)
    rep = np.tile(f_seas, h // m + 2)[:h]
    if _pos(y):
        f = fa * np.exp(rep)
    else:
        f = fa + rep
    return f

def holt_mul_nodamp(y, h, m):
    from statsmodels.tsa.holtwinters import ExponentialSmoothing
    y = np.asarray(y, float)
    n = len(y)
    cands = []
    if m and n >= 2 * m + 2:
        if _pos(y):
            cands.append(dict(trend="mul", damped_trend=False, seasonal="mul", seasonal_periods=m))
        cands.append(dict(trend="add", damped_trend=False, seasonal="add", seasonal_periods=m))
    for c in cands:
        try:
            res = ExponentialSmoothing(y, initialization_method="estimated", **c).fit(optimized=True)
            f = np.asarray(res.forecast(h), float)
            if np.all(np.isfinite(f)):
                return f
        except Exception:
            continue
    return ets_damped(y, h, m)

def glow_fc(y, h, m, phi=0.95):
    """geometric random walk with drift on log scale, damped drift."""
    y = np.asarray(y, float)
    n = len(y)
    if not _pos(y) or n < 4:
        return snaive(y, h, m)
    ly = np.log(y)
    if m and n >= 2 * m:
        # deseasonalize multiplicatively then drift
        yd, si = deseason_mul(y, m)
        ld = np.log(np.maximum(yd, 1e-9))
    else:
        ld, si, m = ly, np.ones(1), 0
    k = min(n, 2 * (m or 6))
    d = np.polyfit(np.arange(k), ld[-k:], 1)[0]
    steps = np.cumsum(phi ** np.arange(1, h + 1))
    f = np.exp(ld[-1] + d * steps)
    if m:
        f = reseason(f, si, m, h)
    return f

def exp_smooth_damped_ratio(y, h, m):
    """ratio-based: last year level * damped growth """
    y = np.asarray(y, float)
    n = len(y)
    if not (m and n >= 2 * m):
        return glow_fc(y, h, m)
    a = y[-m:]
    b = y[-2 * m:-m]
    r = np.median(a / np.maximum(b, 1e-9))
    g = np.clip(r, 0.8, 1.3)
    fr = []
    for i in range(h):
        yr = (i // m) + 1
        fr.append(a[i % m] * (g ** yr))
    return np.array(fr, float)

METHODS = {
    "ets_mul": lambda y, h, m: ets_damped(y, h, m, "mul"),
    "ets_add": lambda y, h, m: ets_damped(y, h, m, "add"),
    "holt_mul": holt_mul_nodamp,
    "theta": theta_fc,
    "loglin": lambda y, h, m: loglin_fc(y, h, m),
    "loglin_d90": lambda y, h, m: loglin_fc(y, h, m, damp=0.90),
    "stl_ets": stl_ets,
    "glow": glow_fc,
    "ratio": exp_smooth_damped_ratio,
    "snaive": snaive,
}

# ---------------- extra families ----------------
def ets_log(y, h, m):
    y = np.asarray(y, float)
    if not _pos(y):
        return ets_damped(y, h, m, "add")
    f = ets_damped(np.log(y), h, m, "mul")
    return np.exp(f)

def theta_log(y, h, m):
    y = np.asarray(y, float)
    if not _pos(y):
        return theta_fc(y, h, m)
    return np.exp(theta_fc(np.log(y), h, m))

def ets_phi(y, h, m, phi=0.8):
    from statsmodels.tsa.holtwinters import ExponentialSmoothing
    y = np.asarray(y, float)
    n = len(y)
    cands = []
    if m and n >= 2 * m + 2:
        cands.append(dict(trend="add", damped_trend=True, seasonal="add", seasonal_periods=m))
    cands.append(dict(trend="add", damped_trend=True, seasonal=None))
    for c in cands:
        try:
            res = ExponentialSmoothing(y, initialization_method="estimated", damped_trend=True,
                                       **{k: v for k, v in c.items() if k != "damped_trend"}).fit(
                optimized=True, remove_bias=False, damping_trend=phi)
            f = np.asarray(res.forecast(h), float)
            if np.all(np.isfinite(f)):
                return f
        except Exception:
            continue
    return ets_damped(y, h, m, "add")

def arima_log(y, h, m):
    from statsmodels.tsa.arima.model import ARIMA
    y = np.asarray(y, float)
    n = len(y)
    if not _pos(y) or n < 12:
        return ets_damped(y, h, m, "add")
    if m and n >= 2 * m:
        yd, si = deseason_mul(y, m)
    else:
        yd, si, m = y, np.ones(1), 0
    ld = np.log(np.maximum(yd, 1e-9))
    best = None
    for order in [(1, 1, 1), (0, 1, 1), (1, 1, 0), (2, 1, 0)]:
        try:
            res = ARIMA(ld, order=order).fit()
            if best is None or res.aic < best[0]:
                best = (res.aic, res)
        except Exception:
            continue
    if best is None:
        return ets_damped(y, h, m, "add")
    f = np.exp(np.asarray(best[1].forecast(h), float))
    if m:
        f = reseason(f, si, m, h)
    return f

def glow98(y, h, m):
    return glow_fc(y, h, m, phi=0.98)

METHODS.update({
    "ets_phi06": lambda y, h, m: ets_phi(y, h, m, 0.65),
    "ets_phi09": lambda y, h, m: ets_phi(y, h, m, 0.9),
    "ets_log": ets_log,
    "theta_log": theta_log,
    "ets_phi08": lambda y, h, m: ets_phi(y, h, m, 0.8),
    "arima_log": arima_log,
    "glow98": glow98,
})

def theilsen_fc(y, h, m):
    """Robust log-linear trend (Theil-Sen) + median multiplicative seasonal indices."""
    y = np.asarray(y, float)
    n = len(y)
    if not _pos(y) or n < 8:
        return snaive(y, h, m)
    ly = np.log(y)
    k = min(n, 6 * (m or 6))
    t = np.arange(k, dtype=float)
    seg = ly[-k:]
    idx = np.arange(k)
    slopes = []
    for i in range(k):
        for j in range(i + 1, k):
            slopes.append((seg[j] - seg[i]) / (j - i))
    b = float(np.median(slopes)) if slopes else 0.0
    b = float(np.clip(b, -0.15, 0.15))
    a = float(np.median(seg - b * t))
    steps = np.cumsum(0.85 ** np.arange(1, h + 1))
    fit = a + b * (k - 1) + b * steps
    if m and n >= 2 * m:
        si = seasonal_idx(y, m)
        tgt = n + np.arange(h)
        fit = fit + np.log(np.maximum(si[tgt % m], 1e-6))
    return np.exp(fit)

def ets_phi05(y, h, m):
    return ets_phi(y, h, m, 0.5)

METHODS.update({"theilsen": theilsen_fc, "ets_phi05": ets_phi05})
