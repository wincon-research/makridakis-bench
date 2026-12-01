"""Per-series statistical forecast zoo. All functions: f(y:list[float], h:int, m:int) -> np.ndarray(h)"""
import numpy as np


def safe(x):
    return np.maximum(np.nan_to_num(np.asarray(x, dtype=float), nan=0.0, posinf=0.0, neginf=0.0), 0.0)


def naive(y, h, m=1):
    return np.full(h, y[-1])


def drift(y, h, m=1):
    n = len(y)
    if n < 2:
        return np.full(h, y[-1])
    slope = (y[-1] - y[0]) / (n - 1)
    return y[-1] + slope * np.arange(1, h + 1)


def snaive(y, h, m=1):
    n = len(y)
    if m <= 1 or n < 2 * m:
        return np.full(h, y[-1])
    last = np.array(y[n - m:][::-1])[::-1]
    return np.array([last[i % m] for i in range(h)])


def seasonal_factors(y, m):
    """Multiplicative classical-decomposition seasonal indices (normalized to mean 1)."""
    n = len(y)
    if m <= 1 or n < 2 * m:
        return None
    trend = np.convolve(np.asarray(y, dtype=float), np.ones(m) / m, mode='valid')
    # centered MA approximation
    if m % 2 == 0:
        w = np.ones(m + 1) / (2 * m)
        w[0] = w[-1] = 0.5 / m
        cma = np.convolve(np.asarray(y, dtype=float), w, mode='valid')
        # cma has length n - m; centered: corresponds to index (m/2) .. n-m/2-1
        start = m // 2
    else:
        w = np.ones(m) / m
        cma = np.convolve(np.asarray(y, dtype=float), w, mode='valid')
        start = m // 2
    ratios = []
    for i in range(len(cma)):
        ratios.append(y[start + i] / cma[i] if cma[i] > 1e-12 else 1.0)
    fac = np.ones(m)
    for s in range(m):
        vals = [ratios[i] for i in range(len(ratios)) if (start + i) % m == s]
        if vals:
            fac[s] = np.mean(vals)
    mean_f = fac.mean()
    if mean_f <= 1e-9:
        return None
    fac = fac / mean_f
    return fac


def ses_forecast(y, alphas=None):
    n = len(y)
    if alphas is None:
        alphas = np.arange(0.05, 1.01, 0.05)
    best_a, best_sse, best_lvl = 0.5, np.inf, y[-1]
    for a in alphas:
        lvl = y[0]
        sse = 0.0
        for t in range(1, n):
            e = y[t] - lvl
            sse += e * e
            lvl = lvl + a * e
        if sse < best_sse:
            best_sse, best_a, best_lvl = sse, a, lvl
    return best_a, best_lvl


def ses_forecast_fast(y, alphas=None):
    """Vectorized across alphas using cumulative form: lvl_t = a*y_t + (1-a)*lvl_{t-1}"""
    y = np.asarray(y, dtype=float)
    n = len(y)
    if alphas is None:
        alphas = np.arange(0.05, 1.001, 0.05)
    A = np.asarray(alphas)
    lvl = np.full(len(A), y[0])
    sse = np.zeros(len(A))
    for t in range(1, n):
        e = y[t] - lvl
        sse += e * e
        lvl = lvl + A * e
    i = int(np.argmin(sse))
    return float(A[i]), float(lvl[i])


def deseason(y, m):
    fac = seasonal_factors(y, m)
    if fac is None:
        return np.asarray(y, dtype=float).copy(), None
    n = len(y)
    idx = np.arange(n) % m
    ys = np.asarray(y, dtype=float) / fac[idx]
    return ys, fac


def reseason(pred_s, fac, n, m):
    h = len(pred_s)
    idx = np.arange(n, n + h) % m
    return pred_s * fac[idx]


def naive2(y, h, m=1):
    """Naive on seasonally adjusted, reseasonalized."""
    ys, fac = deseason(y, m)
    pred = np.full(h, ys[-1])
    if fac is not None:
        pred = reseason(pred, fac, len(y), m)
    return pred


def theta(y, h, m=1, theta_drift=True):
    """Standard Theta (m=2): SES on theta-2 line + half linear trend, multiplicative seasonality."""
    ys, fac = deseason(y, m)
    n = len(ys)
    t = np.arange(1, n + 1, dtype=float)
    if n < 3 or np.ptp(ys) == 0:
        pred = np.full(h, ys[-1])
    else:
        b1, b0 = np.polyfit(t, ys, 1)
        theta2 = 2 * ys - (b0 + b1 * t)
        a, lvl = ses_forecast_fast(theta2)
        tf = np.arange(n + 1, n + h + 1, dtype=float)
        pred = 0.5 * lvl + 0.5 * (b0 + b1 * tf)
        if not theta_drift:
            pred = lvl + 0.5 * b1 * tf
    if fac is not None:
        pred = reseason(pred, fac, n, m)
    return pred


def ses_pred(y, h, m=1):
    ys, fac = deseason(y, m)
    a, lvl = ses_forecast_fast(ys)
    pred = np.full(h, lvl)
    if fac is not None:
        pred = reseason(pred, fac, len(y), m)
    return pred


def holt_damped(y, h, m=1, damp=0.9):
    """Damped Holt with multiplicative seasonality, grid over (alpha, beta, phi)."""
    ys, fac = deseason(y, m)
    n = len(ys)
    if n < 4:
        return naive2(y, h, m)
    best = (np.inf, None)
    for phi in (0.85, 0.95, 0.99):
        for a in (0.1, 0.3, 0.5, 0.7, 0.9):
            for b in (0.0, 0.05, 0.15, 0.3):
                lvl, tr = ys[0], ys[1] - ys[0]
                sse = 0.0
                for t in range(1, n):
                    f = lvl + phi * tr
                    e = ys[t] - f
                    sse += e * e
                    new_lvl = lvl + phi * tr + a * e
                    tr = phi * tr + a * b * e
                    lvl = new_lvl
                if sse < best[0]:
                    best = (sse, (lvl, tr, phi))
    lvl, tr, phi = best[1]
    pred = lvl + tr * phi * (1 - np.power(phi, np.arange(1, h + 1))) / (1 - phi)
    if fac is not None:
        pred = reseason(pred, fac, n, m)
    return pred


def ses_damped_pred(y, h, m=1, alpha=0.5, phi=0.9):
    ys, fac = deseason(y, m)
    a, lvl = ses_forecast_fast(ys)
    # damped drift from recent mean slope
    n = len(ys)
    if n >= 4:
        sl = (ys[-1] - ys[-max(4, n // 4)]) / (max(4, n // 4) - 1)
    else:
        sl = 0.0
    damp = np.array([phi ** (i + 1) for i in range(h)])
    pred = lvl + sl * np.cumsum(damp)
    if fac is not None:
        pred = reseason(pred, fac, n, m)
    return pred

MODELS = {
    'naive': naive,
    'drift': drift,
    'snaive': snaive,
    'naive2': naive2,
    'theta': theta,
    'ses': ses_pred,
    'holt_damped': holt_damped,
    'ses_damped': ses_damped_pred,
}


def theilsen_drift(y, h, m=1, shrink=0.7):
    ys, fac = deseason(y, m)
    n = len(ys)
    if n < 5:
        pred = np.full(h, ys[-1])
    else:
        slopes = []
        for i in range(n):
            for j in range(i + 1, n):
                slopes.append((ys[j] - ys[i]) / (j - i))
        b1 = np.median(slopes) * shrink
        b0 = ys[-1] - b1 * (n - 1)
        pred = b0 + b1 * np.arange(n, n + h)
    if fac is not None:
        pred = reseason(pred, fac, n, m)
    return np.maximum(pred, 0)


def theta_shrunk(y, h, m=1, shrink=0.9):
    ys, fac = deseason(y, m)
    n = len(ys)
    t = np.arange(1, n + 1, dtype=float)
    if n < 4 or np.ptp(ys) == 0:
        pred = np.full(h, ys[-1])
    else:
        b1, b0 = np.polyfit(t, ys, 1)
        b1 = b1 * shrink
        b0 = ys[-1] - b1 * n
        theta2 = 2 * ys - (b0 + b1 * t)
        a, lvl = ses_forecast_fast(theta2)
        tf = np.arange(n + 1, n + h + 1, dtype=float)
        pred = 0.5 * lvl + 0.5 * (b0 + b1 * tf)
    if fac is not None:
        pred = reseason(pred, fac, n, m)
    return np.maximum(pred, 0)
