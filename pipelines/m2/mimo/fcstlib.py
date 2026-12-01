"""Forecasting candidate library: statistical, tabular and neural helpers."""
import json
import math
import warnings
import numpy as np

warnings.filterwarnings("ignore")
EPS = 1e-8


def load_series(path):
    rows = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            y = np.asarray(r["y"], dtype=float)
            season = int(r.get("season_length") or (4 if r.get("frequency", "").upper().startswith("Q") else 12))
            h = int(r.get("horizon") or 14)
            rows.append({"series_id": r.get("series_id", "S%06d" % len(rows)), "y": y, "horizon": h, "season": season,
                         "frequency": r.get("frequency", "MONTHLY")})
    return rows


def mape(y, p):
    y = np.asarray(y, float); p = np.asarray(p, float)
    m = y != 0
    if not m.any():
        return 0.0
    return float(np.mean(np.abs(y[m] - p[m]) / np.abs(y[m])))


def smape(y, p):
    y = np.asarray(y, float); p = np.asarray(p, float)
    d = np.abs(y) + np.abs(p)
    v = np.where(d == 0, 0.0, 200.0 * np.abs(y - p) / np.maximum(d, EPS))
    return float(np.mean(v))


def _finite(arr, y):
    a = np.asarray(arr, float)
    if not np.all(np.isfinite(a)):
        a = np.nan_to_num(a, nan=float(y[-1]), posinf=float(y[-1]), neginf=float(y[-1]))
    return a


def m_naive(y, h, s):
    return np.full(h, y[-1])


def m_snaive(y, h, s):
    if s <= 0 or len(y) < s:
        return np.full(h, y[-1])
    tail = y[-s:]
    return np.array([tail[i % s] for i in range(h)])


def m_drift(y, h, s):
    n = len(y)
    if n < 2:
        return np.full(h, y[-1])
    slope = (y[-1] - y[0]) / (n - 1)
    return y[-1] + slope * np.arange(1, h + 1)


def m_logdrift(y, h, s):
    n = len(y)
    if n < 2:
        return np.full(h, y[-1])
    lo = np.log(np.maximum(y, EPS))
    slope = (lo[-1] - lo[0]) / (n - 1)
    return np.exp(lo[-1] + slope * np.arange(1, h + 1))


def m_seasmean(y, h, s, k=3):
    n = len(y)
    if s <= 0 or n < s + 1:
        return m_naive(y, h, s)
    k = min(k, n // s)
    k = max(k, 1)
    tail = y[-k * s:].reshape(k, s)
    prof = tail.mean(axis=0)
    return np.array([prof[i % s] for i in range(h)])


def m_seasmean_all(y, h, s):
    n = len(y)
    if s <= 0 or n < 2 * s:
        return m_seasmean(y, h, s)
    idx = np.arange(n) % s
    prof = np.array([y[idx == j].mean() for j in range(s)])
    return np.array([prof[i % s] for i in range(h)])


def _hw_fit(y, h, s, seasonal, damped=True):
    import warnings as _w
    with _w.catch_warnings():
        _w.simplefilter("ignore")
        return _hw_fit_impl(y, h, s, seasonal, damped)


def _hw_fit_impl(y, h, s, seasonal, damped=True):
    from statsmodels.tsa.holtwinters import ExponentialSmoothing
    n = len(y)
    use_season = bool(s) and n >= 2 * s + 1
    if seasonal == "mul" and np.all(y > 0):
        pass
    else:
        seasonal = "add" if use_season else None
    if not use_season:
        seasonal = None
    try:
        mod = ExponentialSmoothing(y, trend="add", damped_trend=damped, seasonal=seasonal,
                                   seasonal_periods=s if seasonal else None,
                                   initialization_method="estimated")
        res = mod.fit(optimized=True, remove_bias=False)
        fc = res.forecast(h)
        return _finite(fc, y)
    except Exception:
        return None


def m_hw_add(y, h, s):
    fc = _hw_fit(y, h, s, "add", True)
    return fc if fc is not None else m_seasmean(y, h, s)


def m_hw_mult(y, h, s):
    fc = _hw_fit(y, h, s, "mul", True)
    return fc if fc is not None else m_seasmean(y, h, s)


def m_hw_add_undamped(y, h, s):
    fc = _hw_fit(y, h, s, "add", False)
    return fc if fc is not None else m_seasmean(y, h, s)


def _ses(y, h, alpha):
    lvl = y[0]
    for v in y[1:]:
        lvl = alpha * v + (1 - alpha) * lvl
    return np.full(h, lvl)


def _ses_opt(y, h):
    best, ba = None, 0.3
    for a in np.linspace(0.03, 0.99, 33):
        lvl = y[0]
        err = 0.0
        for v in y[1:]:
            err += (v - lvl) ** 2
            lvl = a * v + (1 - a) * lvl
        if best is None or err < best:
            best, ba = err, a
    return _ses(y, h, ba)


def m_ses(y, h, s):
    return _ses_opt(y, h)


def _deseason(y, s):
    n = len(y)
    if s and n >= 2 * s:
        idx = np.arange(n) % s
        prof = np.array([y[idx == j].mean() for j in range(s)])
        level = prof.mean()
        return y - prof[idx] + level, prof - level
    return y.copy(), np.zeros(s if s else 1)


def m_theta(y, h, s):
    n = len(y)
    d, seas = _deseason(y, s)
    t = np.arange(n, dtype=float)
    tb = t.mean(); yb = d.mean()
    den = ((t - tb) ** 2).sum()
    slope = ((t - tb) * (d - yb)).sum() / den if den > 0 else 0.0
    intercept = yb - slope * tb
    ses_fc = _ses_opt(d, h)
    steps = np.arange(n, n + h, dtype=float)
    lin = intercept + slope * steps
    fc = 0.5 * ses_fc + 0.5 * lin
    if s and n >= 2 * s:
        fc = fc + np.array([seas[i % s] for i in range(h)])
    return _finite(fc, y)


def m_linls(y, h, s):
    n = len(y)
    t = np.arange(n, dtype=float)
    tb = t.mean(); yb = y.mean()
    den = ((t - tb) ** 2).sum()
    slope = ((t - tb) * (y - yb)).sum() / den if den > 0 else 0.0
    intercept = yb - slope * tb
    fc = intercept + slope * np.arange(n, n + h, dtype=float)
    if s and n >= 2 * s:
        idx = np.arange(n) % s
        resid = y - (intercept + slope * t)
        prof = np.array([resid[idx == j].mean() for j in range(s)])
        prof -= prof.mean()
        fc = fc + np.array([prof[i % s] for i in range(h)])
    return _finite(fc, y)


def m_loglinls(y, h, s):
    lo = np.log(np.maximum(y, EPS))
    fc = np.exp(m_linls(lo, h, s))
    return _finite(fc, y)


def m_holt(y, h, s):
    import warnings as _w
    from statsmodels.tsa.holtwinters import ExponentialSmoothing
    with _w.catch_warnings():
        _w.simplefilter("ignore")
        try:
            mod = ExponentialSmoothing(y, trend="add", damped_trend=True, initialization_method="estimated")
            return _finite(mod.fit(optimized=True).forecast(h), y)
        except Exception:
            return m_drift(y, h, s)


def m_ses_sm(y, h, s):
    import warnings as _w
    from statsmodels.tsa.holtwinters import SimpleExpSmoothing
    with _w.catch_warnings():
        _w.simplefilter("ignore")
        try:
            mod = SimpleExpSmoothing(y, initialization_method="estimated")
            return _finite(mod.fit(optimized=True).forecast(h), y)
        except Exception:
            return _ses_opt(y, h)


def m_arf(y, h, s):
    n = len(y)
    maxlag = min(n // 3, max(s, 4) + 2, 18)
    if maxlag < 2 or n < maxlag + 8:
        return m_seasmean(y, h, s)
    X, Y = [], []
    for t in range(maxlag, n):
        row = [1.0, t / n]
        row += [y[t - k] for k in range(1, maxlag + 1)]
        if s:
            row += [1.0 if (t % s) == j else 0.0 for j in range(1, s)]
        X.append(row); Y.append(y[t])
    X = np.asarray(X); Y = np.asarray(Y)
    lam = 1e-2 * np.trace(X.T @ X) / X.shape[1]
    A = X.T @ X + lam * np.eye(X.shape[1])
    try:
        beta = np.linalg.solve(A, X.T @ Y)
    except Exception:
        return m_seasmean(y, h, s)
    hist = list(y)
    out = []
    for i in range(h):
        t = n + i
        row = [1.0, t / n]
        row += [hist[-k] for k in range(1, maxlag + 1)]
        if s:
            row += [1.0 if (t % s) == j else 0.0 for j in range(1, s)]
        p = float(np.dot(beta, row))
        out.append(p); hist.append(p)
    return _finite(np.asarray(out), y)


def m_medcycle(y, h, s):
    n = len(y)
    if not s or n < 2 * s:
        return m_seasmean(y, h, s)
    idx = np.arange(n) % s
    prof = np.array([np.median(y[idx == j]) for j in range(s)])
    return np.array([prof[i % s] for i in range(h)])


def m_trimmean(y, h, s):
    n = len(y)
    if not s or n < 3 * s:
        return m_seasmean(y, h, s)
    idx = np.arange(n) % s
    prof = []
    for j in range(s):
        v = np.sort(y[idx == j])
        k = len(v) // 5
        prof.append(v[k: len(v) - k].mean() if len(v) - 2 * k > 0 else v.mean())
    prof = np.asarray(prof)
    return np.array([prof[i % s] for i in range(h)])


METHODS = {
    "naive": m_naive,
    "snaive": m_snaive,
    "drift": m_drift,
    "logdrift": m_logdrift,
    "seasmean": m_seasmean,
    "seasmean_all": m_seasmean_all,
    "medcycle": m_medcycle,
    "trimmean": m_trimmean,
    "ses": m_ses_sm,
    "holt": m_holt,
    "hw_add": m_hw_add,
    "hw_mult": m_hw_mult,
    "hw_add_u": m_hw_add_undamped,
    "theta": m_theta,
    "linls": m_linls,
    "loglinls": m_loglinls,
    "arf": m_arf,
}


def candidate_forecasts(y, h, s, methods=None):
    out = {}
    for name, fn in (methods or METHODS).items():
        try:
            fc = fn(y, h, s)
            fc = np.asarray(fc, float)
            if fc.shape[0] != h or not np.all(np.isfinite(fc)):
                raise ValueError("bad shape/finite")
            out[name] = fc
        except Exception:
            try:
                out[name] = m_seasmean(y, h, s)
            except Exception:
                out[name] = np.full(h, float(y[-1]))
    return out


def holdout_scores(y, s, methods=None, hv=None, min_fit=None):
    n = len(y)
    if hv is None:
        hv = max(2, min(15, n // 4))
    if min_fit is None:
        min_fit = 2 * (s if s else 1) + 4
    if n - hv < max(min_fit, 8):
        hv = max(1, n - max(min_fit, 8))
    if hv < 1:
        return {name: 1.0 for name in (methods or METHODS)}, 0
    ytr, yte = y[:n - hv], y[n - hv:]
    cands = candidate_forecasts(ytr, hv, s, methods)
    scores = {name: mape(yte, fc) for name, fc in cands.items()}
    return scores, hv


def combine(cands, weights):
    names = [n for n in weights if n in cands and weights[n] > 0]
    if not names:
        return list(cands.values())[0]
    w = np.array([weights[n] for n in names], float)
    w = w / w.sum()
    M = np.vstack([cands[n] for n in names])
    return w @ M


def optimize_weights(cand_list, y_list, base_names=None):
    from scipy.optimize import minimize
    if base_names is None:
        base_names = sorted(set().union(*[set(c.keys()) for c in cand_list]))
    mats = []
    for c, y in zip(cand_list, y_list):
        mats.append((np.vstack([c[n] for n in base_names]), np.asarray(y, float)))

    def loss(w):
        w = np.maximum(w, 0)
        s = w.sum()
        if s <= 0:
            return 1e6
        w = w / s
        tot = 0.0
        for M, y in mats:
            p = w @ M
            tot += mape(y, p)
        return tot / max(1, len(mats))

    w0 = np.full(len(base_names), 1.0 / len(base_names))
    best = (loss(w0), w0.copy())
    for keep in range(1, min(6, len(base_names)) + 1):
        order = np.argsort(-w0)
        mask = np.zeros(len(base_names)); mask[order[:keep]] = 1.0
        res = minimize(lambda w: loss(w * mask), w0 * mask, method="SLSQP",
                       bounds=[(0, 1)] * len(base_names),
                       constraints=[{"type": "eq", "fun": lambda w: w.sum() - 1}],
                       options={"maxiter": 200, "ftol": 1e-10})
        w = np.maximum(res.x, 0); w = w / max(w.sum(), EPS)
        l = loss(w)
        if l < best[0]:
            best = (l, w.copy())
    return {n: float(v) for n, v in zip(base_names, best[1]) if v > 1e-4}, best[0]


def _logy(y):
    return np.log(np.maximum(y, 1e-8))


def m_hw_logadd(y, h, s):
    fc = _hw_fit(_logy(y), h, s, "add", True)
    return np.exp(fc) if fc is not None else m_seasmean(y, h, s)


def m_hw_logadd_u(y, h, s):
    fc = _hw_fit(_logy(y), h, s, "add", False)
    return np.exp(fc) if fc is not None else m_seasmean(y, h, s)


def m_theta_log(y, h, s):
    return np.exp(m_theta(_logy(y), h, s))


def m_arf_log(y, h, s):
    return np.exp(m_arf(_logy(y), h, s))


def m_holt_log(y, h, s):
    return np.exp(m_holt(_logy(y), h, s))


def m_ses_log(y, h, s):
    return np.exp(m_ses_sm(_logy(y), h, s))


def m_multseas(y, h, s):
    """Multiplicative classical decomposition: level (SES) x seasonal ratio."""
    n = len(y)
    if not s or n < 2 * s or np.any(y <= 0):
        return m_seasmean(y, h, s)
    idx = np.arange(n) % s
    prof = np.array([y[idx == j].mean() for j in range(s)])
    base = prof.mean()
    if base <= 0:
        return m_seasmean(y, h, s)
    ratio = prof / base
    ds = y / ratio[idx]
    level = _ses_opt(ds, h)
    return _finite(level * np.array([ratio[i % s] for i in range(h)]), y)


def m_driftseason(y, h, s):
    """Drift on deseasonalized series + seasonal additive profile."""
    n = len(y)
    if not s or n < 2 * s:
        return m_drift(y, h, s)
    d, seas = _deseason(y, s)
    slope = (d[-1] - d[0]) / (n - 1)
    fc = d[-1] + slope * np.arange(1, h + 1) + np.array([seas[i % s] for i in range(h)])
    return _finite(fc, y)


def m_logdriftseason(y, h, s):
    lo = _logy(y)
    return np.exp(m_driftseason(lo, h, s))


METHODS.update({
    "hw_logadd": m_hw_logadd,
    "hw_logadd_u": m_hw_logadd_u,
    "theta_log": m_theta_log,
    "arf_log": m_arf_log,
    "holt_log": m_holt_log,
    "ses_log": m_ses_log,
    "multseas": m_multseas,
    "driftseason": m_driftseason,
    "logdriftseason": m_logdriftseason,
})
