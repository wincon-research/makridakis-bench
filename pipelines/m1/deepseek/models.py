"""Candidate forecast library (numpy only) + feature helpers."""
import numpy as np
EPS = 1e-9

def _safe(v, y, h):
    v = np.asarray(v, float).ravel()
    if v.shape[0] != h:
        v = np.resize(v, h)
    bad = ~np.isfinite(v) | (v <= EPS)
    if bad.any():
        v = np.where(bad, max(float(y[-1]), EPS), v)
    return v

def f_naive(y, h, s):
    return np.repeat(y[-1], h)

def f_mean(y, h, s, k=3):
    k = int(min(k, len(y)))
    return np.repeat(np.mean(y[-k:]), h)

def f_med(y, h, s, k=5):
    k = int(min(k, len(y)))
    return np.repeat(np.median(y[-k:]), h)

def f_theta(y, h, s):
    n = len(y); best = 0.3; bestsse = None
    for alpha in (0.05, 0.1, 0.2, 0.3, 0.5, 0.7):
        lvl = y[0]; sse = 0.0
        for v in y[1:]:
            sse += (v - lvl) ** 2
            lvl = alpha * v + (1 - alpha) * lvl
        if bestsse is None or sse < bestsse:
            bestsse = sse; best = alpha
    lvl = y[0]
    for v in y[1:]:
        lvl = best * v + (1 - best) * lvl
    k = max(2, n // 2); k = min(k, n)
    b = np.polyfit(np.arange(k), y[-k:], 1)[0]
    return lvl + 0.5 * b * np.arange(1, h + 1)

def f_snaive_adj(y, h, s):
    n = len(y)
    if s > 1 and n >= s:
        pat = y[-s:]
        base = pat[[i % s for i in range(h)]]
        if n >= 2 * s:
            r = np.mean(pat) / max(np.mean(y[-2 * s:-s]), EPS)
            base = base * (r ** 0.5)
        return base
    return np.repeat(y[-1], h)

def f_seasphase(y, h, s, nseas=2):
    """seasonal profile: average same-phase values over last nseas seasons, level-adjusted."""
    n = len(y)
    if s <= 1 or n < s:
        return np.repeat(y[-1], h)
    nseas = int(min(nseas, n // s))
    ph = []
    for p in range(s):
        vals = [y[n - s * (j + 1) + p] for j in range(nseas) if n - s * (j + 1) + p >= 0]
        ph.append(np.mean(vals) if vals else y[-1])
    ph = np.array(ph)
    lvl_now = np.mean(y[-s:])
    lvl_old = np.mean(ph)
    base = ph[[i % s for i in range(h)]] * (lvl_now / max(lvl_old, EPS)) ** 0.5
    return base

def f_damped_loglin(y, h, s, win, phi):
    n = len(y); win = int(min(win, n))
    if win < 3:
        return np.repeat(y[-1], h)
    yy = np.log(np.maximum(y[-win:], EPS)); x = np.arange(win)
    b, a = np.polyfit(x, yy, 1)
    cum = np.cumsum([phi ** (j + 1) for j in range(h)])
    return np.exp(a + b * cum)

def f_harmonic(y, h, s, win):
    n = len(y); win = int(min(win, n))
    if win < 5:
        return np.repeat(y[-1], h)
    yy = np.log(np.maximum(y[-win:], EPS)); t = np.arange(win)
    K = 1 if s <= 1 else min(3, s // 2)
    def design(tt):
        cols = [np.ones(len(tt)), tt / float(win)]
        if s > 1:
            for k in range(1, K + 1):
                cols += [np.sin(2 * np.pi * k * tt / s), np.cos(2 * np.pi * k * tt / s)]
        return np.column_stack(cols)
    try:
        beta, *_ = np.linalg.lstsq(design(t), yy, rcond=None)
        return np.exp(design(np.arange(win, win + h)) @ beta)
    except Exception:
        return np.repeat(y[-1], h)

def f_ets_ma(y, h, s):
    """Holt-Winters style multiplicative on log scale with fixed smoothing, damped trend."""
    n = len(y)
    ly = np.log(np.maximum(y, EPS))
    a, b, g = 0.3, 0.05, 0.2
    if s > 1 and n >= 2 * s:
        lvl = np.mean(ly[:s]); seas = ly[:s] - lvl
        trend = 0.0
        for t in range(s, n):
            pred = lvl + trend + seas[t % s]
            e = ly[t] - pred
            lvl = lvl + trend + a * e
            trend = trend + a * b * e
            seas[t % s] = seas[t % s] + g * e
        out = []
        for i in range(1, h + 1):
            out.append(lvl + trend * 0.9 * (1 - 0.9 ** i) / 0.1 + seas[(n + i - 1) % s])
        return np.exp(np.array(out))
    lvl = ly[0]; trend = 0.0
    for t in range(1, n):
        pred = lvl + trend
        e = ly[t] - pred
        lvl = lvl + trend + a * e
        trend = trend + a * b * e
    out = [lvl + trend * 0.9 * (1 - 0.9 ** i) / 0.1 for i in range(1, h + 1)]
    return np.exp(np.array(out))

CANDS = [
    ('naive',      lambda y, h, s: f_naive(y, h, s)),
    ('snaive_adj', f_snaive_adj),
    ('seasph2',    lambda y, h, s: f_seasphase(y, h, s, 2)),
    ('seasph3',    lambda y, h, s: f_seasphase(y, h, s, 3)),
    ('mean3',      lambda y, h, s: f_mean(y, h, s, 3)),
    ('med5',       lambda y, h, s: f_med(y, h, s, 5)),
    ('theta',      f_theta),
    ('dl3_08',     lambda y, h, s: f_damped_loglin(y, h, s, 3 * max(s, 1), 0.8)),
    ('harm6',      lambda y, h, s: f_harmonic(y, h, s, 6 * max(s, 1))),
    ('ets',        f_ets_ma),
]
CNAMES = [c[0] for c in CANDS]

def all_cands(y, h, s):
    out = []
    y = np.asarray(y, float)
    for name, fn in CANDS:
        try:
            v = fn(y, h, s)
        except Exception:
            v = np.repeat(y[-1], h)
        out.append(_safe(v, y, h))
    return np.column_stack(out)   # shape (h, ncand)

def cand_logratio(y, h, s):
    """log(cand/y_t) matrix, shape (h, ncand); NaN-free."""
    P = all_cands(y, h, s)
    base = np.log(max(float(y[-1]), EPS))
    return np.log(np.maximum(P, EPS)) - base

def blend(P, w):
    P = np.maximum(P, EPS)
    w = np.asarray(w, float); w = np.maximum(w, 0); w = w / (w.sum() + 1e-12)
    return np.exp(np.log(P) @ w)
