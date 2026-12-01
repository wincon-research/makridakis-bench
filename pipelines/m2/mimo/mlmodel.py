"""Global (cross-series) ML forecasting: features, training-sample building, inference."""
import json
import numpy as np

from fcstlib import candidate_forecasts, METHODS

CHEAP = ["naive", "snaive", "drift", "logdrift", "seasmean", "theta", "medcycle"]
CHEAP_METHODS = {m: METHODS[m] for m in CHEAP}


def _safe(y):
    return np.maximum(np.asarray(y, float), 1e-8)


def cheap_growth_matrix(y, t, s, h):
    """(h, len(CHEAP)) log(pred_k / y[t]) for cheap methods fit on y[:t+1]."""
    yw = y[:t + 1]
    yt = max(y[t], 1e-8)
    cands = candidate_forecasts(yw, h, s, methods=CHEAP_METHODS)
    M = np.zeros((h, len(CHEAP)))
    for j, m in enumerate(CHEAP):
        fc = np.maximum(cands[m], 1e-8)
        M[:, j] = np.log(fc / yt)
    return M


def build_features(y, z, t, k, s, n, h, cg):
    def zj(j):
        return z[max(t - j, 0)]
    f = []
    f += [k / float(h), (k - 1) / 12.0]
    pos = ((t + k) % s) / float(s) if s else 0.0
    f += [pos, np.sin(2 * np.pi * pos), np.cos(2 * np.pi * pos)]
    for j in [1, 2, 3, 6, 12, s, 2 * s]:
        f.append(z[t] - zj(j))
    for w in [3, 6, 12]:
        lo = max(t - w + 1, 0)
        f.append(z[t] - z[lo:t + 1].mean())
    for w in [6, 12]:
        lo = max(t - w + 1, 0)
        f.append(float(np.std(z[lo:t + 1])))
    f.append((z[t] - zj(5)) / 5.0)
    f.append((z[t] - zj(11)) / 11.0)
    if s and n >= 2 * s:
        idx = np.arange(n) % s
        prof = np.array([z[idx == j].mean() for j in range(s)])
        seas_res = z - prof[idx]
        f.append(float(np.std(prof) / (np.std(z) + 1e-8)))
        f.append(float(np.std(seas_res[-2 * s:]) / (np.std(z) + 1e-8)))
    else:
        f += [0.0, 0.0]
    f += list(cg[k - 1])
    f += [np.log(n), 1.0 if s == 4 else 0.0, np.log(max(y[t], 1e-8))]
    return f


def iter_origins(rows, cut_dist=None):
    """Yield per-origin payloads: (row, t, max_k)."""
    for r in rows:
        y = _safe(r["y"])
        s, h, n = r["season"], r["horizon"], len(y)
        max_target = n - 1 if cut_dist is None else n - cut_dist * h - 1
        t_min = min(2 * s + 6, max(n - 4, 8))
        t_max = min(n - 1, max_target - 1)
        for t in range(t_min, t_max + 1):
            max_k = min(h, max_target - t)
            if max_k >= 1:
                yield r, t, max_k


def build_dataset(rows, cut_dist=None):
    X, G, META = [], [], []
    cache = {}
    for r, t, max_k in iter_origins(rows, cut_dist):
        sid = r["series_id"]
        key = (sid, t)
        y = _safe(r["y"])
        z = np.log(y)
        s, h, n = r["season"], r["horizon"], len(y)
        cg = cheap_growth_matrix(y, t, s, max_k)
        for k in range(1, max_k + 1):
            X.append(build_features(y, z, t, k, s, n, h, cg))
            G.append(z[t + k] - z[t])
            META.append((sid, t, k))
    return np.asarray(X, float), np.asarray(G, float), META


def predict_block(rows, predict_fn):
    out = {}
    for r in rows:
        y = _safe(r["y"])
        z = np.log(y)
        s, h, n = r["season"], r["horizon"], len(y)
        t = n - 1
        cg = cheap_growth_matrix(y, t, s, h)
        X = np.asarray([build_features(y, z, t, k, s, n, h, cg) for k in range(1, h + 1)], float)
        g = predict_fn(X)
        out[r["series_id"]] = y[t] * np.exp(np.asarray(g, float))
    return out
