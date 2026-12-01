import json, os, numpy as np
from numba import njit, prange

CAP = 1000  # max history used by statistical methods

def load(input_dir):
    recs = []
    with open(os.path.join(input_dir, 'train.jsonl')) as f:
        for line in f:
            d = json.loads(line)
            d['y'] = np.asarray(d['y'], dtype=np.float64)
            recs.append(d)
    with open(os.path.join(input_dir, 'task.json')) as f:
        task = json.load(f)
    return recs, task

def flatten(ys):
    lens = np.array([len(y) for y in ys], dtype=np.int64)
    off = np.zeros(len(ys) + 1, dtype=np.int64)
    off[1:] = np.cumsum(lens)
    flat = np.concatenate(ys) if len(ys) else np.zeros(0)
    return flat, off

@njit(cache=True)
def seas_idx(y, m):
    n = len(y)
    si = np.ones(m)
    if m <= 1 or n < 3 * m:
        return si
    mu = y.mean()
    c0 = ((y - mu) ** 2).sum()
    if c0 <= 0:
        return si
    s = 0.0
    for k in range(1, m):
        r = ((y[k:] - mu) * (y[:n - k] - mu)).sum() / c0
        s += r * r
    rm = ((y[m:] - mu) * (y[:n - m] - mu)).sum() / c0
    limit = 1.645 * np.sqrt((1 + 2 * s) / n)
    if abs(rm) <= limit:
        return si
    half = m // 2
    sums = np.zeros(m); cnt = np.zeros(m)
    for t in range(half, n - half):
        if m % 2 == 0:
            tr = 0.5 * y[t - half] + 0.5 * y[t + half]
            for j in range(t - half + 1, t + half):
                tr += y[j]
            tr /= m
        else:
            tr = 0.0
            for j in range(t - half, t + half + 1):
                tr += y[j]
            tr /= m
        if tr > 0:
            sums[t % m] += y[t] / tr
            cnt[t % m] += 1
    for j in range(m):
        if cnt[j] == 0:
            return np.ones(m)
        si[j] = sums[j] / cnt[j]
    mean = si.mean()
    if not (mean > 0):
        return np.ones(m)
    si = si / mean
    for j in range(m):
        if not (si[j] > 1e-3):
            return np.ones(m)
    return si

@njit(cache=True)
def ses_fit(y, a):
    l = y[0]; sse = 0.0
    for t in range(1, len(y)):
        e = y[t] - l
        sse += e * e
        l += a * e
    return sse, l

@njit(cache=True)
def ses_opt(y):
    best = 1e300; ba = 0.5
    for i in range(1, 21):
        a = i / 20.0
        s, _ = ses_fit(y, a)
        if s < best:
            best = s; ba = a
    step = 0.025
    for it in range(6):
        for a in (ba - step, ba + step):
            if a > 0.005 and a <= 1.0:
                s, _ = ses_fit(y, a)
                if s < best:
                    best = s; ba = a
        step /= 2
    _, l = ses_fit(y, ba)
    return l, ba

@njit(cache=True)
def holt_fit(y, a, b, phi):
    l = y[0]; tr = y[1] - y[0]; sse = 0.0
    for t in range(1, len(y)):
        f = l + phi * tr
        e = y[t] - f
        sse += e * e
        l = f + a * e
        tr = phi * tr + a * b * e
    return sse, l, tr

@njit(cache=True)
def holt_opt(y, damped):
    best = 1e300; ba = 0.5; bb = 0.1; bp = 1.0
    if damped:
        phis = np.array([0.8, 0.86, 0.92, 0.96, 0.98])
    else:
        phis = np.array([1.0])
    for p in phis:
        for i in range(1, 11):
            a = i / 10.0
            for j in range(0, 8):
                b = (j / 7.0) ** 2 * 0.99 + 0.001
                s, _, _ = holt_fit(y, a, b, p)
                if s < best:
                    best = s; ba = a; bb = b; bp = p
    sa = 0.05; sb = 0.05; sp = 0.02
    for it in range(6):
        for d in (-1.0, 1.0):
            a = ba + d * sa
            if a > 0.005 and a <= 1.0:
                s, _, _ = holt_fit(y, a, bb, bp)
                if s < best:
                    best = s; ba = a
            b = bb + d * sb
            if b > 0.0005 and b <= 1.0:
                s, _, _ = holt_fit(y, ba, b, bp)
                if s < best:
                    best = s; bb = b
            if damped:
                p = bp + d * sp
                if p >= 0.8 and p <= 0.98:
                    s, _, _ = holt_fit(y, ba, bb, p)
                    if s < best:
                        best = s; bp = p
        sa /= 2; sb /= 2; sp /= 2
    _, l, tr = holt_fit(y, ba, bb, bp)
    return l, tr, bp

NM = 6  # naive2, ses, holt, damped, theta, naive(seasonal naive)

@njit(parallel=True, cache=True)
def stat_forecasts(flat, off, m, h):
    """returns array [NM, nseries, h]"""
    ns = len(off) - 1
    out = np.zeros((NM, ns, h))
    for i in prange(ns):
        s0 = off[i]; s1 = off[i + 1]
        if s1 - s0 > CAP:
            s0 = s1 - CAP
            if m > 1:
                s0 += (s1 - s0) % m  # keep phase simple
        y = flat[s0:s1].copy()
        n = len(y)
        if n == 0:
            continue
        if n < 3:
            for k in range(h):
                for q in range(NM):
                    out[q, i, k] = y[n - 1]
            continue
        si = seas_idx(y, m)
        d = np.empty(n)
        for t in range(n):
            d[t] = y[t] / si[t % m]
        sif = np.empty(h)
        for k in range(h):
            sif[k] = si[(n + k) % m]
        # naive2
        for k in range(h):
            out[0, i, k] = d[n - 1] * sif[k]
        # ses
        l, a = ses_opt(d)
        for k in range(h):
            out[1, i, k] = l * sif[k]
        # holt
        l, tr, p = holt_opt(d, False)
        for k in range(h):
            out[2, i, k] = (l + (k + 1) * tr) * sif[k]
        # damped
        l, tr, p = holt_opt(d, True)
        acc = 0.0; pp = 1.0
        for k in range(h):
            pp *= p
            acc += pp
            out[3, i, k] = (l + acc * tr) * sif[k]
        # theta (M4 benchmark style)
        xm = (n - 1) / 2.0; ym = d.mean()
        sxy = 0.0; sxx = 0.0
        for t in range(n):
            sxy += (t - xm) * (d[t] - ym); sxx += (t - xm) ** 2
        slope = sxy / sxx; inter = ym - slope * xm
        th2 = np.empty(n)
        for t in range(n):
            th2[t] = 2 * d[t] - (inter + slope * t)
        l2, a2 = ses_opt(th2)
        for k in range(h):
            out[4, i, k] = 0.5 * (inter + slope * (n + k) + l2) * sif[k]
        # seasonal naive
        for k in range(h):
            if m > 1 and n >= m:
                out[5, i, k] = y[n - m + (k % m)]
            else:
                out[5, i, k] = y[n - 1]
    return out

@njit(parallel=True, cache=True)
def mase_scale(flat, off, m):
    ns = len(off) - 1
    out = np.zeros(ns)
    for i in prange(ns):
        y = flat[off[i]:off[i + 1]]
        n = len(y)
        mm = m
        if n <= mm:
            mm = 1
        s = 0.0
        for t in range(mm, n):
            s += abs(y[t] - y[t - mm])
        if n > mm:
            out[i] = s / (n - mm)
    return out

def smape_rows(y, p):
    den = np.abs(y) + np.abs(p)
    num = 200 * np.abs(y - p)
    r = np.where(den > 0, num / np.where(den > 0, den, 1), 0.0)
    return r.mean(axis=1)

def mase_rows(y, p, scale):
    return np.abs(y - p).mean(axis=1) / scale
