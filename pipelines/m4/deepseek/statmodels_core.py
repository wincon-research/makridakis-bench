import numpy as np
from numba import njit

@njit(cache=True, inline='always')
def _ses(x, n, alpha):
    lvl = x[0]
    sse = 0.0
    for t in range(n):
        e = x[t] - lvl
        sse += e * e
        lvl += alpha * e
    return lvl, sse

@njit(cache=True, inline='always')
def _best_ses(x, n, alphas):
    best = alphas[0]; bsse = 1e300; blvl = x[0]
    for a in range(alphas.shape[0]):
        lvl, sse = _ses(x, n, alphas[a])
        if sse < bsse:
            bsse = sse; best = alphas[a]; blvl = lvl
    return best, blvl, bsse

@njit(cache=True)
def _ols(x, n):
    mt = (n - 1) / 2.0
    my = 0.0
    for t in range(n):
        my += x[t]
    my /= n
    num = 0.0; den = 0.0
    for t in range(n):
        dt = t - mt
        num += dt * (x[t] - my)
        den += dt * dt
    b = num / den if den > 0 else 0.0
    a = my - b * mt
    return a, b, my

@njit(cache=True)
def _theta_forecast(x, n, h, alphas, out, th):
    a, b, my = _ols(x, n)
    for t in range(n):
        th[t] = 2.0 * x[t] - (a + b * t)
    alpha, lvl, _ = _best_ses(th, n, alphas)
    for k in range(h):
        out[k] = 0.5 * (a + b * (n + k)) + 0.5 * lvl

@njit(cache=True)
def _ses_forecast(x, n, h, alphas, out):
    alpha, lvl, _ = _best_ses(x, n, alphas)
    for k in range(h):
        out[k] = lvl

@njit(cache=True)
def _rw_drift(x, n, h, out):
    slope = (x[n-1] - x[0]) / (n - 1) if n > 1 else 0.0
    for k in range(h):
        out[k] = x[n-1] + slope * (k + 1)

@njit(cache=True)
def _holt_damped(x, n, h, alphas, betas, phis, out):
    bsse = 1e300; balpha = 0.3; bbeta = 0.05; bphi = 0.98; blvl = x[0]; btr = 0.0
    for ai in range(alphas.shape[0]):
        alpha = alphas[ai]
        for bi in range(betas.shape[0]):
            beta = betas[bi]
            for pi in range(phis.shape[0]):
                phi = phis[pi]
                lvl = x[0]; tr = x[1] - x[0] if n > 1 else 0.0
                sse = 0.0
                for t in range(n):
                    f = lvl + phi * tr
                    e = x[t] - f
                    sse += e * e
                    nlvl = lvl + phi * tr + alpha * e
                    ntr = phi * tr + alpha * beta * e
                    lvl = nlvl; tr = ntr
                if sse < bsse:
                    bsse = sse; balpha = alpha; bbeta = beta; bphi = phi; blvl = lvl; btr = tr
    phi = bphi; tr = btr; lvl = blvl
    for k in range(h):
        tr = phi * tr
        lvl = lvl + tr
        out[k] = lvl

@njit(cache=True)
def _seasonal_indices(x, n, s, mult, si):
    cnt = np.zeros(s)
    acc = np.zeros(s)
    half = s // 2
    for t in range(n):
        lo = t - half
        hi = t + half
        if lo >= 0 and hi < n:
            tw = 0.0
            if s % 2 == 0:
                tw = 0.5 * x[t - half] + 0.5 * x[t + half]
                for j in range(t - half + 1, t + half):
                    tw += x[j]
                tw /= s
            else:
                for j in range(lo, hi + 1):
                    tw += x[j]
                tw /= s
            pos = t % s
            if tw != 0.0:
                if mult:
                    acc[pos] += x[t] / tw
                else:
                    acc[pos] += x[t] - tw
                cnt[pos] += 1
    for j in range(s):
        if cnt[j] > 0:
            si[j] = acc[j] / cnt[j]
        else:
            si[j] = 1.0 if mult else 0.0
    tot = 0.0
    for j in range(s):
        tot += si[j]
    tot /= s
    if mult:
        if tot <= 0:
            for j in range(s):
                si[j] = 1.0
        else:
            for j in range(s):
                si[j] = si[j] / tot
    else:
        for j in range(s):
            si[j] -= tot

@njit(cache=True)
def _deseasonalize(x, n, s, mult, tmp, si):
    for t in range(n):
        pos = t % s
        if mult:
            v = si[pos]
            tmp[t] = x[t] / v if v > 1e-8 else x[t]
        else:
            tmp[t] = x[t] - si[pos]

@njit(cache=True)
def _is_mult(x, n):
    mn = x[0]
    for t in range(n):
        if x[t] < mn: mn = x[t]
    return mn > 0.0

@njit(cache=True)
def _theta_seasonal(x, n, h, s, alphas, out, tmp, si, th):
    mult = _is_mult(x, n)
    _seasonal_indices(x, n, s, mult, si)
    _deseasonalize(x, n, s, mult, tmp, si)
    _theta_forecast(tmp, n, h, alphas, out, th)
    for k in range(h):
        pos = (n + k) % s
        if mult:
            out[k] = out[k] * si[pos]
        else:
            out[k] = out[k] + si[pos]

@njit(cache=True)
def _ses_seasonal(x, n, h, s, alphas, out, tmp, si):
    mult = _is_mult(x, n)
    _seasonal_indices(x, n, s, mult, si)
    _deseasonalize(x, n, s, mult, tmp, si)
    alpha, lvl, _ = _best_ses(tmp, n, alphas)
    for k in range(h):
        pos = (n + k) % s
        if mult:
            out[k] = lvl * si[pos]
        else:
            out[k] = lvl + si[pos]

@njit(cache=True)
def _holt_seasonal(x, n, h, s, alphas, betas, phis, out, tmp, si):
    mult = _is_mult(x, n)
    _seasonal_indices(x, n, s, mult, si)
    _deseasonalize(x, n, s, mult, tmp, si)
    _holt_damped(tmp, n, h, alphas, betas, phis, out)
    for k in range(h):
        pos = (n + k) % s
        if mult:
            out[k] = out[k] * si[pos]
        else:
            out[k] = out[k] + si[pos]

@njit(cache=True)
def _snaive(x, n, h, s, out):
    for k in range(h):
        idx = n - s + (k % s)
        if idx < 0: idx = n - 1
        out[k] = x[idx]

@njit(cache=True, inline='always')
def _median3(a, b, c):
    if (a <= b and b <= c) or (c <= b and b <= a):
        return b
    if (b <= a and a <= c) or (c <= a and a <= b):
        return a
    return c

@njit(cache=True)
def forecast_all(values, offs, h_arr, s_arr, method, alphas, betas, phis):
    ns = h_arr.shape[0]
    maxn = 1
    for i in range(ns):
        ln = offs[i + 1] - offs[i]
        if ln > maxn: maxn = ln
    maxh = 1
    for i in range(ns):
        if h_arr[i] > maxh: maxh = h_arr[i]
    total = 0
    for i in range(ns):
        total += h_arr[i]
    preds = np.empty(total)
    p_off = np.empty(ns + 1, dtype=np.int64)
    p_off[0] = 0
    for i in range(ns):
        p_off[i + 1] = p_off[i] + h_arr[i]
    tmpbuf = np.empty(maxn)
    thbuf = np.empty(maxn)
    sibuf = np.empty(int(np.max(s_arr)) + 1)
    buf = np.empty(maxh)
    buf2 = np.empty(maxh)
    buf3 = np.empty(maxh)
    for i in range(ns):
        lo = offs[i]; hi = offs[i + 1]; n = hi - lo
        x = values[lo:hi]
        h = h_arr[i]; s = s_arr[i]
        o = preds[p_off[i]:p_off[i + 1]]
        m = method
        seas = (s > 1) and (n > 2 * s + 2)
        if m == 0:
            _snaive(x, n, h, s, o)
        elif m == 1:
            _ses_forecast(x, n, h, alphas, o)
        elif m == 2:
            _theta_forecast(x, n, h, alphas, o, thbuf[:n])
        elif m == 3:
            if seas:
                _theta_seasonal(x, n, h, s, alphas, o, tmpbuf[:n], sibuf[:s], thbuf[:n])
            else:
                _theta_forecast(x, n, h, alphas, o, thbuf[:n])
        elif m == 4:
            _holt_damped(x, n, h, alphas, betas, phis, o)
        elif m == 5:
            _rw_drift(x, n, h, o)
        elif m == 6:
            if seas:
                _holt_seasonal(x, n, h, s, alphas, betas, phis, o, tmpbuf[:n], sibuf[:s])
            else:
                _holt_damped(x, n, h, alphas, betas, phis, o)
        elif m == 7:
            if seas:
                _ses_seasonal(x, n, h, s, alphas, o, tmpbuf[:n], sibuf[:s])
            else:
                _ses_forecast(x, n, h, alphas, o)
        elif m == 8:
            # 0.6 seasonal holt + 0.4 snaive
            _snaive(x, n, h, s, buf[:h])
            if seas:
                _holt_seasonal(x, n, h, s, alphas, betas, phis, buf2[:h], tmpbuf[:n], sibuf[:s])
            else:
                _holt_damped(x, n, h, alphas, betas, phis, buf2[:h])
            for k in range(h):
                o[k] = 0.6 * buf2[k] + 0.4 * buf[k]
        elif m == 9:
            # 0.75 seasonal holt + 0.25 snaive
            _snaive(x, n, h, s, buf[:h])
            if seas:
                _holt_seasonal(x, n, h, s, alphas, betas, phis, buf2[:h], tmpbuf[:n], sibuf[:s])
            else:
                _holt_damped(x, n, h, alphas, betas, phis, buf2[:h])
            for k in range(h):
                o[k] = 0.75 * buf2[k] + 0.25 * buf[k]
        elif m == 10:
            # median of snaive, seasonal holt, ses seasonal
            _snaive(x, n, h, s, buf[:h])
            if seas:
                _holt_seasonal(x, n, h, s, alphas, betas, phis, buf2[:h], tmpbuf[:n], sibuf[:s])
                _ses_seasonal(x, n, h, s, alphas, buf3[:h], tmpbuf[:n], sibuf[:s])
            else:
                _holt_damped(x, n, h, alphas, betas, phis, buf2[:h])
                _ses_forecast(x, n, h, alphas, buf3[:h])
            for k in range(h):
                o[k] = _median3(buf[k], buf2[k], buf3[k])
        elif m == 11:
            # 0.5 seasonal holt + 0.5 theta seasonal
            if seas:
                _holt_seasonal(x, n, h, s, alphas, betas, phis, buf2[:h], tmpbuf[:n], sibuf[:s])
                _theta_seasonal(x, n, h, s, alphas, buf3[:h], tmpbuf[:n], sibuf[:s], thbuf[:n])
            else:
                _holt_damped(x, n, h, alphas, betas, phis, buf2[:h])
                _theta_forecast(x, n, h, alphas, buf3[:h], thbuf[:n])
            for k in range(h):
                o[k] = 0.5 * buf2[k] + 0.5 * buf3[k]
        elif m == 12:
            # median of snaive, holt_seas, theta_seas
            _snaive(x, n, h, s, buf[:h])
            if seas:
                _holt_seasonal(x, n, h, s, alphas, betas, phis, buf2[:h], tmpbuf[:n], sibuf[:s])
                _theta_seasonal(x, n, h, s, alphas, buf3[:h], tmpbuf[:n], sibuf[:s], thbuf[:n])
            else:
                _holt_damped(x, n, h, alphas, betas, phis, buf2[:h])
                _theta_forecast(x, n, h, alphas, buf3[:h], thbuf[:n])
            for k in range(h):
                o[k] = _median3(buf[k], buf2[k], buf3[k])
    return preds, p_off
