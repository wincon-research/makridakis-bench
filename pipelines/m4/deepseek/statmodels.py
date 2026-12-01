import numpy as np
from numba import njit
from statmodels_core import (_ses, _best_ses, _ols, _theta_forecast, _ses_forecast,
                             _rw_drift, _holt_damped, _seasonal_indices, _deseasonalize,
                             _is_mult, _theta_seasonal, _ses_seasonal, _holt_seasonal,
                             _snaive, _median3)

@njit(cache=True)
def _hw_fit(x, n, s, alpha, beta, gamma, phi, mult, out, h, seas):
    lvl = 0.0
    for j in range(s):
        lvl += x[j]
    lvl /= s
    tr = 0.0
    if n >= 2 * s:
        m2 = 0.0
        for j in range(s, 2 * s):
            m2 += x[j]
        tr = (m2 / s - lvl) / s
    if mult:
        for j in range(s):
            seas[j] = x[j] / lvl if lvl != 0 else 1.0
    else:
        for j in range(s):
            seas[j] = x[j] - lvl
    sse = 0.0
    for t in range(n):
        pos = t % s
        base = lvl + phi * tr
        if mult:
            f = base * seas[pos]
        else:
            f = base + seas[pos]
        e = x[t] - f
        sse += e * e
        if mult:
            sv = seas[pos]
            if sv > -1e-8 and sv < 1e-8:
                sv = 1e-8
            nlvl = base + alpha * e / sv
            ntr = phi * tr + alpha * beta * e / sv
            nb = nlvl
            if nb > -1e-8 and nb < 1e-8:
                nb = 1e-8
            seas[pos] = sv + gamma * e / nb
        else:
            nlvl = base + alpha * e
            ntr = phi * tr + alpha * beta * e
            seas[pos] = seas[pos] + gamma * e
        lvl = nlvl
        tr = ntr
    tsum = tr
    for k in range(h):
        tsum = phi * tsum
        base = lvl + tsum
        pos = (n + k) % s
        if mult:
            out[k] = base * seas[pos]
        else:
            out[k] = base + seas[pos]
    return sse

@njit(cache=True)
def _hw_auto(x, n, h, s, alphas, betas, gammas, phis, out, buf, seas):
    best = 1e300
    mn = x[0]
    for t in range(n):
        if x[t] < mn:
            mn = x[t]
    for mm in range(2):
        mult = False
        if mm == 1:
            if mn <= 0.0:
                continue
            mult = True
        for ai in range(alphas.shape[0]):
            for bi in range(betas.shape[0]):
                for gi in range(gammas.shape[0]):
                    for pi in range(phis.shape[0]):
                        sse = _hw_fit(x, n, s, alphas[ai], betas[bi], gammas[gi], phis[pi],
                                      mult, buf, h, seas)
                        if sse < best:
                            best = sse
                            for k in range(h):
                                out[k] = buf[k]

@njit(cache=True)
def forecast_all(values, offs, h_arr, s_arr, method, alphas, betas, phis, gammas, hualphas, hphis):
    ns = h_arr.shape[0]
    maxn = 1
    for i in range(ns):
        ln = offs[i + 1] - offs[i]
        if ln > maxn:
            maxn = ln
    maxh = 1
    maxs = 1
    for i in range(ns):
        if h_arr[i] > maxh:
            maxh = h_arr[i]
        if s_arr[i] > maxs:
            maxs = s_arr[i]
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
    sibuf = np.empty(maxs + 1)
    seasbuf = np.empty(maxs + 1)
    buf = np.empty(maxh)
    buf2 = np.empty(maxh)
    buf3 = np.empty(maxh)
    for i in range(ns):
        lo = offs[i]
        hi = offs[i + 1]
        n = hi - lo
        x = values[lo:hi]
        h = h_arr[i]
        s = s_arr[i]
        o = preds[p_off[i]:p_off[i + 1]]
        m = method
        seas = (s > 1) and (n > 3 * s + 2)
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
            _snaive(x, n, h, s, buf[:h])
            if seas:
                _holt_seasonal(x, n, h, s, alphas, betas, phis, buf2[:h], tmpbuf[:n], sibuf[:s])
            else:
                _holt_damped(x, n, h, alphas, betas, phis, buf2[:h])
            for k in range(h):
                o[k] = 0.6 * buf2[k] + 0.4 * buf[k]
        elif m == 9:
            _snaive(x, n, h, s, buf[:h])
            if seas:
                _holt_seasonal(x, n, h, s, alphas, betas, phis, buf2[:h], tmpbuf[:n], sibuf[:s])
            else:
                _holt_damped(x, n, h, alphas, betas, phis, buf2[:h])
            for k in range(h):
                o[k] = 0.75 * buf2[k] + 0.25 * buf[k]
        elif m == 10:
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
            if seas:
                _holt_seasonal(x, n, h, s, alphas, betas, phis, buf2[:h], tmpbuf[:n], sibuf[:s])
                _theta_seasonal(x, n, h, s, alphas, buf3[:h], tmpbuf[:n], sibuf[:s], thbuf[:n])
            else:
                _holt_damped(x, n, h, alphas, betas, phis, buf2[:h])
                _theta_forecast(x, n, h, alphas, buf3[:h], thbuf[:n])
            for k in range(h):
                o[k] = 0.5 * buf2[k] + 0.5 * buf3[k]
        elif m == 12:
            _snaive(x, n, h, s, buf[:h])
            if seas:
                _holt_seasonal(x, n, h, s, alphas, betas, phis, buf2[:h], tmpbuf[:n], sibuf[:s])
                _theta_seasonal(x, n, h, s, alphas, buf3[:h], tmpbuf[:n], sibuf[:s], thbuf[:n])
            else:
                _holt_damped(x, n, h, alphas, betas, phis, buf2[:h])
                _theta_forecast(x, n, h, alphas, buf3[:h], thbuf[:n])
            for k in range(h):
                o[k] = _median3(buf[k], buf2[k], buf3[k])
        elif m == 13:
            if seas:
                _hw_auto(x, n, h, s, hualphas, betas, gammas, hphis, o, buf[:h], seasbuf[:s])
            elif s > 1:
                _hw_auto(x, n, h, s, hualphas, betas, gammas, hphis, o, buf[:h], seasbuf[:s])
            else:
                _holt_damped(x, n, h, alphas, betas, phis, o)
        elif m == 14:
            _snaive(x, n, h, s, buf[:h])
            if s > 1:
                _hw_auto(x, n, h, s, hualphas, betas, gammas, hphis, buf2[:h], buf[:h], seasbuf[:s])
            else:
                _holt_damped(x, n, h, alphas, betas, phis, buf2[:h])
            for k in range(h):
                o[k] = 0.75 * buf2[k] + 0.25 * buf[k]
        elif m == 15:
            if s > 1:
                _hw_auto(x, n, h, s, hualphas, betas, gammas, hphis, buf2[:h], buf[:h], seasbuf[:s])
            else:
                _holt_damped(x, n, h, alphas, betas, phis, buf2[:h])
            if seas:
                _holt_seasonal(x, n, h, s, alphas, betas, phis, buf3[:h], tmpbuf[:n], sibuf[:s])
            else:
                _holt_damped(x, n, h, alphas, betas, phis, buf3[:h])
            for k in range(h):
                o[k] = 0.5 * buf2[k] + 0.5 * buf3[k]
    return preds, p_off
