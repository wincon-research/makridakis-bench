import numpy as np
from numba import njit, prange


@njit(cache=True)
def seasonality_test(y, m):
    """M4 official seasonality test using ACF at lag m."""
    n = len(y)
    if m <= 1 or n < 3 * m:
        return False
    mean_y = 0.0
    for i in range(n):
        mean_y += y[i]
    mean_y /= n
    denom = 0.0
    for i in range(n):
        d = y[i] - mean_y
        denom += d * d
    if denom <= 1e-12:
        return False

    r_sum_sq = 0.0
    r_m = 0.0
    for k in range(1, m + 1):
        num = 0.0
        for i in range(n - k):
            num += (y[i] - mean_y) * (y[i + k] - mean_y)
        rk = num / denom
        if k < m:
            r_sum_sq += rk * rk
        else:
            r_m = rk
    tcrit = 1.645
    limit = tcrit * np.sqrt((1.0 + 2.0 * r_sum_sq) / n)
    return abs(r_m) > limit


@njit(cache=True)
def classical_decompose_mult(y, m):
    """Classical multiplicative seasonal decomposition (M4 style)."""
    n = len(y)
    # Centered moving average
    cma = np.empty(n, dtype=np.float64)
    cma[:] = np.nan
    if m % 2 == 0:
        half = m // 2
        for i in range(half, n - half):
            s = 0.5 * y[i - half] + 0.5 * y[i + half]
            for j in range(i - half + 1, i + half):
                s += y[j]
            cma[i] = s / m
    else:
        half = m // 2
        for i in range(half, n - half):
            s = 0.0
            for j in range(i - half, i + half + 1):
                s += y[j]
            cma[i] = s / m

    # Seasonal indices
    seas_sum = np.zeros(m, dtype=np.float64)
    seas_cnt = np.zeros(m, dtype=np.int64)
    for i in range(n):
        if not np.isnan(cma[i]) and abs(cma[i]) > 1e-12:
            idx = i % m
            seas_sum[idx] += y[i] / cma[i]
            seas_cnt[idx] += 1

    seas = np.ones(m, dtype=np.float64)
    mean_s = 0.0
    for j in range(m):
        if seas_cnt[j] > 0:
            seas[j] = seas_sum[j] / seas_cnt[j]
        if seas[j] <= 1e-6:
            seas[j] = 1.0
        mean_s += seas[j]
    mean_s /= m
    if mean_s > 1e-12:
        for j in range(m):
            seas[j] /= mean_s

    deseas = np.empty(n, dtype=np.float64)
    for i in range(n):
        deseas[i] = y[i] / seas[i % m]
    return deseas, seas


@njit(cache=True)
def naive2_single(y, h, m):
    """Official M4 Naive2 forecast."""
    n = len(y)
    is_seas = seasonality_test(y, m)
    if is_seas:
        deseas, seas = classical_decompose_mult(y, m)
        last_val = deseas[n - 1]
        out = np.empty(h, dtype=np.float64)
        for step in range(h):
            out[step] = last_val * seas[(n + step) % m]
        return out
    else:
        out = np.empty(h, dtype=np.float64)
        last_val = y[n - 1]
        for step in range(h):
            out[step] = last_val
        return out


@njit(cache=True)
def _ses_sse(y, alpha):
    n = len(y)
    l = y[0]
    sse = 0.0
    for i in range(1, n):
        err = y[i] - l
        sse += err * err
        l = alpha * y[i] + (1.0 - alpha) * l
    return sse, l


@njit(cache=True)
def ses_forecast(y, h):
    """Simple Exponential Smoothing with grid+golden search."""
    best_sse = 1e300
    best_alpha = 0.5
    best_l = y[-1]
    # Coarse grid
    for k in range(1, 20):
        a = k * 0.05
        sse, l = _ses_sse(y, a)
        if sse < best_sse:
            best_sse = sse
            best_alpha = a
            best_l = l
    # Fine grid around best_alpha
    lo = max(0.01, best_alpha - 0.05)
    hi = min(0.99, best_alpha + 0.05)
    for k in range(21):
        a = lo + (hi - lo) * k / 20.0
        sse, l = _ses_sse(y, a)
        if sse < best_sse:
            best_sse = sse
            best_alpha = a
            best_l = l
    out = np.empty(h, dtype=np.float64)
    for step in range(h):
        out[step] = best_l
    return out


@njit(cache=True)
def _holt_sse(y, alpha, beta, phi):
    n = len(y)
    l = y[0]
    b = y[1] - y[0] if n > 1 else 0.0
    sse = 0.0
    for i in range(1, n):
        f = l + phi * b
        err = y[i] - f
        sse += err * err
        l_new = alpha * y[i] + (1.0 - alpha) * f
        b = beta * (l_new - l) + (1.0 - beta) * phi * b
        l = l_new
    return sse, l, b


@njit(cache=True)
def holt_forecast(y, h, damped=False):
    """Holt's linear (or damped) trend with fast optimization."""
    best_sse = 1e300
    best_l = y[-1]
    best_b = 0.0
    best_phi = 1.0
    best_a = 0.5
    best_bt = 0.1

    phis = np.array([0.80, 0.85, 0.90, 0.94, 0.98]) if damped else np.array([1.0])
    alphas = np.array([0.05, 0.15, 0.30, 0.50, 0.70, 0.85, 0.95])
    betas = np.array([0.01, 0.05, 0.15, 0.30, 0.50, 0.75])

    for pi in range(len(phis)):
        phi = phis[pi]
        for ai in range(len(alphas)):
            a = alphas[ai]
            for bi in range(len(betas)):
                bt = betas[bi]
                if bt > a:
                    continue
                sse, l, b = _holt_sse(y, a, bt, phi)
                if sse < best_sse:
                    best_sse = sse
                    best_l = l
                    best_b = b
                    best_phi = phi
                    best_a = a
                    best_bt = bt

    # Local refinement
    for da in (-0.05, 0.0, 0.05):
        a = min(0.99, max(0.01, best_a + da))
        for db in (-0.03, 0.0, 0.03):
            bt = min(a, max(0.001, best_bt + db))
            if damped:
                for dp in (-0.02, 0.0, 0.02):
                    phi = min(0.98, max(0.80, best_phi + dp))
                    sse, l, b = _holt_sse(y, a, bt, phi)
                    if sse < best_sse:
                        best_sse = sse
                        best_l = l
                        best_b = b
                        best_phi = phi
            else:
                sse, l, b = _holt_sse(y, a, bt, 1.0)
                if sse < best_sse:
                    best_sse = sse
                    best_l = l
                    best_b = b

    out = np.empty(h, dtype=np.float64)
    phi_sum = 0.0
    phi_pow = 1.0
    for step in range(h):
        phi_pow *= best_phi
        phi_sum += phi_pow
        out[step] = best_l + phi_sum * best_b
    return out


@njit(cache=True)
def theta_single(y, h, m):
    """Standard Theta method on seasonally adjusted series."""
    n = len(y)
    is_seas = seasonality_test(y, m)
    if is_seas:
        deseas, seas = classical_decompose_mult(y, m)
    else:
        deseas = y
        seas = np.ones(1, dtype=np.float64)

    # Linear regression slope on deseas
    mean_t = 0.5 * (n - 1)
    mean_y = 0.0
    for i in range(n):
        mean_y += deseas[i]
    mean_y /= n
    num = 0.0
    den = 0.0
    for i in range(n):
        dt = i - mean_t
        num += dt * (deseas[i] - mean_y)
        den += dt * dt
    slope = num / den if den > 1e-12 else 0.0

    # SES on deseas
    best_sse = 1e300
    best_alpha = 0.5
    best_l = deseas[n - 1]
    for k in range(1, 20):
        a = k * 0.05
        sse, l = _ses_sse(deseas, a)
        if sse < best_sse:
            best_sse = sse
            best_alpha = a
            best_l = l
    lo = max(0.01, best_alpha - 0.05)
    hi = min(0.99, best_alpha + 0.05)
    for k in range(21):
        a = lo + (hi - lo) * k / 20.0
        sse, l = _ses_sse(deseas, a)
        if sse < best_sse:
            best_sse = sse
            best_alpha = a
            best_l = l

    drift_factor = 1.0 / best_alpha - 1.0
    out = np.empty(h, dtype=np.float64)
    for step in range(h):
        f = best_l + 0.5 * slope * (step + 1.0 + drift_factor * (1.0 - (1.0 - best_alpha) ** n))
        if is_seas:
            f *= seas[(n + step) % m]
        if f < 1e-6:
            f = 1e-6
        out[step] = f
    return out


@njit(cache=True)
def comb_single(y, h, m):
    """M4 Comb benchmark: average of SES, Holt, Damped on seasonally adjusted series."""
    n = len(y)
    is_seas = seasonality_test(y, m)
    if is_seas:
        deseas, seas = classical_decompose_mult(y, m)
    else:
        deseas = y
        seas = np.ones(1, dtype=np.float64)

    f_ses = ses_forecast(deseas, h)
    f_holt = holt_forecast(deseas, h, False)
    f_damp = holt_forecast(deseas, h, True)

    out = np.empty(h, dtype=np.float64)
    for step in range(h):
        val = (f_ses[step] + f_holt[step] + f_damp[step]) / 3.0
        if is_seas:
            val *= seas[(n + step) % m]
        if val < 1e-6:
            val = 1e-6
        out[step] = val
    return out


@njit(parallel=True, cache=True)
def batch_comb_theta(y_flat, offsets, horizons, seasons, out_flat, out_offsets):
    n_series = len(horizons)
    for i in prange(n_series):
        y = y_flat[offsets[i]:offsets[i + 1]]
        h = horizons[i]
        m = seasons[i]
        fc = comb_single(y, h, m)
        ft = theta_single(y, h, m)
        o0 = out_offsets[i]
        for k in range(h):
            val = 0.5 * fc[k] + 0.5 * ft[k]
            if not np.isfinite(val) or val < 1e-6:
                val = y[-1]
            out_flat[o0 + k] = val


@njit(parallel=True, cache=True)
def batch_naive2(y_flat, offsets, horizons, seasons, out_flat, out_offsets):
    n_series = len(horizons)
    for i in prange(n_series):
        y = y_flat[offsets[i]:offsets[i + 1]]
        h = horizons[i]
        m = seasons[i]
        fn = naive2_single(y, h, m)
        o0 = out_offsets[i]
        for k in range(h):
            out_flat[o0 + k] = fn[k]
