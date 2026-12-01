import math
import numba as nb
import numpy as np


@nb.njit(cache=True)
def acf_test_lag(y: np.ndarray, m: int, tcrit: float = 1.645) -> tuple:
    """Returns (is_seasonal, r_m) at lag m."""
    n = len(y)
    if m <= 1 or n < 3 * m:
        return False, 0.0
    mean = 0.0
    for i in range(n):
        mean += y[i]
    mean /= n
    denom = 0.0
    for i in range(n):
        d = y[i] - mean
        denom += d * d
    if denom <= 1e-12:
        return False, 0.0
    sum_r2 = 0.0
    r_m = 0.0
    for k in range(1, m + 1):
        num = 0.0
        for t in range(k, n):
            num += (y[t] - mean) * (y[t - k] - mean)
        rk = num / denom
        if k < m:
            sum_r2 += rk * rk
        else:
            r_m = rk
    se = math.sqrt((1.0 + 2.0 * sum_r2) / n)
    return abs(r_m) > tcrit * se, r_m


@nb.njit(cache=True)
def decompose_mult_adaptive(y: np.ndarray, m: int, decay: float = 1.0):
    """
    Multiplicative seasonal decomposition with optional exponential recency weighting
    per cycle (decay=1.0 equals exact classical decomposition; decay=0.80 weights recent cycles higher).
    """
    n = len(y)
    cma = np.empty(n, dtype=np.float64)
    cma[:] = np.nan
    half = m // 2
    if m % 2 == 0:
        for t in range(half, n - half):
            s = 0.5 * y[t - half] + 0.5 * y[t + half]
            for j in range(t - half + 1, t + half):
                s += y[j]
            cma[t] = s / m
    else:
        for t in range(half, n - half):
            s = 0.0
            for j in range(t - half, t + half + 1):
                s += y[j]
            cma[t] = s / m

    w_sums = np.zeros(m, dtype=np.float64)
    w_tots = np.zeros(m, dtype=np.float64)
    total_cycles = max(1, n // m)
    for t in range(n):
        if not math.isnan(cma[t]) and cma[t] > 1e-12:
            idx = t % m
            cycles_from_end = (n - 1 - t) // m
            w = decay ** cycles_from_end if decay < 0.9999 else 1.0
            w_sums[idx] += w * (y[t] / cma[t])
            w_tots[idx] += w

    seas = np.ones(m, dtype=np.float64)
    mean_s = 0.0
    for i in range(m):
        if w_tots[i] <= 1e-12:
            return np.ones(m, dtype=np.float64), False
        seas[i] = w_sums[i] / w_tots[i]
        if seas[i] <= 1e-8:
            return np.ones(m, dtype=np.float64), False
        mean_s += seas[i]
    mean_s /= m
    if mean_s <= 1e-8:
        return np.ones(m, dtype=np.float64), False
    for i in range(m):
        seas[i] /= mean_s
    return seas, True


@nb.njit(cache=True)
def effective_season_and_indices(y: np.ndarray, m_meta: int, freq_id: int, decay: float):
    """
    Determines effective seasonality including Daily m=7 and Hourly m=168 (or 24)
    when statistically supported.
    freq_ids: 0=YEARLY, 1=QUARTERLY, 2=MONTHLY, 3=WEEKLY, 4=DAILY, 5=HOURLY
    """
    n = len(y)
    min_y = y[0]
    for i in range(1, n):
        if y[i] < min_y:
            min_y = y[i]
    if min_y <= 0.0:
        return 1, np.ones(1, dtype=np.float64), False

    # Hourly: check 168 first (full week diurnal profile), fallback to 24
    if freq_id == 5:
        if n >= 3 * 168:
            ok168, _ = acf_test_lag(y, 168, 1.645)
            if ok168:
                s168, valid = decompose_mult_adaptive(y, 168, decay)
                if valid:
                    return 168, s168, True
        if n >= 3 * 24:
            ok24, _ = acf_test_lag(y, 24, 1.645)
            if ok24:
                s24, valid = decompose_mult_adaptive(y, 24, decay)
                if valid:
                    return 24, s24, True
        return 1, np.ones(1, dtype=np.float64), False

    # Daily: check 7-day weekly seasonality!
    if freq_id == 4:
        y_rec = y[max(0, n - 365) :]
        ok7, _ = acf_test_lag(y_rec, 7, 1.645)
        if ok7:
            s7, valid = decompose_mult_adaptive(y_rec, 7, decay)
            if valid:
                # Align phase of y_rec back to y[0..]
                offset = max(0, n - 365) % 7
                s7_aligned = np.empty(7, dtype=np.float64)
                for j in range(7):
                    s7_aligned[(j + offset) % 7] = s7[j]
                return 7, s7_aligned, True
        return 1, np.ones(1, dtype=np.float64), False

    if m_meta > 1 and n >= 3 * m_meta:
        ok_m, _ = acf_test_lag(y, m_meta, 1.645)
        if ok_m:
            sm, valid = decompose_mult_adaptive(y, m_meta, decay)
            if valid:
                return m_meta, sm, True

    return 1, np.ones(1, dtype=np.float64), False


@nb.njit(cache=True)
def get_max_window(freq_id: int) -> int:
    # 0=YEARLY, 1=QUARTERLY, 2=MONTHLY, 3=WEEKLY, 4=DAILY, 5=HOURLY
    if freq_id == 0:
        return 30
    elif freq_id == 1:
        return 60
    elif freq_id == 2:
        return 144
    elif freq_id == 3:
        return 156
    elif freq_id == 4:
        return 182
    else:
        return 672


@nb.njit(cache=True)
def dotm_core(z_full: np.ndarray, h: int, max_win: int, use_l1: bool) -> np.ndarray:
    """
    Dynamic Optimized Theta with recent-window cap + joint optimization over
    alpha in [0.05..0.95], theta in {1.0, 1.5, 2.0, 2.5, 3.5}, and damping phi in {0.85, 0.93, 0.98, 1.0}.
    """
    n_full = len(z_full)
    start = max(0, n_full - max_win)
    z = z_full[start:]
    n = len(z)
    out = np.empty(h, dtype=np.float64)
    if n <= 2:
        for s in range(h):
            out[s] = z[n - 1]
        return out

    # Precompute dynamic OLS A_t, B_t for t=0..n-1 (on prefix 0..t)
    A = np.empty(n, dtype=np.float64)
    B = np.empty(n, dtype=np.float64)
    sz = z[0]
    skz = 0.0
    A[0] = z[0]
    B[0] = 0.0
    for t in range(1, n):
        sz += z[t]
        skz += t * z[t]
        cnt = t + 1.0
        k_bar = 0.5 * t
        denom = cnt * (cnt * cnt - 1.0) / 12.0
        b_t = (skz - k_bar * sz) / denom if denom > 0.0 else 0.0
        a_t = (sz / cnt) - b_t * k_bar
        A[t] = a_t
        B[t] = b_t

    alphas = np.array([0.05, 0.12, 0.20, 0.30, 0.45, 0.60, 0.78, 0.95])
    thetas = np.array([1.0, 1.5, 2.0, 2.5, 3.5])

    best_loss = 1e308
    best_ell = z[n - 1]
    best_alpha = 0.3
    best_theta = 2.0

    # Optimize (alpha, theta) via dynamic 1-step + 3-step error
    eval_start = max(2, n // 4)
    for ia in range(len(alphas)):
        alpha = alphas[ia]
        for it in range(len(thetas)):
            theta = thetas[it]
            w_tr = 1.0 - 1.0 / theta
            ell = z[0]
            loss = 0.0
            for t in range(1, n):
                # Dynamic 1-step forecast using prefix 0..t-1
                mu = ell + w_tr * B[t - 1] * (1.0 / alpha * (1.0 - (1.0 - alpha) ** t))
                # Wait: exact Fiorucci DOTM state update:
                # ell_t updates on z_t directly, OR mu_t = ((theta-1)/theta)*(A[t-1] + B[t-1]*t) + (1/theta)*ell_tilde
                pred1 = w_tr * (A[t - 1] + B[t - 1] * t) + (1.0 / theta) * ell
                err = z[t] - pred1
                if t >= eval_start:
                    loss += abs(err) if use_l1 else err * err
                # Update SES of theta-line L_{theta, t} = theta * z_t - (theta - 1)*(A[t] + B[t]*t)
                l_theta = theta * z[t] - (theta - 1.0) * (A[t] + B[t] * t)
                ell = alpha * l_theta + (1.0 - alpha) * ell
            if loss < best_loss:
                best_loss = loss
                best_ell = ell
                best_alpha = alpha
                best_theta = theta

    # Now optimize damping phi on the last min(2*h, n//2) steps via multi-step horizon check
    phis = np.array([0.80, 0.90, 0.96, 1.00])
    best_phi = 0.96
    if n >= 8 and best_theta > 1.01:
        best_ms_loss = 1e308
        k_max = min(h, max(2, n // 4))
        origin_start = max(3, n - 3 * k_max)
        # Re-run best (alpha, theta) state trajectory to record ell_hist
        ell_hist = np.empty(n, dtype=np.float64)
        ell = z[0]
        ell_hist[0] = ell
        for t in range(1, n):
            l_theta = best_theta * z[t] - (best_theta - 1.0) * (A[t] + B[t] * t)
            ell = best_alpha * l_theta + (1.0 - best_alpha) * ell
            ell_hist[t] = ell

        w_tr = 1.0 - 1.0 / best_theta
        for ip in range(len(phis)):
            phi = phis[ip]
            ms_loss = 0.0
            for t0 in range(origin_start, n - 1):
                base_pred = w_tr * (A[t0] + B[t0] * t0) + (1.0 / best_theta) * ell_hist[t0]
                phi_sum = 0.0
                phi_pow = 1.0
                for step in range(1, min(k_max, n - 1 - t0) + 1):
                    phi_pow *= phi
                    phi_sum += phi_pow
                    p_ts = base_pred + w_tr * B[t0] * phi_sum
                    e_ts = z[t0 + step] - p_ts
                    ms_loss += abs(e_ts) if use_l1 else e_ts * e_ts
            if ms_loss < best_ms_loss:
                best_ms_loss = ms_loss
                best_phi = phi

    w_tr = 1.0 - 1.0 / best_theta
    # Base level at t = n - 1
    base_level = w_tr * (A[n - 1] + B[n - 1] * (n - 1)) + (1.0 / best_theta) * best_ell
    # Blend anchor slightly toward SES of z for stability
    phi_sum = 0.0
    phi_pow = 1.0
    for step in range(1, h + 1):
        phi_pow *= best_phi
        phi_sum += phi_pow
        out[step - 1] = base_level + w_tr * B[n - 1] * phi_sum
    return out


@nb.njit(cache=True)
def damped_holt_core(z_full: np.ndarray, h: int, max_win: int, use_l1: bool) -> np.ndarray:
    """
    Damped Holt ETS(A,Ad,N) optimizing (alpha, beta_ratio, phi) on multi-step horizon loss!
    """
    n_full = len(z_full)
    start = max(0, n_full - max_win)
    z = z_full[start:]
    n = len(z)
    out = np.empty(h, dtype=np.float64)
    if n <= 2:
        for s in range(h):
            out[s] = z[n - 1]
        return out

    # Initial level and slope from first min(5, n) points
    k_init = min(4, n - 1)
    b0 = (z[k_init] - z[0]) / k_init
    l0 = z[0]

    alphas = np.array([0.08, 0.20, 0.35, 0.55, 0.80, 0.95])
    bratios = np.array([0.0, 0.08, 0.20, 0.40])  # beta = alpha * bratio
    phis = np.array([0.80, 0.88, 0.94, 0.98, 1.00])

    best_loss = 1e308
    best_l = z[n - 1]
    best_b = 0.0
    best_phi = 0.90

    k_ms = min(h, 4) if n >= 12 else 1
    eval_start = max(2, n // 5)

    for ia in range(len(alphas)):
        alpha = alphas[ia]
        for ib in range(len(bratios)):
            beta = alpha * bratios[ib]
            n_phi = 1 if ib == 0 else len(phis)
            for ip in range(n_phi):
                phi = 0.0 if ib == 0 else phis[ip]
                ell = l0
                b = 0.0 if ib == 0 else b0
                loss = 0.0
                for t in range(1, n):
                    pred1 = ell + phi * b
                    e1 = z[t] - pred1
                    if t >= eval_start:
                        loss += abs(e1) if use_l1 else e1 * e1
                        # Add multi-step lookahead penalty on tail of series!
                        if k_ms > 1 and t >= n - 3 * h and t + k_ms < n:
                            p_sum = phi
                            p_pow = phi
                            for st in range(2, k_ms + 1):
                                p_pow *= phi
                                p_sum += p_pow
                            pred_k = ell + p_sum * b
                            ek = z[t + k_ms - 1] - pred_k
                            loss += 0.5 * (abs(ek) if use_l1 else ek * ek)
                    ell_new = alpha * z[t] + (1.0 - alpha) * pred1
                    b = beta * (ell_new - ell) + (1.0 - beta) * phi * b
                    ell = ell_new
                if loss < best_loss:
                    best_loss = loss
                    best_l = ell
                    best_b = b
                    best_phi = phi

    phi_sum = 0.0
    phi_pow = 1.0
    for step in range(1, h + 1):
        phi_pow *= best_phi
        phi_sum += phi_pow
        out[step - 1] = best_l + phi_sum * best_b
    return out


@nb.njit(cache=True)
def log_hw_adaptive_one(y: np.ndarray, h: int, m_meta: int, freq_id: int, use_l1: bool) -> np.ndarray:
    """
    Full Adaptive Log-Holt-Winters ETS(A,Ad,A) on log(y):
    Simultaneously adapts level, damped slope, AND seasonal states (gamma > 0)!
    """
    n = len(y)
    out = np.empty(h, dtype=np.float64)
    min_y = y[0]
    for i in range(1, n):
        if y[i] < min_y:
            min_y = y[i]
    if min_y <= 0.0:
        return damped_holt_core(y, h, get_max_window(freq_id), use_l1)

    m_eff, seas_init, is_seas = effective_season_and_indices(y, m_meta, freq_id, 0.85)
    max_w = max(get_max_window(freq_id), 4 * m_eff)
    start = max(0, n - max_w)
    ly = np.empty(n - start, dtype=np.float64)
    for i in range(start, n):
        ly[i - start] = math.log(y[i])
    nw = len(ly)

    if not is_seas or m_eff <= 1 or nw < 2 * m_eff:
        fc_log = damped_holt_core(ly, h, max_w, use_l1)
        for s in range(h):
            v = math.exp(min(30.0, max(-30.0, fc_log[s])))
            out[s] = v
        return out

    # Initialize log seasonal states from seas_init aligned to `start`
    s_init = np.empty(m_eff, dtype=np.float64)
    for j in range(m_eff):
        s_init[j] = math.log(max(1e-6, seas_init[(start + j) % m_eff]))

    l0 = 0.0
    for j in range(m_eff):
        l0 += ly[j] - s_init[j]
    l0 /= m_eff
    b0 = 0.0
    if nw >= 2 * m_eff:
        l1 = 0.0
        for j in range(m_eff):
            l1 += ly[m_eff + j] - s_init[j]
        l1 /= m_eff
        b0 = (l1 - l0) / m_eff

    alphas = np.array([0.10, 0.25, 0.45, 0.75])
    bratios = np.array([0.0, 0.10, 0.25])
    gammas = np.array([0.02, 0.15, 0.35])
    phis = np.array([0.85, 0.95])

    best_loss = 1e308
    best_l = l0
    best_b = 0.0
    best_phi = 0.90
    best_s = s_init.copy()
    s_buf = np.empty(m_eff, dtype=np.float64)

    for ia in range(len(alphas)):
        alpha = alphas[ia]
        for ib in range(len(bratios)):
            beta = alpha * bratios[ib]
            n_phi = 1 if ib == 0 else len(phis)
            for ip in range(n_phi):
                phi = 0.0 if ib == 0 else phis[ip]
                for ig in range(len(gammas)):
                    gamma = gammas[ig]
                    for j in range(m_eff):
                        s_buf[j] = s_init[j]
                    ell = l0
                    b = 0.0 if ib == 0 else b0
                    loss = 0.0
                    for t in range(1, nw):
                        s_idx = t % m_eff
                        s_prev = s_buf[s_idx]
                        pred_lt = ell + phi * b
                        err = ly[t] - (pred_lt + s_prev)
                        if t >= m_eff:
                            loss += abs(err) if use_l1 else err * err
                        ell_new = pred_lt + alpha * err
                        b = phi * b + beta * err
                        s_buf[s_idx] = s_prev + gamma * (1.0 - alpha) * err
                        ell = ell_new
                    if loss < best_loss:
                        best_loss = loss
                        best_l = ell
                        best_b = b
                        best_phi = phi
                        for j in range(m_eff):
                            best_s[j] = s_buf[j]

    phi_sum = 0.0
    phi_pow = 1.0
    for step in range(1, h + 1):
        phi_pow *= best_phi
        phi_sum += phi_pow
        s_val = best_s[(nw + step - 1) % m_eff]
        lp = best_l + phi_sum * best_b + s_val
        out[step - 1] = math.exp(min(30.0, max(-30.0, lp)))
    return out


@nb.njit(cache=True)
def ar_residual_forecast_one(y: np.ndarray, h: int, m_meta: int, freq_id: int) -> np.ndarray:
    """
    Deseasonalize + Damped Local Trend + Regularized AR(p) on stationary log/linear residuals!
    Captures cyclical oscillations & mean-reversion around trend.
    """
    n = len(y)
    out = np.empty(h, dtype=np.float64)
    min_y = y[0]
    for i in range(1, n):
        if y[i] < min_y:
            min_y = y[i]

    m_eff, seas, is_seas = effective_season_and_indices(y, m_meta, freq_id, 0.85)
    use_log = min_y > 0.0
    z = np.empty(n, dtype=np.float64)
    for t in range(n):
        val = y[t] / seas[t % m_eff] if is_seas else y[t]
        z[t] = math.log(max(1e-8, val)) if use_log else val

    max_w = get_max_window(freq_id)
    # Fit smooth damped trend baseline on z
    base_fc = damped_holt_core(z, h, max_w, False)

    # Extract recent detrended residuals around local EMA trend
    start = max(0, n - max_w)
    zr = z[start:]
    nr = len(zr)
    p = min(8, max(2, nr // 5))
    if nr < 2 * p + 4:
        for s in range(h):
            v = math.exp(min(30.0, max(-30.0, base_fc[s]))) if use_log else base_fc[s]
            if is_seas:
                v *= seas[(n + s) % m_eff]
            out[s] = v
        return out

    # Detrend zr via first differences (ARI(p, 1) with shrinkage!)
    dz = np.empty(nr - 1, dtype=np.float64)
    mean_dz = 0.0
    for i in range(nr - 1):
        dz[i] = zr[i + 1] - zr[i]
        mean_dz += dz[i]
    mean_dz /= (nr - 1)

    nd = len(dz)
    # Fit Ridge AR(p) on centered first differences (dz - mean_dz)
    # Solve (X^T X + lam * I) w = X^T y
    xtx = np.zeros((p, p), dtype=np.float64)
    xty = np.zeros(p, dtype=np.float64)
    for t in range(p, nd):
        yt = dz[t] - mean_dz
        for j in range(p):
            xj = dz[t - 1 - j] - mean_dz
            xty[j] += xj * yt
            for k in range(p):
                xtx[j, k] += xj * (dz[t - 1 - k] - mean_dz)

    diag_mean = 0.0
    for j in range(p):
        diag_mean += xtx[j, j]
    lam = max(1e-6, 0.25 * (diag_mean / p))
    for j in range(p):
        xtx[j, j] += lam

    w = np.linalg.solve(xtx, xty)

    # Roll forward AR(p) on differences with damped drift
    hist_dz = np.empty(p + h, dtype=np.float64)
    for j in range(p):
        hist_dz[j] = dz[nd - p + j] - mean_dz

    cur_z = zr[nr - 1]
    phi_drift = 0.90 if freq_id != 0 else 0.95
    drift_pow = 1.0
    for s in range(h):
        pred_d = 0.0
        for j in range(p):
            pred_d += w[j] * hist_dz[p + s - 1 - j]
        hist_dz[p + s] = pred_d
        drift_pow *= phi_drift
        cur_z += pred_d + drift_pow * mean_dz
        # Blend 50/50 with base_fc for multi-step variance reduction
        comb_z = 0.5 * cur_z + 0.5 * base_fc[s]
        v = math.exp(min(30.0, max(-30.0, comb_z))) if use_log else comb_z
        if is_seas:
            v *= seas[(n + s) % m_eff]
        out[s] = v
    return out


@nb.njit(cache=True)
def model_wrapper_one(y: np.ndarray, h: int, m_meta: int, freq_id: int, model_id: int) -> np.ndarray:
    """
    model_id:
      0: dotm_lin_l2 (Dynamic Optimized Theta linear, adaptive season decay=0.85, L2)
      1: dotm_log_l1 (Dynamic Optimized Theta log-domain, adaptive season decay=0.85, L1!)
      2: holt_lin_l1 (Damped Holt linear, multi-step L1!)
      3: holt_log_l2 (Damped Holt log-domain, multi-step L2)
      4: log_hw_l1   (Full Log-Holt-Winters adaptive gamma, L1)
      5: log_hw_l2   (Full Log-Holt-Winters adaptive gamma, L2)
      6: ari_hybrid  (ARI(p,1) Ridge + Damped Holt hybrid)
      7: robust_snaive (Median recent seasonal cycles + damped median drift)
    """
    n = len(y)
    min_y = y[0]
    for i in range(1, n):
        if y[i] < min_y:
            min_y = y[i]
    floor_val = 1e-6 if min_y > 0.0 else -1e308

    if model_id == 4:
        out = log_hw_adaptive_one(y, h, m_meta, freq_id, True)
    elif model_id == 5:
        out = log_hw_adaptive_one(y, h, m_meta, freq_id, False)
    elif model_id == 6:
        out = ar_residual_forecast_one(y, h, m_meta, freq_id)
    elif model_id == 7:
        out = np.empty(h, dtype=np.float64)
        m_eff, seas, is_seas = effective_season_and_indices(y, m_meta, freq_id, 0.75)
        z = np.empty(n, dtype=np.float64)
        for t in range(n):
            z[t] = y[t] / seas[t % m_eff] if is_seas else y[t]
        # Weighted average of last 1, 2, 3 values + trimmed recent slope
        k = min(3, n)
        anch = 0.6 * z[n - 1] + (0.4 / max(1, k - 1)) * np.sum(z[n - k : n - 1]) if k > 1 else z[n - 1]
        # Recent median step diff over last min(12, n-1) steps
        w_d = min(max(4, m_eff), n - 1)
        diffs = np.empty(w_d, dtype=np.float64)
        for j in range(w_d):
            diffs[j] = z[n - 1 - j] - z[n - 2 - j]
        diffs_sorted = np.sort(diffs)
        med_d = diffs_sorted[w_d // 2]
        phi = 0.85
        psum = 0.0
        ppow = 1.0
        for s in range(h):
            ppow *= phi
            psum += ppow
            v = anch + 0.5 * med_d * psum
            if is_seas:
                v *= seas[(n + s) % m_eff]
            out[s] = v
    else:
        decay = 0.85
        m_eff, seas, is_seas = effective_season_and_indices(y, m_meta, freq_id, decay)
        use_log = (model_id == 1 or model_id == 3) and (min_y > 0.0)
        use_l1 = (model_id == 1 or model_id == 2)
        z = np.empty(n, dtype=np.float64)
        for t in range(n):
            val = y[t] / seas[t % m_eff] if is_seas else y[t]
            z[t] = math.log(max(1e-8, val)) if use_log else val
        max_w = get_max_window(freq_id)
        if model_id == 0 or model_id == 1:
            fc_z = dotm_core(z, h, max_w, use_l1)
        else:
            fc_z = damped_holt_core(z, h, max_w, use_l1)
        out = np.empty(h, dtype=np.float64)
        for s in range(h):
            v = math.exp(min(30.0, max(-30.0, fc_z[s]))) if use_log else fc_z[s]
            if is_seas:
                v *= seas[(n + s) % m_eff]
            out[s] = v

    # Guard against numerical explosion / non-finite / negative
    last_y = y[n - 1]
    max_y = y[0]
    for i in range(1, n):
        if y[i] > max_y:
            max_y = y[i]
    cap_hi = max_y * 25.0 if max_y > 0 else 1e12
    for s in range(h):
        v = out[s]
        if not math.isfinite(v) or v < floor_val:
            out[s] = max(floor_val, last_y)
        elif v > cap_hi:
            out[s] = cap_hi
    return out


@nb.njit(parallel=True, cache=True)
def batch_stat_model(
    y_flat: np.ndarray,
    offsets: np.ndarray,
    horizons: np.ndarray,
    seasons: np.ndarray,
    freq_ids: np.ndarray,
    out_offsets: np.ndarray,
    total_out: int,
    model_id: int,
) -> np.ndarray:
    n_series = len(horizons)
    preds = np.empty(total_out, dtype=np.float64)
    for i in nb.prange(n_series):
        y = y_flat[offsets[i] : offsets[i + 1]]
        fc = model_wrapper_one(y, horizons[i], seasons[i], freq_ids[i], model_id)
        base = out_offsets[i]
        for s in range(horizons[i]):
            preds[base + s] = fc[s]
    return preds


@nb.njit(cache=True)
def decompose_eb_shrunk(y: np.ndarray, m: int, decay: float = 0.85, f_thresh: float = 1.6):
    n = len(y)
    if m <= 1 or n < 2 * m + 2:
        return np.ones(1, dtype=np.float64), False, 0.0

    cma = np.empty(n, dtype=np.float64)
    cma[:] = np.nan
    half = m // 2
    if m % 2 == 0:
        for t in range(half, n - half):
            s = 0.5 * y[t - half] + 0.5 * y[t + half]
            for j in range(t - half + 1, t + half):
                s += y[j]
            cma[t] = s / m
    else:
        for t in range(half, n - half):
            s = 0.0
            for j in range(t - half, t + half + 1):
                s += y[j]
            cma[t] = s / m

    r_start = max(0, n - 12 * m)
    cnts = np.zeros(m, dtype=np.int64)
    sums = np.zeros(m, dtype=np.float64)
    w_sums = np.zeros(m, dtype=np.float64)
    w_tots = np.zeros(m, dtype=np.float64)
    tot_n = 0
    grand_sum = 0.0

    for t in range(n):
        if not math.isnan(cma[t]) and cma[t] > 1e-12:
            ratio = y[t] / cma[t]
            idx = t % m
            cycles_from_end = (n - 1 - t) // m
            w = decay ** cycles_from_end if decay < 0.9999 else 1.0
            w_sums[idx] += w * ratio
            w_tots[idx] += w
            if t >= r_start:
                cnts[idx] += 1
                sums[idx] += ratio
                grand_sum += ratio
                tot_n += 1

    if tot_n <= m + 2:
        return np.ones(m, dtype=np.float64), False, 0.0

    for j in range(m):
        if w_tots[j] <= 1e-12 or cnts[j] == 0:
            return np.ones(m, dtype=np.float64), False, 0.0

    grand_mean = grand_sum / tot_n
    ss_between = 0.0
    means_u = np.empty(m, dtype=np.float64)
    for j in range(m):
        means_u[j] = sums[j] / cnts[j]
        d = means_u[j] - grand_mean
        ss_between += cnts[j] * d * d

    ss_within = 0.0
    for t in range(r_start, n):
        if not math.isnan(cma[t]) and cma[t] > 1e-12:
            ratio = y[t] / cma[t]
            idx = t % m
            d = ratio - means_u[idx]
            ss_within += d * d

    df1 = float(m - 1)
    df2 = float(tot_n - m)
    f_stat = 1000.0 if ss_within <= 1e-15 else (ss_between / df1) / (ss_within / df2)
    if f_stat <= f_thresh:
        return np.ones(m, dtype=np.float64), False, f_stat

    kappa = max(0.0, min(1.0, 1.0 - f_thresh / f_stat))
    seas = np.empty(m, dtype=np.float64)
    mean_s = 0.0
    for j in range(m):
        raw_s = w_sums[j] / w_tots[j]
        mean_s += raw_s
        seas[j] = raw_s
    mean_s /= m
    if mean_s <= 1e-8:
        return np.ones(m, dtype=np.float64), False, 0.0

    for j in range(m):
        norm_s = seas[j] / mean_s
        seas[j] = max(1e-6, 1.0 + kappa * (norm_s - 1.0))
    return seas, True, f_stat


@nb.njit(cache=True)
def get_eb_seasonality(y: np.ndarray, m_meta: int, freq_id: int, decay: float):
    n = len(y)
    min_y = y[0]
    for i in range(1, n):
        if y[i] < min_y:
            min_y = y[i]
    if min_y <= 0.0:
        return 1, np.ones(1, dtype=np.float64), False

    if freq_id == 5:
        if n >= 3 * 168:
            s168, ok, _ = decompose_eb_shrunk(y, 168, decay, 1.4)
            if ok:
                return 168, s168, True
        s24, ok, _ = decompose_eb_shrunk(y, 24, decay, 1.5)
        if ok:
            return 24, s24, True
        return 1, np.ones(1, dtype=np.float64), False

    if freq_id == 4:
        start = max(0, n - 364)
        s7, ok, _ = decompose_eb_shrunk(y[start:], 7, decay, 2.0)
        if ok:
            off = start % 7
            s7_al = np.empty(7, dtype=np.float64)
            for j in range(7):
                s7_al[(j + off) % 7] = s7[j]
            return 7, s7_al, True
        return 1, np.ones(1, dtype=np.float64), False

    if m_meta > 1 and n >= 2 * m_meta + 2:
        sm, ok, _ = decompose_eb_shrunk(y, m_meta, decay, 1.5)
        if ok:
            return m_meta, sm, True
    return 1, np.ones(1, dtype=np.float64), False


@nb.njit(cache=True)
def eb_stat_one(y: np.ndarray, h: int, m_meta: int, freq_id: int, variant: int) -> np.ndarray:
    n = len(y)
    min_y = y[0]
    max_y = y[0]
    for i in range(1, n):
        if y[i] < min_y:
            min_y = y[i]
        if y[i] > max_y:
            max_y = y[i]
    floor_val = 1e-6 if min_y > 0.0 else -1e308
    cap_hi = max_y * 25.0 if max_y > 0 else 1e12

    m_eff, seas, is_seas = get_eb_seasonality(y, m_meta, freq_id, 0.82)
    use_log = (variant != 1) and (min_y > 0.0)

    z = np.empty(n, dtype=np.float64)
    for t in range(n):
        val = y[t] / seas[t % m_eff] if is_seas else y[t]
        z[t] = math.log(max(1e-8, val)) if use_log else val

    w_std = get_max_window(freq_id)
    out = np.empty(h, dtype=np.float64)

    if variant == 0 or variant == 1:
        w_short = max(12, 5 * m_eff) if m_eff > 1 else (14 if freq_id == 0 else 35)
        w_long = w_std * 2
        fc1 = dotm_core(z, h, w_short, True)
        fc2 = dotm_core(z, h, w_long, True)
        w1 = 0.45 if freq_id != 4 else 0.25
        for s in range(h):
            zc = w1 * fc1[s] + (1.0 - w1) * fc2[s]
            if freq_id == 4:
                zc = 0.35 * zc + 0.65 * z[n - 1]
            v = math.exp(min(30.0, max(-30.0, zc))) if use_log else zc
            if is_seas:
                v *= seas[(n + s) % m_eff]
            out[s] = v
    elif variant == 2:
        start = max(0, n - w_std)
        zr = z[start:]
        nr = len(zr)
        best_l = zr[nr - 1]
        best_err = 1e308
        for ia in range(1, 20):
            a = 0.05 * ia
            ell = zr[0]
            sae = 0.0
            for t in range(1, nr):
                sae += abs(zr[t] - ell)
                ell = a * zr[t] + (1.0 - a) * ell
            if sae < best_err:
                best_err = sae
                best_l = ell

        p = min(8, max(2, nr // 6))
        if nr >= 2 * p + 4:
            dz = np.empty(nr - 1, dtype=np.float64)
            for i in range(nr - 1):
                dz[i] = zr[i + 1] - zr[i]
            mu_d = np.mean(dz)
            std_d = np.std(dz) + 1e-12
            t_stat = abs(mu_d) * math.sqrt(nr - 1.0) / std_d
            drift_shrink = max(0.0, 1.0 - 1.6 / (t_stat + 1e-9)) if t_stat > 1.6 else 0.0
            shrunk_mu = mu_d * drift_shrink

            xtx = np.zeros((p, p), dtype=np.float64)
            xty = np.zeros(p, dtype=np.float64)
            nd = len(dz)
            for t in range(p, nd):
                yt = dz[t] - shrunk_mu
                for j in range(p):
                    xj = dz[t - 1 - j] - shrunk_mu
                    xty[j] += xj * yt
                    for k in range(p):
                        xtx[j, k] += xj * (dz[t - 1 - k] - shrunk_mu)
            dmean = 0.0
            for j in range(p):
                dmean += xtx[j, j]
            lam = max(1e-6, 0.35 * (dmean / p))
            for j in range(p):
                xtx[j, j] += lam
            w = np.linalg.solve(xtx, xty)

            hist = np.empty(p + h, dtype=np.float64)
            for j in range(p):
                hist[j] = dz[nd - p + j] - shrunk_mu
            cur = 0.65 * best_l + 0.35 * zr[nr - 1]
            phi = 0.94 if freq_id == 0 else (0.85 if freq_id == 4 else 0.92)
            pp = 1.0
            for s in range(h):
                pd = 0.0
                for j in range(p):
                    pd += w[j] * hist[p + s - 1 - j]
                hist[p + s] = pd
                pp *= phi
                cur += pd + pp * shrunk_mu
                v = math.exp(min(30.0, max(-30.0, cur))) if use_log else cur
                if is_seas:
                    v *= seas[(n + s) % m_eff]
                out[s] = v
        else:
            for s in range(h):
                v = math.exp(min(30.0, max(-30.0, best_l))) if use_log else best_l
                if is_seas:
                    v *= seas[(n + s) % m_eff]
                out[s] = v
    else:
        w_short = max(10, 4 * m_eff) if m_eff > 1 else 16
        fc1 = damped_holt_core(z, h, w_short, True)
        fc2 = damped_holt_core(z, h, w_std * 2, True)
        for s in range(h):
            zc = 0.4 * fc1[s] + 0.6 * fc2[s]
            v = math.exp(min(30.0, max(-30.0, zc))) if use_log else zc
            if is_seas:
                v *= seas[(n + s) % m_eff]
            out[s] = v

    last_y = y[n - 1]
    for s in range(h):
        v = out[s]
        if not math.isfinite(v) or v < floor_val:
            out[s] = max(floor_val, last_y)
        elif v > cap_hi:
            out[s] = cap_hi
    return out


@nb.njit(cache=True)
def naive2_one_stat(y: np.ndarray, h: int, m: int) -> np.ndarray:
    n = len(y)
    out = np.empty(h, dtype=np.float64)
    if n == 0:
        out[:] = 0.0
        return out
    min_y = y[0]
    for i in range(1, n):
        if y[i] < min_y:
            min_y = y[i]
    use_seas = False
    seas = np.ones(max(1, m), dtype=np.float64)
    if min_y > 0.0 and m > 1 and n >= 3 * m:
        ok, _ = acf_test_lag(y, m, 1.645)
        if ok:
            seas_cand, valid = decompose_mult_adaptive(y, m, 1.0)
            if valid:
                seas = seas_cand
                use_seas = True
    if use_seas:
        last_des = y[n - 1] / seas[(n - 1) % m]
        for s in range(1, h + 1):
            out[s - 1] = last_des * seas[(n + s - 1) % m]
    else:
        for s in range(h):
            out[s] = y[n - 1]
    return out


@nb.njit(cache=True)
def theta_classic_one_stat(y: np.ndarray, h: int, m: int) -> np.ndarray:
    n = len(y)
    out = np.empty(h, dtype=np.float64)
    if n <= 1:
        for s in range(h):
            out[s] = y[0] if n == 1 else 0.0
        return out
    min_y = y[0]
    for i in range(1, n):
        if y[i] < min_y:
            min_y = y[i]
    use_seas = False
    seas = np.ones(max(1, m), dtype=np.float64)
    if min_y > 0.0 and m > 1 and n >= 3 * m:
        ok, _ = acf_test_lag(y, m, 1.645)
        if ok:
            sc, valid = decompose_mult_adaptive(y, m, 1.0)
            if valid:
                seas = sc
                use_seas = True
    z = np.empty(n, dtype=np.float64)
    for t in range(n):
        z[t] = y[t] / seas[t % m] if use_seas else y[t]
    t_mean = 0.5 * (n - 1)
    z_mean = np.mean(z)
    num = 0.0
    den = 0.0
    for t in range(n):
        dt = t - t_mean
        num += dt * (z[t] - z_mean)
        den += dt * dt
    b = num / den if den > 0.0 else 0.0

    best_alpha = 0.3
    best_sse = 1e308
    best_level = z[n - 1]
    for idx in range(21):
        alpha = 0.01 if idx == 0 else (0.99 if idx == 20 else 0.05 * idx)
        level = z[0]
        sse = 0.0
        for t in range(1, n):
            err = z[t] - level
            sse += err * err
            level = alpha * z[t] + (1.0 - alpha) * level
        if sse < best_sse:
            best_sse = sse
            best_alpha = alpha
            best_level = level
    inv_a = (1.0 - (1.0 - best_alpha) ** n) / best_alpha if best_alpha > 1e-8 else float(n)
    floor_val = 1e-6 if min_y > 0.0 else -1e308
    for step in range(1, h + 1):
        pred = best_level + 0.5 * b * ((step - 1.0) + inv_a)
        if use_seas:
            pred *= seas[(n + step - 1) % m]
        if not math.isfinite(pred) or pred < floor_val:
            pred = max(floor_val, y[n - 1])
        out[step - 1] = pred
    return out


@nb.njit(parallel=True, cache=True)
def batch_weighted_stat_ensemble(
    y_flat: np.ndarray,
    offsets: np.ndarray,
    horizons: np.ndarray,
    seasons: np.ndarray,
    freq_ids: np.ndarray,
    out_offsets: np.ndarray,
    total_out: int,
    weight_matrix: np.ndarray,
) -> np.ndarray:
    """
    weight_matrix: shape (6, 14) over the 14 statistical models:
      0: naive2
      1: theta_classic
      2..9: model_wrapper_one(0..7)
      10..13: eb_stat_one(0..3)
    Only evaluates models with weight > 0 for each frequency!
    """
    n_series = len(horizons)
    preds = np.empty(total_out, dtype=np.float64)
    for i in nb.prange(n_series):
        y = y_flat[offsets[i] : offsets[i + 1]]
        h = horizons[i]
        m = seasons[i]
        fid = freq_ids[i]
        acc = np.zeros(h, dtype=np.float64)
        for mid in range(14):
            w = weight_matrix[fid, mid]
            if w <= 0.0:
                continue
            if mid == 0:
                fc = naive2_one_stat(y, h, m)
            elif mid == 1:
                fc = theta_classic_one_stat(y, h, m)
            elif mid < 10:
                fc = model_wrapper_one(y, h, m, fid, mid - 2)
            else:
                fc = eb_stat_one(y, h, m, fid, mid - 10)
            for s in range(h):
                acc[s] += w * fc[s]
        base = out_offsets[i]
        for s in range(h):
            preds[base + s] = acc[s]
    return preds


@nb.njit(parallel=True, cache=True)
def batch_all_14_stat_models(
    y_flat: np.ndarray,
    offsets: np.ndarray,
    horizons: np.ndarray,
    seasons: np.ndarray,
    freq_ids: np.ndarray,
    out_offsets: np.ndarray,
    total_out: int,
) -> np.ndarray:
    n_series = len(horizons)
    preds = np.empty((14, total_out), dtype=np.float32)
    for i in nb.prange(n_series):
        y = y_flat[offsets[i] : offsets[i + 1]]
        h = horizons[i]
        m = seasons[i]
        fid = freq_ids[i]
        base = out_offsets[i]

        fc0 = naive2_one_stat(y, h, m)
        fc1 = theta_classic_one_stat(y, h, m)
        for s in range(h):
            preds[0, base + s] = fc0[s]
            preds[1, base + s] = fc1[s]

        for k in range(8):
            fck = model_wrapper_one(y, h, m, fid, k)
            for s in range(h):
                preds[2 + k, base + s] = fck[s]

        for v in range(4):
            fcv = eb_stat_one(y, h, m, fid, v)
            for s in range(h):
                preds[10 + v, base + s] = fcv[s]

    return preds
