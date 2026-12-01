import math
import numpy as np
from numba import njit


@njit
def _ses_best_alpha(z: np.ndarray):
    n = len(z)
    if n <= 1:
        return 0.5, z[-1] if n == 1 else 0.0
    best_sse = 1e308
    best_a = 0.2
    best_lvl = z[0]
    # Fine 99-point grid + local refinement (deterministic & 20x faster than scipy)
    for idx in range(1, 100):
        a = idx * 0.01
        lvl = z[0]
        sse = 0.0
        for t in range(1, n):
            e = z[t] - lvl
            sse += e * e
            lvl = a * z[t] + (1.0 - a) * lvl
        if sse < best_sse:
            best_sse = sse
            best_a = a
            best_lvl = lvl

    lo = max(0.001, best_a - 0.01)
    hi = min(0.999, best_a + 0.01)
    for idx in range(21):
        a = lo + (hi - lo) * (idx / 20.0)
        lvl = z[0]
        sse = 0.0
        for t in range(1, n):
            e = z[t] - lvl
            sse += e * e
            lvl = a * z[t] + (1.0 - a) * lvl
        if sse < best_sse:
            best_sse = sse
            best_a = a
            best_lvl = lvl
    return best_a, best_lvl


@njit
def _damped_holt_fit_predict(z: np.ndarray, h: int, use_l1: bool = False):
    n = len(z)
    if n == 0:
        return np.zeros(h, dtype=np.float64)
    if n == 1:
        out = np.empty(h, dtype=np.float64)
        out[:] = z[0]
        return out

    init_b = (z[min(n - 1, 3)] - z[0]) / float(min(n - 1, 3))
    alphas = np.array([0.05, 0.12, 0.22, 0.35, 0.50, 0.70, 0.90])
    betas = np.array([0.01, 0.05, 0.12, 0.25, 0.45])
    phis = np.array([0.80, 0.86, 0.91, 0.95, 0.98])

    best_loss = 1e308
    best_l = z[-1]
    best_b = 0.0
    best_phi = 0.90

    for ia in range(len(alphas)):
        a = alphas[ia]
        for ib in range(len(betas)):
            b_par = betas[ib]
            if b_par > a + 0.15:
                continue
            for ip in range(len(phis)):
                phi = phis[ip]
                lvl = z[0]
                tr = init_b
                loss = 0.0
                for t in range(1, n):
                    pred = lvl + phi * tr
                    err = z[t] - pred
                    if use_l1:
                        loss += abs(err)
                    else:
                        loss += err * err
                    new_lvl = a * z[t] + (1.0 - a) * pred
                    tr = b_par * (new_lvl - lvl) + (1.0 - b_par) * phi * tr
                    lvl = new_lvl
                if loss < best_loss:
                    best_loss = loss
                    best_l = lvl
                    best_b = tr
                    best_phi = phi

    out = np.empty(h, dtype=np.float64)
    cum_phi = 0.0
    p_pow = 1.0
    for step in range(h):
        p_pow *= best_phi
        cum_phi += p_pow
        out[step] = best_l + cum_phi * best_b
    return out


def deseason_mult(y: np.ndarray, m: int):
    n = len(y)
    if m <= 1 or n < 2 * m or np.min(y) <= 0:
        return y.copy(), np.ones(max(1, m), dtype=np.float64)

    if m % 2 == 0:
        kernel = np.ones(m + 1, dtype=np.float64) / float(m)
        kernel[0] *= 0.5
        kernel[-1] *= 0.5
        cma = np.convolve(y, kernel, mode="valid")
        offset = m // 2
    else:
        kernel = np.ones(m, dtype=np.float64) / float(m)
        cma = np.convolve(y, kernel, mode="valid")
        offset = m // 2

    ratios = [[] for _ in range(m)]
    for idx, tr in enumerate(cma):
        t = idx + offset
        if tr > 0:
            ratios[t % m].append(y[t] / tr)

    s = np.ones(m, dtype=np.float64)
    for k in range(m):
        if ratios[k]:
            s[k] = float(np.median(ratios[k]))
    mean_s = float(np.mean(s))
    if mean_s > 0:
        s /= mean_s
    s = np.clip(s, 0.15, 6.0)
    z = y / s[np.arange(n) % m]
    return z, s


def deseason_add_log(ly: np.ndarray, m: int):
    n = len(ly)
    if m <= 1 or n < 2 * m:
        return ly.copy(), np.zeros(max(1, m), dtype=np.float64)

    if m % 2 == 0:
        kernel = np.ones(m + 1, dtype=np.float64) / float(m)
        kernel[0] *= 0.5
        kernel[-1] *= 0.5
        cma = np.convolve(ly, kernel, mode="valid")
        offset = m // 2
    else:
        kernel = np.ones(m, dtype=np.float64) / float(m)
        cma = np.convolve(ly, kernel, mode="valid")
        offset = m // 2

    diffs = [[] for _ in range(m)]
    for idx, tr in enumerate(cma):
        t = idx + offset
        diffs[t % m].append(ly[t] - tr)

    s = np.zeros(m, dtype=np.float64)
    for k in range(m):
        if diffs[k]:
            s[k] = float(np.median(diffs[k]))
    s -= float(np.mean(s))
    z = ly - s[np.arange(n) % m]
    return z, s


def exact_theta_predict(y_list, m: int, h: int, use_log: bool = False) -> np.ndarray:
    y = np.asarray(y_list, dtype=np.float64)
    n = len(y)
    floor = 1e-4 * float(np.min(y))
    cap = 50.0 * float(np.max(y))
    m = max(1, int(m))

    if use_log:
        ly = np.log(np.maximum(y, 1e-8))
        z, s = deseason_add_log(ly, m)
    else:
        z, s = deseason_mult(y, m)

    alpha, ses_lvl = _ses_best_alpha(z)
    if n >= 2:
        t = np.arange(n, dtype=np.float64) - 0.5 * (n - 1)
        slope = float(np.dot(t, z) / (n * (n * n - 1.0) / 12.0))
    else:
        slope = 0.0

    # Exact Assimakopoulos-Nikolopoulos Theta=2 formula!
    steps = np.arange(1, h + 1, dtype=np.float64)
    offset = (1.0 - ((1.0 - alpha) ** n)) / alpha if alpha > 1e-6 else float(n)
    z_hat = ses_lvl + 0.5 * slope * (steps - 1.0 + offset)

    fut_phases = (n + np.arange(h)) % m
    if use_log:
        pred = np.exp(np.clip(z_hat + s[fut_phases], math.log(floor), math.log(cap)))
    else:
        pred = np.clip(z_hat * s[fut_phases], floor, cap)
    return pred


def damped_holt_predict(y_list, m: int, h: int, use_log: bool = False, use_l1: bool = False) -> np.ndarray:
    y = np.asarray(y_list, dtype=np.float64)
    n = len(y)
    floor = 1e-4 * float(np.min(y))
    cap = 50.0 * float(np.max(y))
    m = max(1, int(m))

    if use_log:
        ly = np.log(np.maximum(y, 1e-8))
        z, s = deseason_add_log(ly, m)
    else:
        z, s = deseason_mult(y, m)

    z_hat = _damped_holt_fit_predict(z, h, use_l1=use_l1)
    fut_phases = (n + np.arange(h)) % m
    if use_log:
        pred = np.exp(np.clip(z_hat + s[fut_phases], math.log(floor), math.log(cap)))
    else:
        pred = np.clip(z_hat * s[fut_phases], floor, cap)
    return pred


def damped_rwd_predict(y_list, m: int, h: int, use_log: bool = True, phi: float = 0.92) -> np.ndarray:
    y = np.asarray(y_list, dtype=np.float64)
    n = len(y)
    floor = 1e-4 * float(np.min(y))
    cap = 50.0 * float(np.max(y))
    m = max(1, int(m))

    if use_log:
        ly = np.log(np.maximum(y, 1e-8))
        z, s = deseason_add_log(ly, m)
    else:
        z, s = deseason_mult(y, m)

    drift = (z[-1] - z[0]) / float(max(1, n - 1))
    steps = np.arange(1, h + 1, dtype=np.float64)
    if abs(1.0 - phi) < 1e-6:
        mult = steps
    else:
        mult = phi * (1.0 - np.power(phi, steps)) / (1.0 - phi)
    z_hat = z[-1] + drift * mult

    fut_phases = (n + np.arange(h)) % m
    if use_log:
        pred = np.exp(np.clip(z_hat + s[fut_phases], math.log(floor), math.log(cap)))
    else:
        pred = np.clip(z_hat * s[fut_phases], floor, cap)
    return pred
