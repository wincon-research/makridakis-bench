import numpy as np, pandas as pd

def cov_est(R, hl=120.0, shrink=0.3):
    T, N = R.shape
    w = 0.5 ** (np.arange(T)[::-1] / hl)
    X = np.where(np.isnan(R), 0.0, R)
    M = (~np.isnan(R)).astype(float)
    num = (X * w[:, None]).T @ X
    den = (M * w[:, None]).T @ M
    C = num / np.maximum(den, 1e-9)
    sd = np.sqrt(np.clip(np.diag(C), 1e-10, None))
    ok = den.diagonal() >= 5 * w[-1]
    med = np.median(sd[ok]) if ok.any() else 0.02
    sd = np.where(ok, sd, med)
    Cor = C / np.outer(sd, sd)
    Cor = np.clip(np.nan_to_num(Cor), -1, 1)
    np.fill_diagonal(Cor, 1.0)
    avg = (Cor.sum() - N) / (N * (N - 1))
    tgt = np.full((N, N), avg); np.fill_diagonal(tgt, 1.0)
    Cor = (1 - shrink) * Cor + shrink * tgt
    return Cor * np.outer(sd, sd), sd

def mc_probs(S, H=20, nsim=4000, seed=0, df=5):
    rng = np.random.default_rng(seed)
    N = S.shape[0]
    ev, V = np.linalg.eigh(S * H)
    L = V * np.sqrt(np.clip(ev, 1e-12, None))[None, :]
    Z = rng.standard_normal((nsim, N)) @ L.T
    g = rng.chisquare(df, size=(nsim, 1)) / df
    Z = Z / np.sqrt(g)
    ranks = Z.argsort(axis=1).argsort(axis=1)
    q = (ranks * 5) // N
    return np.stack([(q == k).mean(axis=0) for k in range(5)], axis=1)

def zs(x):
    m = np.nanmean(x); s = np.nanstd(x)
    return np.nan_to_num((x - m) / (s + 1e-12))

def rk(x):
    r = pd.Series(x).rank(pct=True).values - 0.5
    return np.nan_to_num(r)

FEATS = ['lv20','lv60','lv250','beta','ivol','m5','m20','m60','m120','m250','dd','mc1','mc2','mc3','mc4','mc5','rv20','rm20','rm250','rbeta']

def features_at(lr, t, nsim=4000, seed=0):
    """lr: T x N array of daily log returns (NaN ok). Features using rows <= t (inclusive). Returns (F [N x nf], S cov, sd)."""
    R = lr[max(0, t - 499):t + 1]
    S, sd = cov_est(R)
    P = mc_probs(S, nsim=nsim, seed=seed)
    def vol(k):
        x = lr[max(0, t - k + 1):t + 1]
        v = np.sqrt(np.nanmean(x ** 2, axis=0))
        cnt = (~np.isnan(x)).sum(0)
        return np.where((cnt >= min(k, 10)) & (v > 0), v, np.nan)
    def mom(k):
        x = lr[max(0, t - k + 1):t + 1]
        return np.nansum(x, axis=0)
    v20, v60, v250 = vol(20), vol(60), vol(250)
    v60 = np.where(np.isnan(v60), sd, v60); v250 = np.where(np.isnan(v250), v60, v250); v20 = np.where(np.isnan(v20), v60, v20)
    X = np.nan_to_num(lr[max(0, t - 249):t + 1])
    mkt = X.mean(axis=1)
    beta = (X * mkt[:, None]).sum(0) / ((mkt ** 2).sum() + 1e-12)
    res = X - beta[None, :] * mkt[:, None]
    ivol = np.sqrt((res ** 2).mean(0)) + 1e-6
    cum = np.cumsum(X, axis=0); dd = cum[-1] - cum.max(axis=0)
    m5, m20, m60, m120, m250 = [mom(k) for k in (5, 20, 60, 120, 250)]
    F = np.stack([zs(np.log(v20)), zs(np.log(v60)), zs(np.log(v250)), zs(beta), zs(np.log(ivol)),
                  zs(m5 / v60), zs(m20 / v60), zs(m60 / v60), zs(m120 / v250), zs(m250 / v250), zs(dd / v250),
                  P[:, 0], P[:, 1], P[:, 2], P[:, 3], P[:, 4],
                  rk(v20), rk(m20), rk(m250), rk(beta)], axis=1)
    return F, S, sd

def quintile_onehot_cum(fr):
    """fr: forward returns for N assets (NaN -> excluded). Returns N x 5 class-membership probabilities handling ties, NaN rows for missing."""
    N = len(fr); Y = np.full((N, 5), np.nan)
    ok = ~np.isnan(fr); n = ok.sum()
    if n < 10: return Y
    r = pd.Series(fr[ok]).rank(method='first').values - 1
    q = np.minimum((r * 5 // n).astype(int), 4)
    Yk = np.zeros((n, 5)); Yk[np.arange(n), q] = 1
    Y[ok] = Yk
    return Y

def rps(P, Y):
    return (((np.cumsum(P, 1) - np.cumsum(Y, 1)) ** 2).sum(1) / 5)

RISK = [FEATS.index(f) for f in ['lv20','lv60','lv250','beta','ivol','mc1','mc2','mc3','mc4','mc5','rv20','rbeta']]

def make_mlp(nin, hid=64, drop=0.5):
    import torch.nn as nn
    return nn.Sequential(nn.Linear(nin, hid), nn.GELU(), nn.Dropout(drop), nn.Linear(hid, hid), nn.GELU(), nn.Dropout(drop), nn.Linear(hid, 5))

def hist_probs(lr, t, win=500, H=20):
    """Empirical quintile frequencies of each asset in demeaned overlapping H-day returns over the last `win` days (rows <= t)."""
    N = lr.shape[1]
    lo = max(0, t - win - H)
    X0 = np.nan_to_num(lr[lo:t + 1]); C = np.vstack([np.zeros((1, N)), np.cumsum(X0, 0)])
    n = X0.shape[0]
    ends = np.arange(max(H, n - win + H) - 1, n)
    R = C[ends + 1] - C[ends + 1 - H]; R = R - R.mean(0, keepdims=True)
    q = (R.argsort(1).argsort(1) * 5) // N
    return 0.9 * np.stack([(q == k).mean(0) for k in range(5)], 1) + 0.02

def market_state(lr, t):
    """Date-level market-state features (same for all assets): vol regime, 60d/250d market return, cross-sectional dispersion."""
    W = lr[max(0, t - 249):t + 1]; X0 = np.nan_to_num(W); mkt = X0.mean(1)
    v20, v250 = mkt[-20:].std() + 1e-12, mkt.std() + 1e-12
    disp = np.nanstd(np.nansum(W[-20:], axis=0)) + 1e-12
    return np.array([np.log(v20 / v250), mkt[-60:].sum() / (v250 * np.sqrt(60)), mkt.sum() / (v250 * np.sqrt(250)), np.log(disp / (v250 * np.sqrt(20)))])
