import numpy as np
LL = {'YEARLY': 12, 'QUARTERLY': 16, 'MONTHLY': 36, 'WEEKLY': 26, 'DAILY': 28, 'HOURLY': 168}
def feats(ys, cats, L):
    ns = len(ys); X = np.full((ns, L), np.nan); n = np.zeros(ns)
    for i, y in enumerate(ys):
        k = min(len(y), L); n[i] = len(y)
        if k: X[i, L - k:] = y[len(y) - k:]
    scale = np.nanmean(np.abs(X), axis=1); scale = np.where(scale > 1e-6, scale, 1e-6)
    Xs = X / scale[:, None]
    last = Xs[:, -1].copy()
    extra = np.stack([np.minimum(n, 10 * L), cats.astype(float), np.nanstd(Xs, axis=1),
                      np.nanmean(Xs[:, L // 2:], axis=1) - np.nanmean(Xs[:, :L // 2 + 1], axis=1)], 1)
    return np.concatenate([Xs, extra], 1), scale, last
