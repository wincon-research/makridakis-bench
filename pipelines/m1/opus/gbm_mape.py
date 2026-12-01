import json, numpy as np, lightgbm as lgb
LAGS = {'MONTHLY': 36, 'QUARTERLY': 16, 'YEARLY': 8}
def make_windows(y, L, h, m, train=True):
    # returns X rows (normalized lags, padded with nan) and targets
    X, Y = [], []
    n = len(y)
    ends = range(max(3, n - 60*1 if False else 3), n - h + 1) if train else [n]
    for e in ends:
        w = y[max(0, e-L):e]
        sc = np.mean(y[max(0, e-m if m>1 else e-3):e]) if True else 1
        sc = np.mean(y[max(0,e-max(m,3)):e])
        if sc <= 0: continue
        x = np.full(L, np.nan); x[L-len(w):] = w/sc
        feats = np.r_[x, len(w), e % m if m > 1 else 0]
        X.append(feats)
        if train: Y.append(y[e:e+h]/sc)
        else: Y.append(sc)
    return X, Y
def fit_predict(train_series, pred_series, freq, h, m, seed=0):
    L = LAGS[freq]
    X, Y = [], []
    for y in train_series:
        x, t = make_windows(np.asarray(y, float), L, h, m, True); X += x; Y += t
    X = np.array(X); Y = np.array(Y)
    P = []
    Xp, S = [], []
    for y in pred_series:
        x, s = make_windows(np.asarray(y, float), L, h, m, False); 
        if len(x)==0: x=[np.r_[np.full(L,np.nan),0,0]]; s=[1.0]
        Xp += x; S += s
    Xp = np.array(Xp); S = np.array(S)
    out = np.zeros((len(Xp), h))
    for k in range(h):
        yk = Y[:, k]; ok = np.isfinite(yk)
        mdl = lgb.LGBMRegressor(n_estimators=300, learning_rate=0.05, num_leaves=31, min_child_samples=20, subsample=0.8, subsample_freq=1, colsample_bytree=0.8, objective='l1', verbose=-1, seed=seed, n_jobs=8)
        tk = np.clip(yk[ok], 1e-2, None); mdl.fit(X[ok], tk, sample_weight=1.0/tk)
        out[:, k] = mdl.predict(Xp)
    return out * S[:, None]
