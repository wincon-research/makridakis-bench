"""Global multi-series ML forecasters (LightGBM + PyTorch MLP), direct-horizon."""
import math, os, json
import numpy as np

LAGS = [1,2,3,4,5,6,7,8,9,10,11,12,13,14,18,24]
HMAX = 18

def scale_of(y):
    s = float(np.mean(np.abs(y)))
    return s if s > 1e-8 else 1.0

def feat_vec(z, t, hstep, m):
    """features at time t (0-based, z[t] known) for predicting z[t+hstep]."""
    n = len(z)
    f = []
    for L in LAGS:
        f.append(z[t-L] if t-L >= 0 else 0.0)
    f.append(float(np.mean(z[max(0,t-2):t+1])))
    f.append(float(np.mean(z[max(0,t-5):t+1])))
    f.append(float(np.mean(z[max(0,t-11):t+1])))
    seg = z[max(0,t-11):t+1]
    f.append(float(np.std(seg)) if len(seg) > 1 else 0.0)
    f.append(float(z[t] - z[t-1]) if t >= 1 else 0.0)
    f.append(float(z[t] - z[t-m]) if t >= m else 0.0)
    pos = (t % m) / m
    f.append(math.sin(2*math.pi*pos)); f.append(math.cos(2*math.pi*pos))
    f.append(float(hstep)); f.append(float(hstep)/HMAX)
    f.append(float(hstep)/m)
    # season-dummy interaction: lag at same seasonal position
    f.append(z[t-(hstep % m)] if t-(hstep % m) >= 0 else 0.0)
    return np.asarray(f, float)

def build_windows(series, hmax=HMAX, m=12, min_hist=26):
    X, Y = [], []
    for rec in series:
        z = rec['z']; n = len(z)
        for t in range(min_hist - 1, n - 1):
            for hs in range(1, min(hmax, n - 1 - t) + 1):
                X.append(feat_vec(z, t, hs, m))
                Y.append(z[t + hs])
    return np.asarray(X, float), np.asarray(Y, float)

def forecast_series_ml(model, rec, h, m, kind):
    z = rec['z']; n = len(z); s = rec['scale']
    X = np.vstack([feat_vec(z, n - 1, hs, m) for hs in range(1, h + 1)])
    pred = model.predict(X)
    pred = np.asarray(pred, float)
    return np.maximum(pred * s, 0.0)

def prep(series):
    out = []
    for rec in series:
        y = np.asarray(rec['y'], float)
        s = scale_of(y)
        out.append({'series_id': rec['series_id'], 'y': y, 'z': y / s, 'scale': s,
                    'h': rec['h'], 'm': rec['m']})
    return out

def train_lgb(X, Y, n_est=1200, lr=0.04, seed=0):
    import lightgbm as lgb
    params = dict(objective='huber', metric='mae', n_estimators=n_est, learning_rate=lr,
                  num_leaves=31, min_data_in_leaf=25, feature_fraction=0.9,
                  bagging_fraction=0.9, bagging_freq=1, seed=seed, deterministic=True,
                  force_row_wise=True, num_threads=8, verbose=-1)
    mdl = lgb.LGBMRegressor(**params)
    mdl.fit(X, Y)
    return mdl

def train_mlp(X, Y, epochs=60, seed=0, hidden=256, lr=1e-3, batch=4096, device=None):
    import torch
    import torch.nn as nn
    torch.manual_seed(seed); np.random.seed(seed)
    if device is None:
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
    mu = X.mean(0); sd = X.std(0) + 1e-6
    Xn = (X - mu) / sd
    Xt = torch.from_numpy(Xn).float(); Yt = torch.from_numpy(Y).float().unsqueeze(1)
    ds = torch.utils.data.TensorDataset(Xt, Yt)
    dl = torch.utils.data.DataLoader(ds, batch_size=batch, shuffle=True,
                                     generator=torch.Generator().manual_seed(seed))
    net = nn.Sequential(nn.Linear(X.shape[1], hidden), nn.ReLU(), nn.Dropout(0.1),
                        nn.Linear(hidden, hidden), nn.ReLU(), nn.Dropout(0.1),
                        nn.Linear(hidden, 1)).to(device)
    opt = torch.optim.Adam(net.parameters(), lr=lr, weight_decay=1e-5)
    lossf = nn.SmoothL1Loss()
    net.train()
    for ep in range(epochs):
        for xb, yb in dl:
            xb = xb.to(device); yb = yb.to(device)
            opt.zero_grad(); loss = lossf(net(xb), yb); loss.backward(); opt.step()
    net.eval()
    class Wrap:
        pass
    w = Wrap(); w.net = net; w.mu = mu; w.sd = sd; w.device = device
    return w

def mlp_predict(w, X):
    import torch
    Xn = (X - w.mu) / w.sd
    with torch.no_grad():
        t = torch.from_numpy(Xn).float().to(w.device)
        return w.net(t).cpu().numpy().ravel()

def train_mlp_simple(X, Y, epochs=60, seed=0, hidden=256, lr=1e-3, batch=4096, device=None):
    w = train_mlp(X, Y, epochs, seed, hidden, lr, batch, device)
    class M:
        def predict(self, Xq):
            return mlp_predict(w, Xq)
    m = M(); m.wrap = w
    return m
