import numpy as np, torch, torch.nn as nn
LAGS = {'MONTHLY': 36, 'QUARTERLY': 16, 'YEARLY': 10}
def win(y, L, h, m, train):
    X, Y, S = [], [], []
    n = len(y)
    ends = range(3, n-h+1) if train else [n]
    for e in ends:
        w = y[max(0, e-L):e]; sc = np.mean(y[max(0, e-max(m, 3)):e])
        if sc <= 0: sc = max(np.abs(w).mean(), 1e-3)
        x = np.full(L, w[0]/sc); x[L-len(w):] = w/sc
        X.append(np.r_[x, min(len(w), L)/L]); S.append(sc)
        if train: Y.append(y[e:e+h]/sc)
    return X, Y, S
def fit_predict(train_series, pred_series, freq, h, m, seeds=(0,1,2), epochs=300, dev='cuda'):
    L = LAGS[freq]; X, Y = [], []
    for y in train_series:
        x, t, _ = win(np.asarray(y, float), L, h, m, True); X += x; Y += t
    X = torch.tensor(np.array(X), dtype=torch.float32, device=dev); Y = torch.tensor(np.array(Y), dtype=torch.float32, device=dev)
    keep = (Y.abs().max(1).values < 20) & (X.abs().max(1).values < 20)
    X, Y = X[keep], Y[keep]
    Xp, Sp = [], []
    for y in pred_series:
        x, _, s = win(np.asarray(y, float), L, h, m, False); Xp += x; Sp += s
    Xp = torch.tensor(np.array(Xp), dtype=torch.float32, device=dev)
    preds = []
    for sd in seeds:
        torch.manual_seed(sd)
        net = nn.Sequential(nn.Linear(L+1, 256), nn.ReLU(), nn.Linear(256, 256), nn.ReLU(), nn.Linear(256, 256), nn.ReLU(), nn.Linear(256, h)).to(dev)
        opt = torch.optim.Adam(net.parameters(), 1e-3)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
        n = len(X); bs = 1024
        for ep in range(epochs):
            perm = torch.randperm(n, device=dev)
            for i in range(0, n, bs):
                idx = perm[i:i+bs]; xb = X[idx]; yb = Y[idx]
                p = net(xb) + xb[:, L-1:L]
                loss = ((p-yb).abs()/yb.abs().clamp(min=1e-2)).mean()
                opt.zero_grad(); loss.backward(); opt.step()
            sched.step()
        with torch.no_grad(): preds.append((net(Xp) + Xp[:, L-1:L]).cpu().numpy())
    return np.median(np.array(preds), 0) * np.array(Sp)[:, None]
