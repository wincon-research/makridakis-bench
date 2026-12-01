import numpy as np, pandas as pd, torch, torch.nn as nn
H = 20
def rps(P, y):
    C = np.cumsum(P, 1); O = np.cumsum(np.eye(5)[y], 1)
    return ((C - O) ** 2).sum(1).mean() / 5
def prep(X):
    Z = X.copy()
    for c in Z.columns:
        if c.startswith('rk_'): Z[c] = Z[c].fillna(0.5)
    Z['nobs'] = np.minimum(Z['nobs'], 300) / 300
    Z = Z[[c for c in Z.columns if c.startswith('rk_') or c in ('nobs', 'mkt_r21', 'mkt_v21')]]
    return Z.fillna(0).values.astype(np.float32)
def train_mlp(Xtr, ytr, seed=0, epochs=30, hid=64, drop=0.3, wd=1e-3, lr=1e-3):
    torch.manual_seed(seed); dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    m = nn.Sequential(nn.Linear(Xtr.shape[1], hid), nn.ReLU(), nn.Dropout(drop), nn.Linear(hid, hid), nn.ReLU(), nn.Dropout(drop), nn.Linear(hid, 5)).to(dev)
    opt = torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=wd)
    xt = torch.tensor(Xtr).to(dev); yt = torch.tensor(ytr).long().to(dev)
    n = len(xt)
    for ep in range(epochs):
        m.train(); perm = torch.randperm(n, device=dev)
        for i in range(0, n, 256):
            idx = perm[i:i+256]; opt.zero_grad()
            loss = nn.functional.cross_entropy(m(xt[idx]), yt[idx]); loss.backward(); opt.step()
    m.eval(); return m
def pred_mlp(m, Xv):
    dev = next(m.parameters()).device
    with torch.no_grad(): return torch.softmax(m(torch.tensor(Xv).to(dev)), 1).cpu().numpy()
def tilt_table(col_vals, y, nb=5):
    b = np.minimum((np.nan_to_num(col_vals, nan=0.5) * nb).astype(int), nb - 1)
    tab = np.array([np.bincount(y[b == k], minlength=5) + 1 for k in range(nb)]); return tab / tab.sum(1, keepdims=True)
def tilt_pred(tab, col_vals, nb=5):
    b = np.minimum((np.nan_to_num(col_vals, nan=0.5) * nb).astype(int), nb - 1); return tab[b]
