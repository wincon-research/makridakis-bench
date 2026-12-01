import numpy as np, torch, torch.nn as nn
from base import deseason
CFG = {12: dict(L=36), 4: dict(L=16), 1: dict(L=8)}

def prep(y, m, use_des=True):
    y = np.asarray(y, float)
    if use_des and m > 1:
        yd, idx = deseason(y, m)
    else:
        yd, idx = y, np.ones(max(m, 1))
    return yd, idx

def enc(yd, t, L):
    """features from yd[:t]"""
    w = yd[max(0, t - L):t]
    sc = max(abs(w[-1]), 1e-3 * np.mean(np.abs(w)), 1e-8)
    x = np.zeros(L); mk = np.zeros(L)
    x[L - len(w):] = np.clip(np.log(np.maximum(w, 1e-9) / sc), -4, 4); mk[L - len(w):] = 1.0
    return x, mk, sc, 0.0

def windows(recs, m, h, L, minlen):
    X = []; Y = []; M = []; B = []
    for r in recs:
        yd, idx = prep(r['y'], m)
        n = len(yd)
        for t in range(minlen, n):
            x, mk, sc, last = enc(yd, t, L)
            tgt = np.zeros(h); tm = np.zeros(h)
            k = min(h, n - t)
            tgt[:k] = yd[t:t + k] / sc; tm[:k] = 1.0
            X.append(np.r_[x, mk, min(t, 150) / 100.0]); Y.append(tgt); M.append(tm); B.append(last)
    return [np.asarray(a, np.float32) for a in (X, Y, M, B)]

class Net(nn.Module):
    def __init__(s, din, h, w=256, p=0.1):
        super().__init__()
        s.f = nn.Sequential(nn.Linear(din, w), nn.ReLU(), nn.Dropout(p), nn.Linear(w, w), nn.ReLU(), nn.Dropout(p), nn.Linear(w, w), nn.ReLU(), nn.Linear(w, h))
    def forward(s, x, last):
        return torch.exp(torch.clamp(s.f(x), -4, 4))

def train(recs, m, h, seeds=(0, 1, 2), steps=1500, dev='cuda', loss='mape', w=256, lr=1e-3, wd=1e-4):
    L = CFG.get(m, dict(L=max(8, 2 * m)))['L']
    minlen = max(3, min(m + 2, 6))
    X, Y, M, B = windows(recs, m, h, L, minlen)
    if len(X) < 50: return None
    X, Y, M, B = [torch.tensor(a, device=dev) for a in (X, Y, M, B)]
    states = []
    for sd in seeds:
        torch.manual_seed(sd)
        net = Net(X.shape[1], h, w).to(dev)
        opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=wd)
        sch = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps)
        net.train()
        for it in range(steps):
            ix = torch.randint(0, len(X), (1024,), device=dev)
            p = net(X[ix], B[ix]); y = Y[ix]; mk = M[ix]
            if loss == 'mape':
                e = (p - y).abs() / y.abs().clamp_min(1e-3)
            else:
                e = (torch.log(p) - torch.log(y.clamp_min(1e-4))).abs()
            l = (e * mk).sum() / mk.sum()
            opt.zero_grad(); l.backward(); opt.step(); sch.step()
        states.append({k: v.detach().cpu() for k, v in net.state_dict().items()})
    return dict(m=m, h=h, L=L, w=w, din=X.shape[1], states=states)

def predict(recs, pack, dev='cpu'):
    """recs with y; returns list of arrays length pack['h']"""
    m, h, L = pack['m'], pack['h'], pack['L']
    X = []; B = []; S = []; SI = []
    for r in recs:
        yd, idx = prep(r['y'], m); n = len(yd)
        x, mk, sc, last = enc(yd, n, L)
        X.append(np.r_[x, mk, min(n, 150) / 100.0]); B.append(last); S.append(sc)
        SI.append(idx[(n + np.arange(h)) % len(idx)])
    X = torch.tensor(np.asarray(X, np.float32), device=dev); B = torch.tensor(np.asarray(B, np.float32), device=dev)
    P = 0
    with torch.no_grad():
        for st in pack['states']:
            net = Net(pack['din'], h, pack['w']).to(dev); net.load_state_dict(st); net.eval()
            P = P + net(X, B).cpu().numpy().astype(float)
    P = P / len(pack['states'])
    return [P[i] * S[i] * SI[i] for i in range(len(recs))]
