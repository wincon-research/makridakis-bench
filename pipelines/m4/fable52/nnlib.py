import numpy as np, torch, torch.nn as nn

CFG = {
    'YEARLY':    dict(L=12,  W=24,  steps=6000),
    'QUARTERLY': dict(L=24,  W=40,  steps=6000),
    'MONTHLY':   dict(L=48,  W=90,  steps=8000),
    'WEEKLY':    dict(L=52,  W=260, steps=2500),
    'DAILY':     dict(L=42,  W=280, steps=3000),
    'HOURLY':    dict(L=336, W=336, steps=2500),
}
CATS = ['Demographic', 'Finance', 'Industry', 'Macro', 'Micro', 'Other']
def cat_id(c):
    return CATS.index(c) + 1 if c in CATS else 0

class Block(nn.Module):
    def __init__(s, din, width, L, h, nl=3):
        super().__init__()
        layers = []; d = din
        for _ in range(nl):
            layers += [nn.Linear(d, width), nn.ReLU()]; d = width
        s.fc = nn.Sequential(*layers); s.b = nn.Linear(width, L); s.f = nn.Linear(width, h)
    def forward(s, x):
        z = s.fc(x); return s.b(z), s.f(z)

class Net(nn.Module):
    def __init__(s, L, h, width=512, nblocks=6, emb=8):
        super().__init__()
        s.L = L; s.h = h
        s.emb = nn.Embedding(len(CATS) + 1, emb)
        s.blocks = nn.ModuleList([Block(2 * L + emb, width, L, h) for _ in range(nblocks)])
    def forward(s, x, mask, cat):
        e = s.emb(cat); res = x; fc = x[:, -1:].expand(-1, s.h)
        for blk in s.blocks:
            b, f = blk(torch.cat([res, mask, e], 1))
            res = (res - b) * mask; fc = fc + f
        return fc

def build_tensor(ys, T):
    """right-aligned [ns,T] array + lengths (capped to T)"""
    ns = len(ys); Y = np.zeros((ns, T), dtype=np.float32); n = np.zeros(ns, dtype=np.int64)
    for i, y in enumerate(ys):
        k = min(len(y), T); n[i] = k
        if k: Y[i, T - k:] = y[len(y) - k:]
    return Y, n

def make_input(Y, n, L):
    """Y [B,T] right-aligned torch, last L columns are the input. returns x scaled, mask, scale"""
    T = Y.shape[1]
    x = Y[:, T - L:]
    col = torch.arange(T - L, T, device=Y.device)[None, :]
    mask = (col >= (T - n)[:, None]).float()
    scale = (x.abs() * mask).sum(1) / mask.sum(1).clamp(min=1)
    scale = scale.clamp(min=1e-6)
    return x / scale[:, None] * mask, mask, scale

@torch.no_grad()
def predict(model, ys, cats, L, dev, bs=8192):
    Y, n = build_tensor(ys, L)
    out = []
    for i in range(0, len(ys), bs):
        Yb = torch.from_numpy(Y[i:i + bs]).to(dev); nb = torch.from_numpy(n[i:i + bs]).to(dev)
        cb = torch.from_numpy(cats[i:i + bs]).to(dev)
        x, mask, scale = make_input(Yb, nb, L)
        out.append((model(x, mask, cb) * scale[:, None]).double().cpu().numpy())
    return np.concatenate(out)
