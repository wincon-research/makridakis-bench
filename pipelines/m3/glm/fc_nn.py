import time, numpy as np, sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch, torch.nn as nn
from common import smape_vec
device = 'cuda' if torch.cuda.is_available() else 'cpu'
FREQ_MAP = {'YEARLY':0,'QUARTERLY':1,'MONTHLY':2,'OTHER':3}
CAT_MAP = {'MICRO':0,'MACRO':1,'DEMOGRAPHIC':2,'INDUSTRY':3,'FINANCE':4,'OTHER':5}
W = 48
MAXH = 18

def windowify(y, m, h, cap=None):
    n = len(y)
    if n < h + 6:
        return
    lim = n - 2 * h if cap is None else cap
    start = min(W, lim)
    step = max(1, m // 2)
    while start >= 10:
        yield start
        start -= step

def make_sample(y, m, start, W=W):
    hist = y[:start]
    L = len(hist)
    lvl = float(np.mean(hist[-min(12, L):])) or 1.0
    w = np.zeros(W)
    hnorm = [v / lvl for v in hist]
    if L >= W:
        w[:] = hnorm[-W:]
    else:
        w[W-L:] = hnorm
        w[:W-L] = hnorm[0]
    return w.astype(np.float32), lvl

def build_all(rows_data):
    Xw, F, C, Mpos, Slen, Y, Hsteps = [], [], [], [], [], [], []
    for y, m, h, fr, cat in rows_data:
        n = len(y)
        if n < h + 11:
            continue
        for start in windowify(y, m, h, cap=n - h):
            w, lvl = make_sample(y, m, start)
            avail = min(h, n - start)
            if avail <= 0: continue
            tgt = np.zeros(MAXH, np.float32)
            tgt[:avail] = np.array(y[start:start+avail]) / lvl
            Xw.append(w); F.append(FREQ_MAP.get(fr, 3)); C.append(CAT_MAP.get(cat, 5))
            Mpos.append((start % m) / max(m, 1)); Slen.append(min(n, 300) / 300.0)
            Y.append(tgt); Hsteps.append(avail)
    return (torch.tensor(np.array(Xw), dtype=torch.float32),
            torch.tensor(np.array(F), dtype=torch.long),
            torch.tensor(np.array(C), dtype=torch.long),
            torch.tensor(np.array(Mpos), dtype=torch.float32),
            torch.tensor(np.array(Slen), dtype=torch.float32),
            torch.tensor(np.array(Y), dtype=torch.float32),
            torch.tensor(np.array(Hsteps), dtype=torch.long))

class Net(nn.Module):
    def __init__(self, hidden=288, nfreq=4, ncat=6):
        super().__init__()
        self.fe = nn.Embedding(nfreq, 8); self.ce = nn.Embedding(ncat, 8)
        inp = W + 8 + 8 + 2
        self.net = nn.Sequential(
            nn.Linear(inp, hidden), nn.GELU(), nn.Dropout(0.1),
            nn.Linear(hidden, hidden), nn.GELU(), nn.Dropout(0.1),
            nn.Linear(hidden, hidden), nn.GELU(), nn.Dropout(0.1),
            nn.Linear(hidden, hidden // 2), nn.GELU(),
            nn.Linear(hidden // 2, MAXH))
    def forward(self, w, f, c, mp, sl):
        z = torch.cat([w, self.fe(f), self.ce(c), mp.unsqueeze(1), sl.unsqueeze(1)], 1)
        return self.net(z)

def train(rows_data, epochs=220, bs=512, lr=3e-3, seed=0, hidden=352, log=False):
    torch.manual_seed(seed); np.random.seed(seed)
    Xw, F, C, Mp, Sl, Y, Hs = build_all(rows_data)
    N = Xw.shape[0]
    if N < 100:
        return None
    net = Net(hidden).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-5)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    mask = (torch.arange(MAXH).unsqueeze(0) < Hs.unsqueeze(1)).float().to(device)
    data = [Xw.to(device), F.to(device), C.to(device), Mp.to(device), Sl.to(device), Y.to(device), mask]
    for ep in range(epochs):
        perm = torch.randperm(N, device=device)
        for i in range(0, N, bs):
            idx = perm[i:i+bs]
            out = net(data[0][idx], data[1][idx], data[2][idx], data[3][idx], data[4][idx])
            yy = data[5][idx]; mk = data[7-1][idx]
            loss = ((out - yy).abs() * mk).sum() / mk.sum().clamp(1)
            opt.zero_grad(); loss.backward(); opt.step()
        sched.step()
    return net

def predict(net, series):
    # series: list of (y, h, m, fr, cat)
    net.eval()
    outs = []
    with torch.no_grad():
        for y, h, m, fr, cat in series:
            w, lvl = make_sample(list(y), m, len(y))
            Xw = torch.tensor(w, dtype=torch.float32).unsqueeze(0).to(device)
            F = torch.tensor([FREQ_MAP.get(fr,3)]).to(device)
            C = torch.tensor([CAT_MAP.get(cat,5)]).to(device)
            Mp = torch.tensor([(len(y) % m) / max(m,1)], dtype=torch.float32).to(device)
            Sl = torch.tensor([min(len(y),300)/300.], dtype=torch.float32).to(device)
            out = net(Xw, F, C, Mp, Sl)[0, :h].cpu().numpy() * lvl
            outs.append(np.maximum(out, 0))
    return outs
