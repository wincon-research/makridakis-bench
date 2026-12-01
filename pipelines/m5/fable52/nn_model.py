import json, os, numpy as np, torch, torch.nn as nn
NN_CATS = ['h', 'wday', 'month', 'ev1', 'evt1', 'ev2', 'ev1_next', 'ev1_prev', 'dept_id', 'cat_id', 'store_id', 'state_id']

class MLP(nn.Module):
    def __init__(self, n_num, cards, hid=(768, 384, 192), p=0.1):
        super().__init__()
        self.embs = nn.ModuleList([nn.Embedding(cn, min(16, (cn + 1) // 2 + 1)) for cn in cards])
        din = n_num + sum(e.embedding_dim for e in self.embs)
        layers = []
        for hsz in hid:
            layers += [nn.Linear(din, hsz), nn.SiLU(), nn.Dropout(p)]
            din = hsz
        self.body = nn.Sequential(*layers)
        self.out = nn.Linear(din, 1)
    def forward(self, xn, xc, off):
        z = torch.cat([xn] + [e(xc[:, k]) for k, e in enumerate(self.embs)], 1)
        return self.out(self.body(z)).squeeze(1) + off

def prep(X, names, st=None):
    ci = [names.index(n) for n in NN_CATS]
    ni = [k for k, n in enumerate(names) if n not in NN_CATS or n in ('h', 'wday')]
    Xc = np.nan_to_num(X[:, ci], nan=-1).astype(np.int64) + 1
    Xn = X[:, ni].astype(np.float32)
    miss = np.isnan(Xn)
    Xn = np.where(miss, 0, Xn)
    Xn = np.sign(Xn) * np.log1p(np.abs(Xn))
    if st is None:
        st = dict(mean=Xn.mean(0).tolist(), std=(Xn.std(0) + 1e-6).tolist(), cards=(Xc.max(0) + 2).tolist())
    Xn = (Xn - np.asarray(st['mean'], np.float32)) / np.asarray(st['std'], np.float32)
    Xn = np.clip(Xn, -8, 8)
    Xc = np.minimum(Xc, np.asarray(st['cards']) - 1)
    off = np.log(np.nan_to_num(X[:, names.index('rm28')]) * 0.5 + np.nan_to_num(X[:, names.index('wm8')]) * 0.5 + 0.05).astype(np.float32)
    return Xn, Xc, off, st

def nn_predict(c, model_dir, cfg, feats):
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    st = json.load(open(os.path.join(model_dir, 'nn_stats.json')))
    N, T, H = c['N'], c['T'], c['H']
    out = np.zeros((N, H), np.float32)
    ii = np.arange(N)
    models = []
    for mf in cfg['nn_models']:
        m = MLP(len(st['mean']), st['cards']).to(dev)
        m.load_state_dict(torch.load(os.path.join(model_dir, mf), map_location=dev))
        m.eval(); models.append(m)
    with torch.no_grad():
        for h in range(1, H + 1):
            X, names = feats(c, ii, np.full(N, T - 1), np.full(N, T - 1 + h))
            Xn, Xc, off, _ = prep(X, names, st)
            Xn, Xc, off = torch.from_numpy(Xn).to(dev), torch.from_numpy(Xc).to(dev), torch.from_numpy(off).to(dev)
            p = 0
            for m in models:
                p = p + torch.exp(torch.clamp(m(Xn, Xc, off), -10, 10))
            out[:, h - 1] = (p / len(models)).cpu().numpy()
    return out
