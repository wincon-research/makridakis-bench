"""PyTorch MLP (CUDA) on the tabular feature set; recursive inference.
Usage: python mlp.py --fit val [--epochs 3 --out artifacts/mlp_val.pt]"""
import argparse, os, time
import numpy as np
import torch
import torch.nn as nn
from forecast import load_all, FeatureBuilder, full_feature_matrix, get_categorical_idx
from infer import recursive_forecast

class MLP(nn.Module):
    def __init__(self, d_in, width=512, depth=3, dropout=0.1):
        super().__init__()
        layers = []
        d = d_in
        for i in range(depth):
            layers += [nn.Linear(d, width), nn.ReLU(), nn.Dropout(dropout)]
            d = width
        layers.append(nn.Linear(d, 1))
        self.net = nn.Sequential(*layers)
    def forward(self, x):
        return self.net(x).squeeze(-1)

def build_xy(Yh, price_day, cal, codes, days):
    fb = FeatureBuilder(Yh, price_day, cal, codes)
    Xs, ys = [], []
    CH = 25
    for i in range(0, len(days), CH):
        ch = days[i:i+CH]
        Xs.append(full_feature_matrix(fb, ch).astype(np.float32))
        ys.append(Yh[:, ch].T.reshape(-1).astype(np.float32))
    return fb, np.concatenate(Xs), np.concatenate(ys)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--fit', required=True, choices=['val','final'])
    ap.add_argument('--days', type=int, default=700)
    ap.add_argument('--step', type=int, default=2)
    ap.add_argument('--epochs', type=int, default=3)
    ap.add_argument('--width', type=int, default=512)
    ap.add_argument('--depth', type=int, default=3)
    ap.add_argument('--lr', type=float, default=1e-3)
    ap.add_argument('--batch', type=int, default=32768)
    ap.add_argument('--out', default=None)
    args = ap.parse_args()
    out = args.out or (f'/work/artifacts/mlp_{args.fit}.pt')
    torch.manual_seed(1); np.random.seed(1)
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    D = load_all('/task')
    Y, price_day, cal, codes = D['Y'], D['price_day'], D['cal'], D['codes']
    T_hist = 1913 if args.fit == 'val' else Y.shape[1]
    Yh = Y[:, :T_hist]
    d_end = T_hist - 1
    days = np.arange(max(400, d_end-args.days+1), d_end+1, args.step)
    t0 = time.time()
    fb, X, y = build_xy(Yh, price_day, cal, codes, days)
    print('X', X.shape, round(time.time()-t0,1), 's', flush=True)
    # standardize features
    mu = X.mean(axis=0).astype(np.float32); sd = X.std(axis=0).astype(np.float32) + 1e-6
    X = (X - mu) / sd
    N = Yh.shape[0]
    ds = (Yh[:, -28:] * price_day[:, :T_hist][:, -28:]).sum(axis=1)
    sw = np.clip(np.sqrt(ds/(np.median(ds[ds>0])+1e-8)), 0.1, 30.0).astype(np.float32)
    w = np.tile(sw, len(days))
    n_val = 200000
    Xtr, ytr, wtr = X[:-n_val], y[:-n_val], w[:-n_val]
    Xva, yva = torch.tensor(X[-n_val:]).to(dev), torch.tensor(y[-n_val:]).to(dev)
    model = MLP(X.shape[1], args.width, args.depth).to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    n = Xtr.shape[0]
    rng = np.random.default_rng(1)
    scaler = torch.amp.GradScaler()
    for ep in range(args.epochs):
        perm = rng.permutation(n)
        model.train(); tot = 0.0; cnt = 0
        for i in range(0, n, args.batch):
            idx = perm[i:i+args.batch]
            xb = torch.tensor(Xtr[idx]).to(dev, non_blocking=True)
            yb = torch.tensor(ytr[idx]).to(dev, non_blocking=True)
            wb = torch.tensor(wtr[idx]).to(dev, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast('cuda'):
                pred = model(xb)
                loss = (wb * (pred - yb)**2).mean()
            scaler.scale(loss).backward()
            scaler.step(opt); scaler.update()
            tot += float(loss) * len(idx); cnt += len(idx)
        model.eval()
        with torch.no_grad(), torch.amp.autocast('cuda'):
            pv = model(Xva)
            vloss = float(((pv - yva)**2).mean())
        print(f'ep{ep} train {tot/cnt:.4f} val {vloss:.4f} {round(time.time()-t0,1)}s', flush=True)
    torch.save(dict(state=model.state_dict(), mu=mu, sd=sd, width=args.width, depth=args.depth), out)
    print('saved', out, flush=True)

    if args.fit == 'val':
        from wrmsse import wrmsse
        model.eval()
        def predict_fn(Xm):
            Xn = (Xm - mu) / sd
            with torch.no_grad(), torch.amp.autocast('cuda'):
                return model(torch.tensor(Xn).to(dev)).float().cpu().numpy()
        fb2 = FeatureBuilder(Yh, price_day, cal, codes)
        P = recursive_forecast(fb2, predict_fn, 28)
        tot, lv = wrmsse(Yh, Y[:, T_hist:T_hist+28], np.maximum(P,0), price_day[:, :T_hist], codes)
        print('mlp WRMSSE=', round(tot,6), [round(x,4) for x in lv])
        np.savez('/work/cache/val_preds_mlp.npz', mlp=np.maximum(P,0), Y_true=Y[:, T_hist:T_hist+28])

if __name__ == '__main__':
    main()
