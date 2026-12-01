import argparse, json, os, sys, pickle
import numpy as np, pandas as pd, torch, torch.nn as nn
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from feats import load, features_at
from research_util import prep, tilt_pred

def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--input', required=True); ap.add_argument('--output', required=True)
    a = ap.parse_args()
    task = json.load(open(os.path.join(a.input, 'task.json'))); assets = task['assets']; origin = task['origin_id']
    px = load(a.input).reindex(columns=assets)
    F = features_at(px, len(px) - 1).reindex(assets)
    M = pickle.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'model.pkl'), 'rb'))
    Xf = F[M['cols']]; Z = prep(Xf)
    P1 = np.mean([m.predict_proba(Xf.values) for m in M['m1']], 0); P2 = np.mean([m.predict_proba(Z) for m in M['m2']], 0); P3 = np.mean([m.predict_proba(Xf.values) for m in M['m3']], 0)
    Pm = []
    for sd in M['mlps']:
        net = nn.Sequential(nn.Linear(M['nfeat'], 32), nn.ReLU(), nn.Dropout(0.5), nn.Linear(32, 32), nn.ReLU(), nn.Dropout(0.5), nn.Linear(32, 5))
        net.load_state_dict(sd); net.eval()
        with torch.no_grad(): Pm.append(torch.softmax(net(torch.tensor(Z)), 1).numpy())
    Pm = np.mean(Pm, 0)
    vb = ((Xf['rk_v21'].fillna(.5) + Xf['rk_v126'].fillna(.5)) / 2).values; Pt = M['tab'][np.minimum((vb * 10).astype(int), 9)]
    P = 0.9 * Pm + 0.1 * Pt
    # assets with no price data: uniform
    bad = Xf['v21'].isna().values; P[bad] = 0.2
    P = np.clip(P, 1e-6, 1); P = P / P.sum(1, keepdims=True)
    n = len(assets)
    eq = (P1 + P2) / 2 @ np.arange(5); eq[bad] = np.inf
    r = pd.Series(-eq).rank(pct=True).values; w = ((r > 0.7) & ~bad).astype(float)
    if w.sum() == 0: w = (~bad).astype(float)
    w = w / w.sum()
    rows = [[origin, s] + [f'{x:.10f}' for x in P[i]] + [f'{w[i]:.10f}'] for i, s in enumerate(assets)]
    pd.DataFrame(rows, columns=['origin_id', 'series_id', 'p1', 'p2', 'p3', 'p4', 'p5', 'weight']).to_csv(a.output, index=False)

if __name__ == '__main__':
    main()
