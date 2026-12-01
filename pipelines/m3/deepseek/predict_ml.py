"""Inference for fitted global ML models (LightGBM per frequency group, GRU)."""
import os
import numpy as np

FREQS = ["MONTHLY", "QUARTERLY", "YEARLY", "OTHER"]
CATS = ["MICRO", "MACRO", "INDUSTRY", "DEMOGRAPHIC", "FINANCE", "OTHER"]
EPS = 1e-6
L = 26


def _fidx(f):
    return FREQS.index(f) if f in FREQS else 3


def _cidx(c):
    return CATS.index(c) if c in CATS else 5


def ml_rows(series):
    """Return feature matrix, nn sequences and meta for all series x horizon rows."""
    import sys
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from common import feats
    X, S, M, meta, sj = [], [], [], [], []
    for gi, r in enumerate(series):
        y = np.asarray(r["y"], float)
        h = int(r["horizon"])
        s = max(1, int(r.get("season_length") or 1))
        t = len(y) - 1
        yt = max(y[t], np.finfo(float).eps)
        n = min(t, L)
        seq = np.zeros(L, np.float32)
        msk = np.zeros(L, np.float32)
        if n > 0:
            seq[:n] = np.log(np.maximum(y[t - n:t][::-1], EPS) / yt)
            msk[:n] = 1.0
        for j in range(1, h + 1):
            X.append(feats(y, t, s, r["frequency"], r["category"], h, j))
            S.append(seq)
            M.append(msk)
            meta.append([_fidx(r["frequency"]), _cidx(r["category"]),
                         np.log1p(s) / 3.0, j / 18.0, np.log1p(t) / 5.0, n / L])
            sj.append((gi, j))
    return (np.asarray(X, np.float32), np.asarray(S, np.float32),
            np.asarray(M, np.float32), np.asarray(meta, np.float32), sj)


def predict_all(series, model_dir=None):
    """Return (gbm, nn) arrays of shape (n_series, 18), nan where absent, or (None, None)."""
    model_dir = model_dir or os.path.join(os.path.dirname(os.path.abspath(__file__)), "models")
    gp = [os.path.join(model_dir, f"gbm_{i}.txt") for i in range(4)]
    import glob
    nn_paths = sorted(glob.glob(os.path.join(model_dir, "nn_*.pt")))
    npth = os.path.join(model_dir, "nn.pt")
    if not nn_paths and os.path.exists(npth):
        nn_paths = [npth]
    if not any(os.path.exists(p) for p in gp) and not nn_paths:
        return None, None
    X, S, M, meta, sj = ml_rows(series)
    levels = np.array([np.asarray(r["y"], float)[-1] for r in series])
    freqs = np.array([_fidx(r["frequency"]) for r in series])
    fi_row = np.array([freqs[g] for g, j in sj])
    gpred = np.full((len(series), 18), np.nan)
    npred = np.full((len(series), 18), np.nan)
    if all(os.path.exists(p) for p in gp):
        try:
            import lightgbm as lgb
            for fi in range(4):
                m = fi_row == fi
                if not m.any():
                    continue
                b = lgb.Booster(model_file=gp[fi])
                logr = b.predict(X[m])
                rows = np.where(m)[0]
                for k, rr in enumerate(rows):
                    gi, j = sj[rr]
                    gpred[gi, j - 1] = levels[gi] * np.exp(np.clip(logr[k], -3, 3))
        except Exception as e:
            print("gbm inference failed:", e)
    if nn_paths:
        try:
            import torch
            import torch.nn as nn
            torch.set_num_threads(4)

            class Net(nn.Module):
                def __init__(self, hidden=160):
                    super().__init__()
                    self.gru = nn.GRU(2, hidden, batch_first=True, num_layers=1)
                    self.head = nn.Sequential(
                        nn.Linear(hidden + 6, hidden), nn.SiLU(),
                        nn.Linear(hidden, hidden // 2), nn.SiLU(),
                        nn.Linear(hidden // 2, 1))

                def forward(self, s, m, meta):
                    x = torch.stack([s * m, m], dim=-1)
                    out, _ = self.gru(x)
                    return self.head(torch.cat([out[:, -1, :], meta], dim=-1)).squeeze(-1)

            logr = np.zeros(len(X))
            for pth in nn_paths:
                model = Net()
                model.load_state_dict(torch.load(pth, map_location="cpu"))
                model.eval()
                outs = []
                with torch.no_grad():
                    for i in range(0, len(X), 8192):
                        outs.append(model(torch.tensor(S[i:i + 8192]),
                                          torch.tensor(M[i:i + 8192]),
                                          torch.tensor(meta[i:i + 8192])).numpy())
                logr += np.concatenate(outs)
            logr /= len(nn_paths)
            for k in range(len(sj)):
                gi, j = sj[k]
                npred[gi, j - 1] = levels[gi] * np.exp(np.clip(logr[k], -3, 3))
        except Exception as e:
            print("nn inference failed:", e)
    return gpred, npred
