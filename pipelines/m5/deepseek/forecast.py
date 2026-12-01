
import argparse, json, os, sys
import numpy as np
import pandas as pd

EPS = 1e-9


# ---------------------------------------------------------------- data loading

def load_train(path):
    ids, ys, items, depts, cats, stores, states, hors = [], [], [], [], [], [], [], []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            d = json.loads(line)
            ids.append(d["series_id"]); ys.append(d["y"])
            items.append(d["item_id"]); depts.append(d["dept_id"]); cats.append(d["cat_id"])
            stores.append(d["store_id"]); states.append(d["state_id"])
            hors.append(int(d.get("horizon", 28)))
    T = max(len(v) for v in ys); n = len(ys)
    Y = np.zeros((n, T), dtype=np.float32)
    for i, v in enumerate(ys):
        a = np.asarray(v, dtype=np.float64)
        Y[i, :len(a)] = a
    meta = {"series_id": np.array(ids), "item_id": np.array(items), "dept_id": np.array(depts),
            "cat_id": np.array(cats), "store_id": np.array(stores), "state_id": np.array(states)}
    return Y, meta, int(max(hors))


def load_calendar(path):
    cal = pd.read_csv(path, parse_dates=["date"])
    return cal


def build_snap(cal, meta, state_keys):
    L = len(cal)
    st = meta["state_id"]
    out = np.zeros((len(st), L), dtype=np.int8)
    snap_cols = sorted([c for c in cal.columns if str(c).startswith("snap_")])
    for s in np.unique(st):
        col = state_keys.get(str(s)) if state_keys else None
        if col is None or col not in cal.columns:
            col = snap_cols[0] if snap_cols else None
        if col is None:
            continue
        out[st == s, :] = cal[col].values.astype(np.int8)
    return out


def infer_snap_by_day(cal):
    """fallback: snap flag as function of day-of-month, per snap column"""
    day = cal["date"].dt.day.values
    d = {}
    for c in [c for c in cal.columns if str(c).startswith("snap_")]:
        v = cal[c].values
        arr = np.zeros(32, dtype=np.int8)
        for dd in range(1, 32):
            m = day == dd
            if m.sum():
                arr[dd] = int(round(v[m].mean()))
        d[c] = arr
    return d


EV_TYPES = {"": 0, "National": 1, "Cultural": 2, "Religious": 3, "Sporting": 4}


def horizon_calendar(cal, T, H, meta):
    """Return dict of per-day arrays for the forecast window (length H), extending if needed."""
    L = len(cal)
    dates = list(pd.to_datetime(cal["date"].values))
    wd = list(((cal["wday"].values - 1) % 7).astype(np.int64))
    ev = list((cal["event_type_1"].fillna("").map(lambda x: EV_TYPES.get(x, 0)).values * 8
               + cal["event_type_2"].fillna("").map(lambda x: EV_TYPES.get(x, 0)).values).astype(np.int64))
    snap_cols = sorted([c for c in cal.columns if str(c).startswith("snap_")])
    snapvals = {c: list(cal[c].values.astype(np.int64)) for c in snap_cols}
    if len(dates) < T + H:
        daymap = infer_snap_by_day(cal)
        while len(dates) < T + H:
            nd = dates[-1] + pd.Timedelta(days=1)
            dates.append(nd)
            wd.append((nd.weekday() + 2) % 7)   # Sat=0 ... Fri=6 consistent with M5 wday mapping
            ev.append(0)
            for c in snap_cols:
                snapvals[c].append(int(daymap[c][nd.day]))
    idx = np.arange(T, T + H)
    out = {"wd": np.array(wd, dtype=np.int64)[idx], "ev": np.array(ev, dtype=np.int64)[idx]}
    out["snap"] = {c: np.array(v, dtype=np.int64)[idx] for c, v in snapvals.items()}
    return out


# ---------------------------------------------------------------- helpers

def wd_ratio_win(A, n_):
    L = A.shape[1]; seg = A[:, -n_:]
    m = seg.mean(1, keepdims=True)
    idx = np.arange(L - n_, L) % 7
    raw = np.stack([seg[:, idx == d].mean(1) for d in range(7)], 1) / np.maximum(m, EPS)
    return np.where(m > EPS, raw, 1.0)


def agg(A, codes, K):
    A = np.asarray(A)
    out = np.empty((K, A.shape[1]), dtype=np.float64)
    for j in range(A.shape[1]):
        out[:, j] = np.bincount(codes, weights=A[:, j], minlength=K)
    return out


def group_codes(meta, cols):
    if len(cols) == 1:
        u, c = np.unique(meta[cols[0]], return_inverse=True)
    else:
        comb = meta[cols[0]].astype(str) + "|" + meta[cols[1]].astype(str)
        u, c = np.unique(comb, return_inverse=True)
    return c.astype(np.int64), len(u)


def decompose(A, SNAP, EV, W=12, LW=28, lam=0.7, parent_ratio=None, mu_snap=0.0,
              use_snap=True, use_event=True, n_ev=40, trend_p=0.4, decay=None):
    L = A.shape[1]
    n_ = min(7 * W, L)
    sl = slice(L - n_, L)
    seg = A[:, sl]; snp = SNAP[:, sl].astype(np.float64); ev = EV[sl]
    wd = np.arange(L - n_, L) % 7
    r = np.clip(wd_ratio_win(A, n_), 0.2, 4.0)
    if parent_ratio is not None:
        r = np.clip((1 - lam) * r + lam * parent_ratio, 0.2, 4.0)
    rf = r[:, wd]
    nlv = min(LW, L)
    snap_f = np.ones(A.shape[0]); ev_f = np.ones(n_ev)
    if decay is None:
        level = A[:, -nlv:].mean(1, keepdims=True)
    else:
        wdec = np.exp(-np.arange(nlv)[::-1] / float(decay))
        wdec = wdec / wdec.sum()
        level = (A[:, -nlv:] * wdec[None, :]).sum(1, keepdims=True)
    for it in range(2):
        mult = np.ones((A.shape[0], n_), dtype=np.float64)
        if use_snap:
            mult = mult * np.where(snp > 0.5, snap_f[:, None], 1.0)
        if use_event:
            mult = mult * ev_f[ev][None, :]
        base = level * rf * mult
        if use_event:
            num = np.bincount(ev, weights=seg.sum(0), minlength=n_ev)
            den = np.bincount(ev, weights=base.sum(0), minlength=n_ev)
            f = np.where(den > EPS, num / np.maximum(den, EPS), 1.0)
            ev_f = np.clip(f, 0.5, 3.0); ev_f[0] = 1.0
        if use_snap:
            m = snp > 0.5
            num = (seg * m).sum(1); den = (base * m).sum(1)
            f = np.where(den > EPS, num / np.maximum(den, EPS), 1.0)
            f = np.clip(f, 0.5, 2.0)
            if mu_snap > 0:
                wgt = (seg * m).sum(1)
                prior = (f * wgt).sum() / max(wgt.sum(), EPS)
                f = (1 - mu_snap) * f + mu_snap * prior
            snap_f = f
        sl2 = slice(L - nlv, L)
        mult2 = np.ones((A.shape[0], nlv))
        if use_snap:
            mult2 = mult2 * np.where(SNAP[:, sl2] > 0.5, snap_f[:, None], 1.0)
        if use_event:
            mult2 = mult2 * ev_f[EV[sl2]][None, :]
        rf2 = r[:, np.arange(L - nlv, L) % 7]
        level = A[:, sl2].sum(1, keepdims=True) / np.maximum((rf2 * mult2).sum(1, keepdims=True), EPS)
    if trend_p > 0:
        m28 = A[:, -min(28, L):].mean(1, keepdims=True)
        mp = A[:, max(L - 56, 0):max(L - 28, 1)].mean(1, keepdims=True)
        tr = np.clip(np.where(mp > EPS, m28 / np.maximum(mp, EPS), 1.0), 0.75, 1.3)
        level = level * tr ** trend_p
    return level, r, snap_f, ev_f


def forecast_bottom(Y, SNAP, EV, meta, H, W=12, LW=28, lam=0.7, trend_p=0.4,
                    use_snap=True, use_event=True, decay=None, scale=1.0):
    """Y (n,T), SNAP (n,Lcal), EV (Lcal,), meta. Returns F (n,H) and extras."""
    L = Y.shape[1]
    sd_codes, sd_K = group_codes(meta, ["store_id", "dept_id"])
    A_sd = agg(Y, sd_codes, sd_K)
    pr = wd_ratio_win(A_sd, min(7 * W, L))[sd_codes]
    level, r, snap_f, ev_f = decompose(Y, SNAP[:, :L], EV[:L], W=W, LW=LW, lam=lam,
                                       parent_ratio=pr, mu_snap=0.0,
                                       use_snap=use_snap, use_event=use_event, trend_p=trend_p,
                                       decay=decay)
    wd_t = np.arange(L, L + H) % 7
    snap_t = SNAP[:, L:L + H]
    ev_t = EV[L:L + H]
    F = level * r[:, wd_t] * np.where(snap_t > 0.5, snap_f[:, None], 1.0) * ev_f[ev_t][None, :]
    F = F * float(scale)
    F = np.nan_to_num(F, nan=0.0, posinf=0.0, neginf=0.0)
    return np.maximum(F, 0.0), ev_f, snap_f




# ---------------------------------------------------------------- neural ensemble

def nn_forecast(Y, SNAP, EV, meta, H, W=84, n_origins=14, spacing=28, epochs=4,
                hid=64, bs=1024, blend=0.28, seed=0):
    """GRU trained on scaled windows across series; returns (n,H) forecast or None on failure."""
    try:
        import torch
        import torch.nn as nn
    except Exception:
        return None
    try:
        torch.manual_seed(seed)
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        n, L = Y.shape
        EPSN = 1e-6

        def make_samples(o):
            hist = Y[:, o - W + 1:o + 1]
            s = np.maximum(hist[:, -28:].mean(1), EPSN)
            x = np.clip(hist / s[:, None], 0, 10).astype(np.float32)
            snp = SNAP[:, o - W + 1:o + 1].astype(np.float32)
            nz = (hist[:, -28:] > 0).mean(1)
            nzseg = hist > 0
            dsn = np.where(nzseg.any(1), W - 1 - np.argmax(nzseg[:, ::-1], axis=1), 120) / 120.0
            stat = np.stack([np.log1p(s), nz, dsn], 1).astype(np.float32)
            tgt = np.clip(Y[:, o + 1:o + 1 + H] / s[:, None], 0, 20).astype(np.float32)
            snp_h = SNAP[:, o + 1:o + 1 + H].astype(np.float32)
            return x, snp, stat, tgt, s, snp_h

        origins = [o for o in [L - 1 - H - spacing * i for i in range(n_origins)]
                   if o - W + 1 >= 0 and o + H <= L - 1]
        if len(origins) < 2 or L < W + H + 1:
            return None
        Xs, Ss, Ts, Gs, Hs, Wd = [], [], [], [], [], []
        for o in origins:
            x, snp, stat, tgt, s, snp_h = make_samples(o)
            Xs.append(x); Ss.append(snp); Ts.append(stat); Gs.append(tgt); Hs.append(snp_h)
            Wd.append(np.full(x.shape[0], (o + 1) % 7))
        X = np.concatenate(Xs); S = np.concatenate(Ss); ST = np.concatenate(Ts)
        TG = np.concatenate(Gs); SH = np.concatenate(Hs); WD = np.concatenate(Wd)
        del Xs, Ss, Ts, Gs, Hs, Wd
        X_t = torch.tensor(X); S_t = torch.tensor(S); ST_t = torch.tensor(ST)
        TG_t = torch.tensor(TG); SH_t = torch.tensor(SH) > 0.5
        WD_t = torch.zeros(len(WD), 7)
        WD_t[torch.arange(len(WD)), torch.tensor(WD.astype(np.int64))] = 1.0
        del X, S, ST, TG, SH

        class Net(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.gru = torch.nn.GRU(input_size=2, hidden_size=hid, batch_first=True)
                self.head = torch.nn.Sequential(torch.nn.Linear(hid + 3 + H + 7, 192),
                                                torch.nn.ReLU(), torch.nn.Linear(192, H))
            def forward(self, x, snp, stat, snap_h, wd_h):
                h, _ = self.gru(torch.stack([x, snp], -1))
                h = h[:, -1]
                return torch.nn.functional.softplus(
                    self.head(torch.cat([h, stat, snap_h, wd_h], 1))) * 2.0

        model = Net().to(dev)
        opt = torch.optim.Adam(model.parameters(), lr=2e-3)

        lossf = torch.nn.MSELoss()
        ntr = X_t.shape[0]
        for ep in range(epochs):
            perm = torch.randperm(ntr)
            for i in range(0, ntr, bs):
                idx = perm[i:i + bs]
                out = model(X_t[idx].to(dev), S_t[idx].to(dev), ST_t[idx].to(dev),
                            SH_t[idx].to(dev).float(), WD_t[idx].to(dev))
                loss = lossf(out, TG_t[idx].to(dev))
                opt.zero_grad(); loss.backward(); opt.step()

        model.eval()
        with torch.no_grad():
            x, snp, stat, tgt, s, snp_h = make_samples(L - 1)
            wd1 = np.zeros((x.shape[0], 7), dtype=np.float32)
            wd1[:, L % 7] = 1.0
            out = model(torch.tensor(x).to(dev), torch.tensor(snp).to(dev), torch.tensor(stat).to(dev),
                        (torch.tensor(snp_h).to(dev) > 0.5).float(),
                        torch.tensor(wd1).to(dev)).cpu().numpy()
        Fnn = np.maximum(out * s[:, None], 0.0)
        Fnn = np.nan_to_num(Fnn, nan=0.0, posinf=0.0, neginf=0.0)
        return Fnn, blend
    except Exception as e:
        sys.stderr.write("nn_forecast failed: %r\n" % (e,))
        return None



# ---------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", required=True)
    args = ap.parse_args()
    indir = args.input
    with open(os.path.join(indir, "task.json")) as f:
        task = json.load(f)
    origin_id = task.get("origin_id", "origin_0")

    Y, meta, horizon = load_train(os.path.join(indir, "train.jsonl"))
    cal = load_calendar(os.path.join(indir, "calendar.csv"))
    state_keys = {}
    skp = os.path.join(indir, "calendar_state_keys.json")
    if os.path.exists(skp):
        state_keys = json.load(open(skp))
    H = horizon
    T = Y.shape[1]

    hc = horizon_calendar(cal, T, H, meta)
    # snap for history days + horizon
    L = len(cal)
    hist_snap_cols = sorted([c for c in cal.columns if str(c).startswith("snap_")])
    snap_hist = build_snap(cal, meta, state_keys)              # (n, L)
    snap_all = np.zeros((Y.shape[0], max(L, T + H)), dtype=np.int8)
    snap_all[:, :L] = snap_hist
    if snap_all.shape[1] > L:
        # extend with day-of-month rule per state
        for s in np.unique(meta["state_id"]):
            col = state_keys.get(str(s)) if state_keys else None
            if col is None or col not in cal.columns:
                col = hist_snap_cols[0] if hist_snap_cols else None
            if col is None:
                continue
            snap_all[meta["state_id"] == s, L:] = hc["snap"][col][None, :]
    hist_ev = (cal["event_type_1"].fillna("").map(lambda x: EV_TYPES.get(x, 0)).values * 8
               + cal["event_type_2"].fillna("").map(lambda x: EV_TYPES.get(x, 0)).values).astype(np.int64)
    ev_all = np.zeros(max(L, T + H), dtype=np.int64)
    ev_all[:L] = hist_ev
    if ev_all.shape[0] > L:
        ev_all[L:] = hc["ev"]

    F, ev_f, snap_f = forecast_bottom(Y, snap_all, ev_all, meta, H, trend_p=0.5)
    Fnn_list = []
    for sd in (0, 1):
        nnres = nn_forecast(Y, snap_all, ev_all, meta, H, seed=sd)
        if nnres is not None:
            Fnn_list.append(nnres[0])
    if Fnn_list:
        Fnn = np.mean(Fnn_list, axis=0)
        blend = 0.28
        F = (1.0 - blend) * F + blend * Fnn
        F = np.maximum(F, 0.0)
    n = Y.shape[0]
    df = pd.DataFrame({
        "origin_id": origin_id,
        "series_id": np.repeat(meta["series_id"], H),
        "step": np.tile(np.arange(1, H + 1), n),
        "prediction": F.reshape(-1).astype(np.float64),
    })
    df.to_csv(args.output, index=False)


if __name__ == "__main__":
    main()
