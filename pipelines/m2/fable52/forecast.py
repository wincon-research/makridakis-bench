#!/usr/bin/env python
"""Forecast entrypoint. Self-contained statistical + global ML ensemble.
python forecast.py --input /task --output /work/submission.csv"""
import argparse, json, os, sys, warnings
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import numpy as np
warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))

# ---------------- utilities ----------------
def seas_indices(y, m):
    """Classical multiplicative decomposition indices (length m, aligned so idx[t % m] with t index in y)."""
    n = len(y)
    if m <= 1 or n < 3 * m or np.any(y <= 0):
        return np.ones(max(m, 1))
    # centered MA
    if m % 2 == 0:
        w = np.r_[0.5, np.ones(m - 1), 0.5] / m
    else:
        w = np.ones(m) / m
    k = len(w) // 2
    ma = np.convolve(y, w, mode="valid")
    ratio = y[k:k + len(ma)] / ma
    pos = (np.arange(k, k + len(ma))) % m
    idx = np.array([np.median(ratio[pos == j]) if np.any(pos == j) else 1.0 for j in range(m)])
    idx = idx / idx.mean()
    return idx

def is_seasonal(y, m):
    n = len(y)
    if m <= 1 or n < 3 * m:
        return False
    x = y - y.mean()
    den = np.sum(x * x)
    if den <= 0:
        return False
    ac = np.array([np.sum(x[k:] * x[:-k]) / den for k in range(1, m + 1)])
    lim = 1.645 * np.sqrt((1 + 2 * np.sum(ac[:-1] ** 2)) / n)
    return abs(ac[-1]) > lim

def deseason(y, m, shrink=1.0, force=None):
    n = len(y)
    seas = is_seasonal(y, m) if force is None else force
    if seas:
        idx = seas_indices(y, m)
        idx = 1 + shrink * (idx - 1)
    else:
        idx = np.ones(max(m, 1))
    mm = max(m, 1)
    fac_in = idx[np.arange(n) % mm]
    return y / fac_in, idx, (lambda h: idx[(n + np.arange(h)) % mm])

def ses_fit(y):
    best = (np.inf, 0.3)
    for a in np.linspace(0.02, 1.0, 50):
        l = y[0]; e = 0.0
        for t in range(1, len(y)):
            e += (y[t] - l) ** 2
            l = a * y[t] + (1 - a) * l
        if e < best[0]:
            best = (e, a)
    a = best[1]
    l = y[0]
    for t in range(1, len(y)):
        l = a * y[t] + (1 - a) * l
    return l, a

def holt_fit(y, damped=True):
    from scipy.optimize import minimize
    def run(p, ret=False):
        a, b, phi = p
        l = y[0]; tr = y[1] - y[0] if len(y) > 1 else 0.0
        e = 0.0
        for t in range(1, len(y)):
            f = l + phi * tr
            e += (y[t] - f) ** 2
            ln = a * y[t] + (1 - a) * f
            tr = b * (ln - l) + (1 - b) * phi * tr
            l = ln
        return (l, tr) if ret else e
    best = None
    for a0 in (0.2, 0.6):
        for b0 in (0.05, 0.3):
            bnds = [(0.01, 0.99), (0.001, 0.99), (0.8, 0.98) if damped else (1.0, 1.0)]
            r = minimize(run, [a0, b0, 0.9 if damped else 1.0], bounds=bnds, method="L-BFGS-B")
            if best is None or r.fun < best.fun:
                best = r
    l, tr = run(best.x, True)
    return l, tr, best.x[2]

def f_naive(y, h, m):
    return np.repeat(y[-1], h)

def f_snaive(y, h, m):
    if len(y) < m: return np.repeat(y[-1], h)
    return np.array([y[len(y) - m + (i % m)] for i in range(h)])

def f_naive2(y, h, m):
    d, idx, fut = deseason(y, m)
    return d[-1] * fut(h)

def f_ses(y, h, m):
    d, idx, fut = deseason(y, m)
    l, a = ses_fit(d)
    return l * fut(h)

def f_holt(y, h, m):
    d, idx, fut = deseason(y, m)
    l, tr, phi = holt_fit(d, damped=False)
    return np.maximum(l + tr * np.arange(1, h + 1), 0.05 * d[-1]) * fut(h)

def f_damped(y, h, m):
    d, idx, fut = deseason(y, m)
    l, tr, phi = holt_fit(d, damped=True)
    return np.maximum(l + tr * np.cumsum(phi ** np.arange(1, h + 1)), 0.05 * d[-1]) * fut(h)

def f_theta(y, h, m, theta=2.0):
    d, idx, fut = deseason(y, m)
    n = len(d)
    t = np.arange(n)
    b, a0 = np.polyfit(t, d, 1)
    l, a = ses_fit(d)
    drift = b * (np.arange(1, h + 1) - 1 + 1 / a - ((1 - a) ** n) / a)
    return np.maximum(l + (1 - 1 / theta) * drift, 0.05 * d[-1]) * fut(h)

def f_comb(y, h, m):
    return (f_ses(y, h, m) + f_holt(y, h, m) + f_damped(y, h, m)) / 3

def f_logdamped(y, h, m):
    if np.any(y <= 0): return f_damped(y, h, m)
    d, idx, fut = deseason(y, m)
    l, tr, phi = holt_fit(np.log(d), damped=True)
    return np.exp(l + tr * np.cumsum(phi ** np.arange(1, h + 1))) * fut(h)

def f_recent(y, h, m):
    """Median of last few deseasonalized values (robust level, MAPE-oriented)."""
    d, idx, fut = deseason(y, m)
    k = min(len(d), max(3, m // 2))
    return np.median(d[-k:]) * fut(h)

def f_ets(y, h, m):
    try:
        from statsmodels.tsa.holtwinters import ExponentialSmoothing
        pos = np.all(y > 0)
        seas = (m > 1 and len(y) >= 3 * m and is_seasonal(y, m))
        mod = ExponentialSmoothing(y, trend="add", damped_trend=True,
                                   seasonal=("mul" if pos else "add") if seas else None,
                                   seasonal_periods=m if seas else None,
                                   initialization_method="estimated")
        r = mod.fit()
        f = np.asarray(r.forecast(h), float)
        if not np.all(np.isfinite(f)): raise ValueError
        return f
    except Exception:
        return f_damped(y, h, m)

def f_arima(y, h, m):
    try:
        from statsmodels.tsa.statespace.sarimax import SARIMAX
        pos = np.all(y > 0)
        z = np.log(y) if pos else y
        seas = (m > 1 and len(y) >= 3 * m and is_seasonal(y, m))
        mod = SARIMAX(z, order=(0, 1, 1), seasonal_order=(0, 1, 1, m) if seas else (0, 0, 0, 0),
                      enforce_stationarity=False, enforce_invertibility=False)
        r = mod.fit(disp=False, maxiter=50)
        f = np.asarray(r.forecast(h), float)
        f = np.exp(f) if pos else f
        if not np.all(np.isfinite(f)) or np.any(f > 10 * y.max()): raise ValueError
        return f
    except Exception:
        return f_naive2(y, h, m)

def clean_series(y, m, k=3.0):
    """Winsorize outliers in log deseasonalized space vs. rolling median (robust to spikes)."""
    if np.any(y <= 0) or len(y) < 10: return y
    d, idx, fut = deseason(y, m)
    z = np.log(d); n = len(z)
    med = np.array([np.median(z[max(0, i - 4):min(n, i + 5)]) for i in range(n)])
    r = z - med
    s = 1.4826 * np.median(np.abs(r)) + 1e-9
    zc = med + np.clip(r, -k * s, k * s)
    return np.exp(zc) * (y / d)

def f_logses(y, h, m):
    if np.any(y <= 0): return f_ses(y, h, m)
    d, idx, fut = deseason(y, m)
    l, a = ses_fit(np.log(d))
    return np.exp(l) * fut(h)

def f_logtheta(y, h, m):
    if np.any(y <= 0): return f_theta(y, h, m)
    d, idx, fut = deseason(y, m)
    z = np.log(d); n = len(z)
    b = np.polyfit(np.arange(n), z, 1)[0]
    l, a = ses_fit(z)
    drift = b * (np.arange(1, h + 1) - 1 + 1 / a - ((1 - a) ** n) / a)
    return np.exp(l + 0.5 * drift) * fut(h)

def f_med12(y, h, m):
    k = min(len(y), max(m, 4))
    return np.repeat(np.median(y[-k:]), h)

def f_rob_arima(y, h, m): return f_arima(clean_series(y, m), h, m)
def f_rob_logdamped(y, h, m): return f_logdamped(clean_series(y, m), h, m)
def f_rob_ses(y, h, m): return f_logses(clean_series(y, m), h, m)
def f_rob_theta(y, h, m): return f_logtheta(clean_series(y, m), h, m)
def f_rob_ets(y, h, m): return f_ets(clean_series(y, m), h, m)
def f_rob_snaive(y, h, m): return f_snaive(clean_series(y, m), h, m)

METHODS = {"naive": f_naive, "snaive": f_snaive, "naive2": f_naive2, "ses": f_ses, "holt": f_holt,
           "damped": f_damped, "theta": f_theta, "logdamped": f_logdamped,
           "recent": f_recent, "ets": f_ets, "arima": f_arima, "logses": f_logses, "logtheta": f_logtheta,
           "med12": f_med12, "rob_arima": f_rob_arima, "rob_logdamped": f_rob_logdamped, "rob_ses": f_rob_ses,
           "rob_theta": f_rob_theta, "rob_ets": f_rob_ets, "rob_snaive": f_rob_snaive}

def _f_rq(y, h, m, q, k=12):
    """Robust low-quantile level of the last k deseasonalized values (MAPE-oriented)."""
    d, idx, fut = deseason(y, m)
    kk = min(len(d), k)
    return np.percentile(d[-kk:], q) * fut(h)

def f_rq30(y, h, m): return _f_rq(y, h, m, 30)
def f_rq40(y, h, m): return _f_rq(y, h, m, 40)
METHODS["rq30"] = f_rq30
METHODS["rq40"] = f_rq40

# ---------------- global models (LightGBM fit at inference; torch MLP from saved weights) ----------------
L_WIN = 12
H_NN = 24

def _prep(y, m):
    """log deseasonalized series + future seasonal factor fn; None if not usable."""
    if np.any(y <= 0) or len(y) < 6:
        return None
    d, idx, fut = deseason(y, m)
    return np.log(d), fut

def _feat(z, t, m):
    """features from z[:t+1] (window ending at index t). returns (x, level)."""
    w = z[max(0, t - L_WIN + 1):t + 1]
    if len(w) < L_WIN:
        w = np.r_[np.repeat(w[0], L_WIN - len(w)), w]
    level = w[-6:].mean()
    x = w - level
    dif = np.diff(w)
    slope = np.polyfit(np.arange(L_WIN), w, 1)[0]
    extra = [slope, dif.std(), np.abs(dif).mean(), w[-1] - w[-3:].mean(), w[-3:].mean() - w.mean(),
             float(m), np.log(min(t + 1, 300))]
    return np.r_[x, extra], level

def build_windows(series, H):
    """series: list of (y, m). returns X, Y (n,H with nan), sid index"""
    X = []; Y = []; S = []
    for si, (y, m) in enumerate(series):
        p = _prep(y, m)
        if p is None: continue
        z, _ = p
        n = len(z)
        for t in range(min(L_WIN, n // 2) - 1, n - 1):
            x, level = _feat(z, t, m)
            tgt = np.full(H, np.nan)
            k = min(H, n - 1 - t)
            tgt[:k] = z[t + 1:t + 1 + k] - level
            X.append(x); Y.append(tgt); S.append(si)
    return np.array(X), np.array(Y), np.array(S)

def lgbm_forecasts(series, hs, seed=0):
    """series: list of (y, m); hs: list of horizons. Fit on training windows, direct w/ horizon feature."""
    import lightgbm as lgb
    H = max(hs)
    X, Y, S = build_windows(series, H)
    rows = []; tg = []
    for k in range(H):
        ok = ~np.isnan(Y[:, k])
        rows.append(np.c_[X[ok], np.full(ok.sum(), k + 1.0)]); tg.append(Y[ok, k])
    XX = np.vstack(rows); TT = np.concatenate(tg)
    mdl = lgb.LGBMRegressor(objective="l1", n_estimators=300, learning_rate=0.03, num_leaves=15,
                            min_child_samples=30, subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
                            reg_lambda=1.0, random_state=seed, n_jobs=4, verbose=-1, deterministic=True,
                            force_row_wise=True)
    mdl.fit(XX, TT)
    out = []
    for (y, m), h in zip(series, hs):
        p = _prep(y, m)
        if p is None:
            out.append(None); continue
        z, fut = p
        x, level = _feat(z, len(z) - 1, m)
        xx = np.c_[np.tile(x, (h, 1)), np.arange(1, h + 1.0)]
        out.append(np.exp(mdl.predict(xx) + level) * fut(h))
    return out

def make_net(nin, hidden=256, drop=0.1):
    import torch.nn as nn
    return nn.Sequential(nn.Linear(nin, hidden), nn.GELU(), nn.Dropout(drop),
                         nn.Linear(hidden, hidden), nn.GELU(), nn.Dropout(drop),
                         nn.Linear(hidden, hidden), nn.GELU(), nn.Linear(hidden, H_NN))

def nn_train(series, n_models=5, epochs=400, device=None, seed=0):
    import torch
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    X, Y, S = build_windows(series, H_NN)
    mu = X.mean(0); sd = X.std(0) + 1e-6
    Xt = torch.tensor((X - mu) / sd, dtype=torch.float32, device=device)
    mask = torch.tensor(~np.isnan(Y), dtype=torch.float32, device=device)
    Yt = torch.tensor(np.nan_to_num(Y), dtype=torch.float32, device=device)
    states = []
    for i in range(n_models):
        torch.manual_seed(seed + i)
        net = make_net(X.shape[1]).to(device)
        opt = torch.optim.AdamW(net.parameters(), lr=2e-3, weight_decay=1e-2)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
        n = len(Xt)
        for ep in range(epochs):
            net.train()
            perm = torch.randperm(n, device=device)
            for b in range(0, n, 512):
                ix = perm[b:b + 512]
                loss = ((net(Xt[ix]) - Yt[ix]).abs() * mask[ix]).sum() / mask[ix].sum().clamp(min=1)
                opt.zero_grad(); loss.backward(); opt.step()
            sched.step()
        states.append({k: v.detach().cpu() for k, v in net.state_dict().items()})
    return {"states": states, "mu": mu, "sd": sd, "nin": X.shape[1]}

def nn_forecasts(series, hs, bundle):
    import torch
    nets = []
    for st in bundle["states"]:
        net = make_net(bundle["nin"]); net.load_state_dict(st); net.eval(); nets.append(net)
    out = []
    for (y, m), h in zip(series, hs):
        p = _prep(y, m)
        if p is None:
            out.append(None); continue
        z, fut = p
        x, level = _feat(z, len(z) - 1, m)
        xt = torch.tensor(((x - bundle["mu"]) / bundle["sd"])[None], dtype=torch.float32)
        with torch.no_grad():
            pr = np.mean([net(xt).numpy()[0] for net in nets], axis=0)
        pr = pr[:h] if h <= H_NN else np.r_[pr, np.repeat(pr[-1], h - H_NN)]
        out.append(np.exp(pr + level) * fut(h))
    return out

DEFAULT_CFG = {"weights": {"MONTHLY": {"logtheta": 2, "arima": 1, "logses": 1},
                           "QUARTERLY": {"damped": 2, "logtheta": 1, "naive2": 1}},
               "pool": ["snaive", "naive2", "ses", "damped", "theta", "logdamped", "recent", "ets", "arima",
                        "logses", "logtheta", "lgbm", "rq30", "rq40"],
               "top_k": 2, "n_folds": 9, "select": True, "blend_default": 0.5, "geo": True,
               "min_folds": 2, "scale": {"MONTHLY": 0.98}}

def load_cfg():
    cfg = dict(DEFAULT_CFG)
    p = os.path.join(HERE, "config.json")
    if os.path.exists(p):
        try:
            cfg.update(json.load(open(p)))
        except Exception:
            pass
    return cfg

def fold_offset(m, i):
    return i * (3 if m >= 12 else 2)

def fold_ok(n, m):
    return n >= max(2 * m + 4, 18)

def load_nn_bundle():
    p = os.environ.get("FC_NN_WEIGHTS") or os.path.join(HERE, "nn_weights.pt")
    if not os.path.exists(p): return None
    try:
        import torch
        return torch.load(p, map_location="cpu", weights_only=False)
    except Exception:
        return None

def _run_stat(args):
    y, h, m, names = args
    res = {}
    for k in names:
        try:
            f = np.asarray(METHODS[k](y, h, m), float)
            if len(f) != h or not np.all(np.isfinite(f)): raise ValueError
        except Exception:
            f = np.repeat(y[-1], h)
        res[k] = f
    return res

def global_fc(series, hs, pool, nnb):
    """series may contain None entries (skipped). returns dict name -> list of forecasts/None"""
    idx = [i for i, s in enumerate(series) if s is not None and len(s[0]) >= 10]
    out = {}
    if not idx: return out
    ss = [series[i] for i in idx]; hh = [hs[i] for i in idx]
    def spread(lst):
        full = [None] * len(series)
        for i, v in zip(idx, lst): full[i] = v
        return full
    if "lgbm" in pool:
        try: out["lgbm"] = spread(lgbm_forecasts(ss, hh))
        except Exception as e: sys.stderr.write("lgbm failed %r\n" % (e,))
    if "nn" in pool and nnb is not None:
        try: out["nn"] = spread(nn_forecasts(ss, hh, nnb))
        except Exception as e: sys.stderr.write("nn failed %r\n" % (e,))
    return out

_T0 = [None]
_LAST = {}
def _log(msg):
    import time
    if _T0[0] is None: _T0[0] = time.time()
    if os.environ.get("FC_VERBOSE"): sys.stderr.write("[%.1fs] %s\n" % (time.time() - _T0[0], msg)); sys.stderr.flush()

def compute_all(recs, cfg, n_proc=8):
    _log("start")
    """recs: list of (y, h, m, freq). Returns final forecasts list + diagnostics."""
    from multiprocessing import Pool
    pool_names = list(cfg["pool"])
    stat_names = [k for k in pool_names if k in METHODS]
    defw = cfg["weights"]
    for w in defw.values():
        for k in w:
            if k in METHODS and k not in stat_names: stat_names.append(k)
    nf = int(cfg.get("n_folds", 9)) if cfg.get("select", True) else 0
    tasks = []; keys = []
    for si, (y, h, m, fr) in enumerate(recs):
        tasks.append((y, h, m, stat_names)); keys.append((si, -1))
        for fi in range(nf):
            n = len(y) - h - fold_offset(m, fi)
            if fold_ok(n, m):
                tasks.append((y[:n], h, m, stat_names)); keys.append((si, fi))
    if n_proc > 1 and len(tasks) > 4:
        with Pool(n_proc) as p:
            res = p.map(_run_stat, tasks, chunksize=1)
    else:
        res = [_run_stat(t) for t in tasks]
    R = {k: r for k, r in zip(keys, res)}
    _log("stat done")
    nnb = load_nn_bundle()
    hs = [r[1] for r in recs]
    # global models: final + folds
    g = global_fc([(y, m) for y, h, m, fr in recs], hs, pool_names, nnb["full"] if nnb else None)
    for name, lst in g.items():
        for si, f in enumerate(lst):
            if f is not None and np.all(np.isfinite(f)): R[(si, -1)][name] = f
    for fi in range(nf):
        ser = []
        for (y, h, m, fr) in recs:
            n = len(y) - h - fold_offset(m, fi)
            ser.append((y[:n], m) if n >= 10 else None)
        fb = None
        if nnb and fi < len(nnb.get("folds", [])): fb = nnb["folds"][fi]
        g = global_fc(ser, hs, pool_names, fb)
        for name, lst in g.items():
            for si, f in enumerate(lst):
                if f is not None and (si, fi) in R and np.all(np.isfinite(f)): R[(si, fi)][name] = f
    _log("global done")
    _LAST["R"] = R
    return select_combine(recs, R, cfg)

def select_combine(recs, R, cfg):
    pool_names = list(cfg["pool"]); defw = cfg["weights"]
    nf = int(cfg.get("n_folds", 9)) if cfg.get("select", True) else 0
    finals = []; picks = []
    K = int(cfg.get("top_k", 2))
    for si, (y, h, m, fr) in enumerate(recs):
        cur = R[(si, -1)]
        errs = {}
        for fi in range(nf):
            if (si, fi) not in R: continue
            n = len(y) - h - fold_offset(m, fi)
            yte = y[n:n + h]
            ok = np.abs(yte) > 0
            if not ok.any(): continue
            for k, f in R[(si, fi)].items():
                if k in pool_names and k in cur:
                    errs.setdefault(k, []).append(np.mean(np.abs(yte[ok] - f[ok]) / np.abs(yte[ok])))
        nmax = max([len(v) for v in errs.values()], default=0)
        dw = defw.get(fr) or defw.get("MONTHLY") or {"logtheta": 1.0}
        dw = {k: v for k, v in dw.items() if k in cur} or {"naive2": 1.0}
        geo = bool(cfg.get("geo", False)) and all(np.all(np.asarray(v) > 0) for v in cur.values())
        def comb(wd):
            ks = list(wd); ws = np.array([wd[k] for k in ks], float); fs = np.array([cur[k] for k in ks], float)
            if geo: return np.exp(np.average(np.log(fs), axis=0, weights=ws))
            return np.average(fs, axis=0, weights=ws)
        fdef = comb(dw)
        if nmax >= max(2, int(cfg.get("min_folds", 2))):
            sc = {k: np.mean(v) for k, v in errs.items() if len(v) == nmax}
            p = float(cfg.get("soft_p", 0))
            if p > 0:
                mn = max(min(sc.values()), 1e-9)
                w = {k: (mn / max(v, 1e-9)) ** p for k, v in sc.items()}
            else:
                sel = sorted(sc, key=lambda k: sc[k])[:K]
                w = {k: 1.0 for k in sel}
            f = comb(w)
            lam = float(cfg.get("blend_default", 0))
            if lam > 0:
                f = np.exp((1 - lam) * np.log(f) + lam * np.log(fdef)) if geo else (1 - lam) * f + lam * fdef
        else:
            w = dw; f = fdef
        f = np.asarray(f, float) * float((cfg.get("scale") or {}).get(fr, 1.0))
        finals.append(f); picks.append(w)
    return finals, picks

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default="/task")
    ap.add_argument("--output", default="/work/submission.csv")
    a = ap.parse_args()
    task = json.load(open(os.path.join(a.input, "task.json")))
    origin = task.get("origin_id", "origin_0")
    cfg = load_cfg()
    meta = []; recs = []
    for line in open(os.path.join(a.input, "train.jsonl")):
        line = line.strip()
        if not line: continue
        d = json.loads(line)
        y = np.array([v if v is not None else np.nan for v in d["y"]], float)
        if np.any(np.isnan(y)):
            ok = ~np.isnan(y)
            y = np.interp(np.arange(len(y)), np.flatnonzero(ok), y[ok]) if ok.any() else np.zeros(len(y))
        meta.append(d["series_id"])
        recs.append((y, int(d["horizon"]), int(d.get("season_length", 1) or 1), d.get("frequency", "MONTHLY")))
    try:
        finals, picks = compute_all(recs, cfg)
    except Exception as e:
        sys.stderr.write("compute_all failed %r; fallback\n" % (e,))
        finals = [f_naive2(y, h, m) for y, h, m, fr in recs]; picks = [None] * len(recs)
    if os.environ.get("FC_VERBOSE"):
        for s, p in zip(meta, picks): sys.stderr.write("%s %s\n" % (s, p))
    with open(a.output, "w") as fo:
        fo.write("origin_id,series_id,step,prediction\n")
        for sid, (y, h, m, fr), f in zip(meta, recs, finals):
            f = np.asarray(f, float)
            f = np.where(np.isfinite(f), f, y[-1])
            if np.all(y >= 0): f = np.maximum(f, 0.0)
            for i in range(h):
                fo.write("%s,%s,%d,%.6f\n" % (origin, sid, i + 1, float(f[i])))

if __name__ == "__main__":
    main()
