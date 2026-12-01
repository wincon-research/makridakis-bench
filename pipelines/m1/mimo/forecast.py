#!/usr/bin/env python
"""Forecasting entrypoint: statistical blend (+ optional LGBM/NN artifacts).
Usage: python forecast.py --input /task --output /work/submission.csv
"""
import argparse, json, os, sys, time, warnings
import numpy as np

warnings.filterwarnings("ignore")

# ---------------- data loading ----------------
def load_records(input_dir):
    recs = []
    with open(os.path.join(input_dir, "train.jsonl")) as f:
        for line in f:
            line = line.strip()
            if line:
                recs.append(json.loads(line))
    return recs

def load_task(input_dir):
    p = os.path.join(input_dir, "task.json")
    with open(p) as f:
        return json.load(f)

# ---------------- statistical candidates ----------------
def _phases(n, m, h):
    # index in y of the seasonal-naive source for each step (0-based)
    return [n - m + ((s - 1) % m) for s in range(1, h + 1)]

def stat_candidates(y, h, m):
    y = np.asarray(y, dtype=np.float64)
    n = len(y)
    out = {}
    last = y[-1]
    out["naive"] = np.full(h, last)
    if n > 1:
        slope = (y[-1] - y[0]) / (n - 1)
        out["drift"] = last + slope * np.arange(1, h + 1, dtype=np.float64)
    else:
        out["drift"] = np.full(h, last)
    out["mean"] = np.full(h, float(y.mean()))
    if m > 1 and n >= m:
        idx = _phases(n, m, h)
        out["snaive"] = y[idx].astype(np.float64)
        # phase mean over full history
        sm = np.zeros(m)
        for p in range(m):
            vals = y[p::m]
            sm[p] = vals.mean() if len(vals) else last
        out["smean"] = sm[[i % m for i in range(n, n + h)]]
        # phase mean of last 2 seasons (or last up-to-3 seasons)
        k = min(3, n // m)
        tail = y[-k * m:]
        sm2 = tail.reshape(k, m).mean(axis=0)
        out["smean3"] = sm2[[i % m for i in range(n, n + h)]]
        # seasonal drift: snaive + average within-season drift per phase
        if n >= 2 * m:
            diffs = y[m:] - y[:-m]
            gd = diffs.mean()
            out["sndrift"] = out["snaive"] + gd * (1 + (np.arange(h) // m))
        # ratio-to-moving-average seasonal (classic decomposition, 2x m centered MA)
        if n >= 2 * m + 5:
            w = np.ones(m) / m
            trend = np.convolve(y, w, mode="valid")  # len n-m+1, centered-ish
            # trend index i corresponds to y[i + (m-1)/2]
            off = (m - 1) / 2.0
            idxs = np.arange(len(trend)) + off
            resid = y[m // 2: n - (m - m // 2)] / np.interp(np.arange(len(y)), idxs, trend, left=trend[0], right=trend[-1])[m // 2: n - (m - m // 2)] if False else None
        # simple seasonal-ratio model: detrend by global log slope, average ratios per phase
        if n >= 2 * m and last > 0:
            tt = np.arange(n, dtype=np.float64)
            slope = np.polyfit(tt, y, 1)[0]
            det = y - slope * tt
            dm = np.zeros(m)
            for p in range(m):
                vals = det[p::m]
                dm[p] = vals.mean() if len(vals) else 0.0
            trend_f = slope * np.arange(n, n + h, dtype=np.float64)
            out["sdtrend"] = trend_f + dm[[i % m for i in range(n, n + h)]]
    else:
        out["snaive"] = np.full(h, last)
        out["smean"] = np.full(h, float(y.mean()))
        out["smean3"] = out["smean"]
        out["sndrift"] = out["drift"]
    return out

def sf_candidate(name, y, h, m):
    """statsforecast-based candidates; return None on failure."""
    try:
        if name == "ses":
            from statsforecast.models import SimpleExponentialSmoothingOptimized as M
            mod = M()
        elif name == "holt":
            from statsforecast.models import Holt as M
            mod = M()
        elif name == "hw":
            from statsforecast.models import HoltWinters as M
            mod = M(season_length=m)
        elif name == "theta":
            from statsforecast.models import Theta as M
            mod = M(season_length=m)
        elif name == "dot":
            from statsforecast.models import DynamicOptimizedTheta as M
            mod = M(season_length=m)
        elif name == "autotheta":
            from statsforecast.models import AutoTheta as M
            mod = M(season_length=m)
        elif name == "autoets":
            from statsforecast.models import AutoETS as M
            mod = M(season_length=m)
        elif name == "autoces":
            from statsforecast.models import AutoCES as M
            mod = M(season_length=m)
        elif name == "ses_seasonal":
            from statsforecast.models import SeasonalExponentialSmoothingOptimized as M
            mod = M(season_length=m)
        else:
            return None
        res = mod.forecast(np.asarray(y, dtype=np.float64), h)
        mean = np.asarray(res["mean"], dtype=np.float64)
        if mean.shape[0] != h or not np.all(np.isfinite(mean)):
            return None
        return mean
    except Exception:
        return None

SF_NAMES = ["ses", "holt", "hw", "theta", "dot", "autotheta", "autoets", "autoces", "ses_seasonal"]

def all_candidates(y, h, m, sf_names=SF_NAMES):
    out = stat_candidates(y, h, m)
    for nm in sf_names:
        if nm in ("hw", "ses_seasonal") and (m <= 1 or len(y) < 2 * m):
            continue
        f = sf_candidate(nm, y, h, m)
        if f is not None:
            out[nm] = f
    return out

# ---------------- validation & weighting ----------------
def pooled_mape(preds, ys):
    """preds: list of arrays, ys: list of arrays (all nonzero)."""
    num = 0.0; cnt = 0
    for p, y in zip(preds, ys):
        a = np.abs(y - p) / np.abs(y)
        num += float(a.sum()); cnt += len(a)
    return num / max(cnt, 1)

def fit_weights(P, Y, names, groups, group_key):
    """Fit non-negative simplex weights per group minimizing pooled MAPE.
    P: list over series of dict name->array; Y: list of arrays."""
    from scipy.optimize import minimize
    res = {}
    for g in sorted(set(groups)):
        sel = [i for i, gg in enumerate(groups) if gg == g]
        if not sel:
            continue
        # gather per-model flattened arrays
        avail = [nm for nm in names if all(nm in P[i] for i in sel)]
        if not avail:
            res[g] = {}
            continue
        Mmat = np.concatenate([np.concatenate([P[i][nm] for i in sel]) for nm in avail]).reshape(len(avail), -1)
        yy = np.concatenate([np.concatenate([Y[i] for i in sel]) for _ in [0]])
        yy = np.concatenate([Y[i] for i in sel])
        def obj(w):
            pred = np.tensordot(w, Mmat, axes=(0, 0))
            return float(np.mean(np.abs(yy - pred) / np.abs(yy)))
        w0 = np.ones(len(avail)) / len(avail)
        bounds = [(0.0, 1.0)] * len(avail)
        cons = {"type": "eq", "fun": lambda w: w.sum() - 1.0}
        best_w, best_v = w0, obj(w0)
        try:
            out = minimize(obj, w0, method="SLSQP", bounds=bounds, constraints=cons,
                           options={"maxiter": 300, "ftol": 1e-10})
            if out.fun < best_v and np.all(np.isfinite(out.x)):
                best_w = np.clip(out.x, 0, None); best_w = best_w / best_w.sum()
                best_v = out.fun
        except Exception:
            pass
        res[g] = {nm: float(w) for nm, w in zip(avail, best_w) if w > 1e-6}
        print(f"  [weights] group={g} valMAPE={best_v:.5f} " +
              " ".join(f"{nm}:{w:.3f}" for nm, w in zip(avail, best_w) if w > 1e-3))
    return res

def blend(cands, weights):
    names = list(cands.keys())
    h = len(cands[names[0]])
    out = np.zeros(h)
    tw = 0.0
    for nm, w in weights.items():
        if nm in cands and w > 0:
            out += w * cands[nm]
            tw += w
    if tw <= 0:
        return cands["naive"] if "naive" in cands else cands[names[0]]
    return out / tw

# ---------------- main ----------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", required=True)
    args = ap.parse_args()
    t0 = time.time()

    task = load_task(args.input)
    origin = task.get("origin_id", "origin_0")
    recs = load_records(args.input)
    print(f"loaded {len(recs)} series; origin={origin}")

    freq_of = lambda r: (r.get("frequency", "UNK"), int(r.get("season_length", 1)))

    # ---- chronological holdout: last h points per series ----
    Pv, Yv, groups = [], [], []
    full_cands = []
    meta = []
    skipped = 0
    for r in recs:
        y = np.asarray(r["y"], dtype=np.float64)
        h = int(r["horizon"])
        m = int(r.get("season_length", 1))
        g = r.get("frequency", "UNK")
        meta.append((r["series_id"], h, m, g, len(y)))
        if len(y) >= h + max(2 * m, 8):
            ytr = y[: len(y) - h]
            yte = y[len(y) - h:]
            c = all_candidates(ytr, h, m)
            Pv.append(c); Yv.append(yte); groups.append(g)
        else:
            skipped += 1
        full_cands.append(all_candidates(y, h, m))
    print(f"validation series: {len(Pv)} (skipped {skipped})")

    all_names = sorted(set().union(*[set(c.keys()) for c in Pv])) if Pv else []
    print("candidates:", all_names)
    # per-model validation MAPE by group
    for g in sorted(set(groups)):
        sel = [i for i, gg in enumerate(groups) if gg == g]
        for nm in all_names:
            if all(nm in Pv[i] for i in sel):
                v = pooled_mape([Pv[i][nm] for i in sel], [Yv[i] for i in sel])
                print(f"  [model] {g:9s} {nm:12s} valMAPE={v:.5f}")

    weights = fit_weights(Pv, Yv, all_names, groups, None)

    # ---- ML families ----
    art = os.path.join(os.path.dirname(os.path.abspath(__file__)), "artifacts")
    fam_val, fam_groups, fam_full = [], [], []
    vi = 0
    for ri, r in enumerate(recs):
        y = np.asarray(r["y"], dtype=np.float64)
        h = int(r["horizon"]); m = int(r.get("season_length", 1))
        g = r.get("frequency", "UNK"); cat = r.get("category", "OTHER")
        if len(y) >= h + max(2 * m, 8):
            mv = {"stat": blend(Pv[vi], weights.get(g, {}))}
            mlp = ml_predict(art, y, h, m, g, cat, len(y) - h, "val")
            if mlp:
                mv.update(mlp)
            fam_val.append(mv); fam_groups.append(g)
            vi += 1
        mf = {"stat": blend(full_cands[ri], weights.get(g, {}))}
        mlp = ml_predict(art, y, h, m, g, cat, len(y), "full")
        if mlp:
            mf.update(mlp)
        fam_full.append(mf)
    fam_names = ["stat", "lgbm", "nn"]
    fam_weights = fit_weights(fam_val, Yv, fam_names, fam_groups, None)

    # ---- final forecasts ----
    rows = ["origin_id,series_id,step,prediction"]
    for (sid, h, m, g, n), fv in zip(meta, fam_full):
        w = fam_weights.get(g, {}) or {"stat": 1.0}
        p = blend(fv, w)
        p = np.where(np.isfinite(p), p, np.nanmean(p[np.isfinite(p)]) if np.any(np.isfinite(p)) else 0.0)
        p = np.maximum(p, 1e-8)
        for s in range(h):
            rows.append(f"{origin},{sid},{s+1},{p[s]:.6f}")
    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    with open(args.output, "w") as f:
        f.write("\n".join(rows) + "\n")
    print(f"wrote {args.output} ({len(rows)-1} rows) in {time.time()-t0:.1f}s")


# ================= ML layer (features + artifact inference) =================
FREQ_LIST = ["MONTHLY", "QUARTERLY", "YEARLY", "WEEKLY", "DAILY", "HOURLY", "OTHER"]
CAT_LIST = ["MACRO1", "MACRO2", "MICRO1", "MICRO2", "MICRO3", "INDUST", "INDUSTRIAL", "DEMOGR", "OTHER"]

def _safe(v):
    v = float(v)
    return v if np.isfinite(v) else 0.0

def ml_features_origin(y, p, m, freq, cat):
    """Origin-level features from y[:p]. Returns (feat vector, cand_ratios [h0 x 7] computed later)."""
    z = np.log(np.maximum(np.asarray(y[:p], dtype=np.float64), 1e-8))
    n = len(z)
    zz = z - z.mean() if n > 1 else z * 0
    f = []
    f.append(np.log(n)); f.append(np.log(max(m, 1)))
    f.extend([1.0 if freq == g else 0.0 for g in FREQ_LIST])
    f.extend([1.0 if cat == g else 0.0 for g in CAT_LIST])
    f.extend([z.mean(), z.std() if n > 1 else 0.0, z.min(), z.max(), z[-1], float(np.median(z))])
    for k in (1, 2, 3, 6, 12):
        f.append(z[-1] - z[-1 - k] if n > k else 0.0)
    t = np.arange(n, dtype=np.float64)
    if n >= 3:
        slope_all = float(np.polyfit(t, z, 1)[0])
    else:
        slope_all = 0.0
    k2 = min(n, max(2 * m, 6))
    slope_2m = float(np.polyfit(t[-k2:], z[-k2:], 1)[0]) if k2 >= 3 else 0.0
    k3 = min(n, 12)
    slope_12 = float(np.polyfit(t[-k3:], z[-k3:], 1)[0]) if k3 >= 3 else 0.0
    f.extend([slope_all * n, slope_2m * k2, slope_12 * k3])
    d = np.diff(z) if n > 2 else np.zeros(1)
    def acf1(x):
        if len(x) < 4 or np.std(x) == 0:
            return 0.0
        return float(np.corrcoef(x[:-1], x[1:])[0, 1])
    f.append(acf1(z)); f.append(acf1(d))
    if m > 1 and n >= 2 * m:
        ph = np.zeros(m); cnt = np.zeros(m)
        for i in range(n):
            ph[i % m] += z[i]; cnt[i % m] += 1
        phm = ph / np.maximum(cnt, 1)
        resid = z - np.array([phm[i % m] for i in range(n)])
        ss = 1.0 - (resid.var() / z.var() if z.var() > 0 else 1.0)
    else:
        ss = 0.0
    f.append(_safe(ss))
    f.append(_safe(z.std() / (abs(z.mean()) + 1e-8)))
    f.append(_safe(float(np.percentile(z, 75) - np.percentile(z, 25))))
    return np.array([_safe(v) for v in f], dtype=np.float64)

def ml_step_features(y, p, m, step, h, cand):
    """Step-level features + candidate ratios at origin p for given step."""
    z = np.log(np.maximum(np.asarray(y[:p], dtype=np.float64), 1e-8))
    n = len(z)
    last = np.exp(z[-1])
    f = []
    f.append(step); f.append(step / max(h, 1)); f.append(step / max(m, 1))
    if m > 1:
        phase = (n + step - 1) % m
        ang = 2 * np.pi * phase / m
        f.append(np.sin(ang)); f.append(np.cos(ang))
        if n >= m:
            ph_vals = z[phase::m]
            f.append(float(ph_vals.mean() - z.mean()))
        else:
            f.append(0.0)
    else:
        f.extend([0.0, 0.0, 0.0])
    base = ml_baseline(y, p, m, step)
    f.append(_safe(np.log(base / last)))
    for nm in ("snaive", "smean", "smean3", "drift", "sndrift", "sdtrend", "mean"):
        v = cand.get(nm)
        r = _safe(np.log(max(v[step - 1], 1e-8) / last)) if v is not None else 0.0
        f.append(r)
    return np.array([_safe(v) for v in f], dtype=np.float64)

def ml_baseline(y, p, m, step):
    y = np.asarray(y[:p], dtype=np.float64)
    n = len(y)
    if m > 1 and n >= m:
        return float(y[n - m + ((step - 1) % m)])
    return float(y[-1])

def ml_feature_vec(y, p, m, freq, cat, step, h, cand, _origin_cache):
    key = p
    if key not in _origin_cache:
        _origin_cache[key] = ml_features_origin(y, p, m, freq, cat)
    of = _origin_cache[key]
    sf = ml_step_features(y, p, m, step, h, cand)
    return np.concatenate([of, sf])

def ml_n_features():
    # probe with dummy
    y = np.ones(30)
    c = stat_candidates(y, 6, 2)
    cache = {}
    v = ml_feature_vec(y, 30, 2, "MONTHLY", "MACRO1", 1, 6, c, cache)
    return v.shape[0]

# ---- ML prediction from artifacts ----
def _load_ml_meta(artifact_dir):
    p = os.path.join(artifact_dir, "ml_meta.json")
    if not os.path.exists(p):
        return None
    with open(p) as f:
        return json.load(f)

_ML_CACHE = {}

def _get_lgb(path):
    if path not in _ML_CACHE:
        import lightgbm as lgb
        _ML_CACHE[path] = lgb.Booster(model_file=path)
    return _ML_CACHE[path]

def _get_nn(path, n_in):
    key = (path, n_in)
    if key not in _ML_CACHE:
        import torch
        sd = torch.load(path, map_location="cpu", weights_only=True)
        net = MLP(n_in, sd.get("widths", [256, 256, 128]))
        net.load_state_dict(sd["state_dict"])
        net.eval()
        _ML_CACHE[key] = (net, sd)
    return _ML_CACHE[key]

def ml_predict(artifact_dir, y, h, m, freq, cat, p, regime):
    """Return {family: h-array} prediction or None if artifacts missing for this freq."""
    meta = _load_ml_meta(artifact_dir)
    if meta is None:
        return None
    if freq not in meta["freqs"]:
        return None
    y = np.asarray(y, dtype=np.float64)
    cand = stat_candidates(y, h, m)
    cache = {}
    X = np.stack([ml_feature_vec(y, p, m, freq, cat, s, h, cand, cache) for s in range(1, h + 1)])
    preds = {}
    # lightgbm
    lg_path = os.path.join(artifact_dir, f"lgbm_{regime}_{freq}.txt")
    if os.path.exists(lg_path):
        try:
            bst = _get_lgb(lg_path)
            preds["lgbm"] = bst.predict(X)
        except Exception:
            pass
    # torch nn
    nn_path = os.path.join(artifact_dir, f"nn_{regime}_{freq}.pt")
    if os.path.exists(nn_path):
        try:
            import torch
            net, sd = _get_nn(nn_path, X.shape[1])
            xm = sd.get("x_mean"); xs = sd.get("x_std")
            Xn = X.astype(np.float32)
            if xm is not None and xs is not None:
                Xn = (Xn - xm.numpy()) / xs.numpy()
            with torch.no_grad():
                xn = torch.from_numpy(Xn)
                pr = net(xn).squeeze(-1).numpy()
            preds["nn"] = pr
        except Exception:
            pass
    if not preds:
        return None
    out = {}
    for fam, pr in preds.items():
        arr = np.empty(h)
        for s in range(1, h + 1):
            base = ml_baseline(y, p, m, s)
            arr[s - 1] = base * np.exp(np.clip(pr[s - 1], -5, 5))
        out[fam] = arr
    return out

# ---- tiny MLP (shared with training script) ----
def _torch():
    import torch
    return torch

def MLP(n_in, widths, n_out=1):
    import torch
    import torch.nn as nn
    layers = []
    prev = n_in
    for w in widths:
        layers.append(nn.Linear(prev, w))
        layers.append(nn.ReLU())
        layers.append(nn.Dropout(0.1))
        prev = w
    layers.append(nn.Linear(prev, n_out))
    return nn.Sequential(*layers)

if __name__ == "__main__":
    main()
