"""Forecast entrypoint.

Method: robust median ensemble of 8 per-series forecasters:
  - damped-trend Holt-Winters additive-season ETS with fixed damping phi=0.65 (ets_phi06)
  - same with phi=0.90 (ets_phi09)
  - ARIMA(1,1,1)-family on log of multiplicatively deseasonalised series (arima_log)
  - ETS on log scale / multiplicative seasonality (ets_log)
  - STL decomposition (robust, log scale) + ETS on the seasonally adjusted part (stl_ets)
  - Theta method on log scale (theta_log)
  - pooled global LightGBM on scale-free log-ratio features (gbm)
  - damped log-linear regression with Fourier seasonal terms (loglin_d90)

Element-wise median across families is used because the primary metric (equal-series
MAPE) is dominated by erratic series where individual models can explode.
"""
import argparse, json, os, warnings, csv, sys
import numpy as np

warnings.filterwarnings("ignore")
import models

MEMBERS = ["ets_phi06", "ets_phi09", "arima_log", "ets_log", "stl_ets",
           "theta_log", "loglin_d90"]
# sqrt(inverse-validation-error) weights (nearly uniform; mild tilt to the damped ETS
# variants); fitted on cutoffs 2-4 and verified on the held-out newest cutoff.
MEMBER_W = {"ets_phi06": 0.151, "ets_phi09": 0.151, "arima_log": 0.146,
            "ets_log": 0.146, "stl_ets": 0.137, "theta_log": 0.135,
            "loglin_d90": 0.133, "gbm": 0.140}


def weighted_percentile(M, w, q):
    """Weighted percentile (q in percent) of member forecasts, per horizon step."""
    out = np.empty(M.shape[1])
    order = np.argsort(M, axis=0)
    for k in range(M.shape[1]):
        o = order[:, k]
        vals = M[o, k]
        cw = np.cumsum(w[o]) / np.sum(w)
        out[k] = float(np.interp(q / 100.0, cw, vals))
    return out

def load_jsonl(path):
    rows = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows

def gbm_predictions(rows, horizons, seasons):
    """Pooled LightGBM trained on every series (targets fully observed)."""
    try:
        import globalmodels as gm
        import lightgbm as lgb
    except Exception:
        return {}
    X, Y, owner = [], [], []
    order = []
    for si, (y, m, h) in enumerate(zip(rows, seasons, horizons)):
        n = len(y)
        if n < 2 * max(m, 1) + 4:
            order.append(si)
            continue
        Xs, Ys, _ = gm.build_dataset(y, m, si, max_t=n - 1, hmax=h, tmin=max(2 * m, 4))
        if len(Xs) == 0:
            order.append(si)
            continue
        X.append(Xs); Y.append(Ys); order.append(si)
    if not X:
        return {}
    X = np.vstack(X); Y = np.concatenate(Y)
    try:
        model = lgb.LGBMRegressor(n_estimators=600, learning_rate=0.04, num_leaves=31,
                                  min_child_samples=40, subsample=0.8, colsample_bytree=0.8,
                                  reg_lambda=5.0, verbose=-1, n_jobs=8, random_state=0)
        model.fit(X, Y)
    except Exception:
        return {}
    out = {}
    for si, (y, m, h) in enumerate(zip(rows, seasons, horizons)):
        if len(y) < 6:
            continue
        try:
            out[si] = gm.predict_origin(model, y, m, si, len(y) - 1, h)
        except Exception:
            continue
    return out

def agg_percentile(y, m):
    """Aggregation percentile of the member forecasts (per series).

    Under MAPE the optimal point forecast sits below the centre of the predictive
    spread, and the heavier the tails the lower it should be.  The percentile is
    therefore a decreasing function of the volatility of the series
    (sd of the last two seasons of log differences), calibrated on the
    chronological cutoffs and on the realised origin_0 round:

      sd > 0.90 (spiky, e.g. S000021)  -> 15th percentile
      0.40 < sd <= 0.90 (erratic)      -> 35th percentile
      otherwise                        -> 50th percentile
      quarterly series (near-deterministic macro) -> 60th percentile
    """
    ly = np.log(np.maximum(np.asarray(y, float), 1e-9))
    ld = np.diff(ly)
    disp = 0.0
    if len(ld) >= 4:
        w = min(len(ld), max(2 * m, 8))
        disp = float(np.std(ld[-w:]))
    if m == 4:
        return 60.0
    if disp > 0.90:
        return 15.0
    if disp > 0.40:
        return 35.0
    return 50.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", required=True)
    a = ap.parse_args()
    data = load_jsonl(os.path.join(a.input, "train.jsonl"))
    origin_default = ""
    try:
        with open(os.path.join(a.input, "task.json")) as fh:
            origin_default = json.load(fh).get("origin_id", "")
    except Exception:
        pass
    ys = [[float(v) for v in r["y"]] for r in data]
    hs = [int(r["horizon"]) for r in data]
    ms = [int(r.get("season_length") or 0) or 0 for r in data]
    gbm = gbm_predictions(ys, hs, ms)

    out = []
    for si, r in enumerate(data):
        y = np.asarray(ys[si], float); h = hs[si]; m = ms[si]
        preds = []
        pnames = []
        for name in MEMBERS:
            try:
                p = np.asarray(models.METHODS[name](y, h, m), float)
            except Exception:
                continue
            if p.shape != (h,) or not np.all(np.isfinite(p)):
                continue
            preds.append(p); pnames.append(name)
        if si in gbm:
            g = np.asarray(gbm[si], float)
            if len(g) == h and np.all(np.isfinite(g)):
                preds.append(g); pnames.append("gbm")
        if not preds:
            f = np.asarray(models.snaive(y, h, m), float)
        elif len(preds) == 1:
            f = preds[0]
        else:
            # mild downward-biased percentile: under MAPE the optimal point forecast
            # sits below the centre of the predictive spread (1/y-weighted median).
            q = agg_percentile(y, m)
            w = np.array([MEMBER_W.get(n, 0.14) for n in pnames], float)
            f = weighted_percentile(np.vstack(preds), w, q)
        f = np.asarray(f, float)
        f[~np.isfinite(f)] = y[-1]
        if min(y) > 0:
            f = np.maximum(f, 1e-6)
        oid = r.get("origin_id") or origin_default
        for i, v in enumerate(f[:h]):
            out.append((oid, r["series_id"], i + 1, float(v)))

    with open(a.output, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["origin_id", "series_id", "step", "prediction"])
        w.writerows(out)
    print("wrote", len(out))

if __name__ == "__main__":
    main()
