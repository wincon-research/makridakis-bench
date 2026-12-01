"""Shared yearly LightGBM helper used by forecast.py (retrain-at-inference, deterministic)."""
import numpy as np
LAGS = [1,2,3,4,6]
def _rows(hist_list):
    Xs, ys = [], []
    for y in hist_list:
        y = np.asarray(y, float)
        scale = y[-1] if y[-1] != 0 else (np.mean(y) if np.mean(y) != 0 else 1.0)
        if not np.isfinite(scale) or scale == 0: scale = 1.0
        yn = y/scale
        for t in range(max(LAGS), len(yn)-1):
            feat = [yn[t-L+1] for L in LAGS]
            w = yn[max(0,t-5):t+1]
            feat += [float(np.mean(w)), float(np.std(w)), float(yn[t]-yn[t-1]), float(t/len(yn))]
            Xs.append(feat); ys.append(yn[t+1])
    return np.array(Xs), np.array(ys)
def train_yearly(hist_list):
    import lightgbm as lgb
    X, y = _rows(hist_list)
    ds = lgb.Dataset(X, y)
    params = {'objective':'regression','metric':'mape','verbosity':-1,'num_leaves':31,
              'learning_rate':0.05,'feature_fraction':0.9,'bagging_fraction':0.8,'bagging_freq':1,
              'num_threads':8,'min_data_in_leaf':20,'seed':0,'deterministic':True}
    return lgb.train(params, ds, num_boost_round=200)
def predict_yearly(model, y, h):
    y = np.asarray(y, float)
    scale = y[-1] if y[-1] != 0 else (np.mean(y) if np.mean(y) != 0 else 1.0)
    if not np.isfinite(scale) or scale == 0: scale = 1.0
    hist = list(y/scale); n0 = len(hist); out = []
    for k in range(h):
        t = len(hist)-1
        feat = [hist[t-L+1] for L in LAGS]
        w = np.array(hist[max(0,t-5):t+1])
        feat += [float(np.mean(w)), float(np.std(w)), float(hist[t]-hist[t-1]), float((n0+k)/(n0+h))]
        p = model.predict([feat])[0]
        hist.append(p); out.append(p*scale)
    out = np.array(out)
    if np.min(y) > 0: out = np.maximum(out, max(np.min(y)*0.1, 1e-2))
    return out
