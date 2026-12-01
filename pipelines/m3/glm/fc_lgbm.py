import time, numpy as np, sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lib_forecast import deseason
import lightgbm as lgb

FREQ_MAP = {'YEARLY':0,'QUARTERLY':1,'MONTHLY':2,'OTHER':3}
CAT_MAP = {'MICRO':0,'MACRO':1,'DEMOGRAPHIC':2,'INDUSTRY':3,'FINANCE':4,'OTHER':5}

def make_row(y, m, pos, step, nlen):
    hist = y[:pos]
    L = len(hist)
    lvl = float(np.mean(hist[-min(12, L):])) or 1.0
    hnorm = [v / lvl for v in hist[-24:]]
    f = []
    for lg in (1,2,3,4,5,6,7,8,12,18,24):
        f.append(hnorm[-lg] if lg <= L else (hnorm[0] if hnorm else 1.0))
    for w in (3, 6, 12, 24):
        seg = hnorm[-min(w, L):]
        f.append(float(np.mean(seg)) if seg else 1.0)
        f.append(float(np.std(seg)) if seg else 0.0)
    for w in (6, 12, 24):
        seg = hnorm[-min(w, L):]
        f.append(float(np.polyfit(np.arange(len(seg)), seg, 1)[0]) if len(seg) >= 3 else 0.0)
    ys, fac = deseason(hist, m)
    if fac is not None:
        sidx = pos % m
        for k in range(m):
            f.append(float(fac[(sidx + k) % m]))
    else:
        f.extend([1.0] * m)
    t = np.arange(1, L + 1, dtype=float)
    if L >= 4:
        b1, b0 = np.polyfit(t, ys, 1)
    else:
        b1, b0 = 0.0, float(ys[-1]) if L else 1.0
    f += [float(b1), float(ys[-1] / lvl), float(np.median(ys) / lvl), float(np.min(ys) / lvl), float(np.max(ys) / lvl)]
    f += [step / 18.0, float(min(L, 200)) / 200.0, pos % m / max(m, 1)]
    return f

def gen_dataset(data, max_cutoffs=16):
    # data: list of (y_full, m, h, idx); targets must lie fully inside y_full
    X, Y = [], []
    for y, m, h, fr in data:
        n = len(y)
        if n < 2 * m + h + 2:
            continue
        starts = []
        c = n - h
        cnt = 0
        while c >= 2 * m + 1 and cnt < max_cutoffs:
            starts.append(c); c -= m; cnt += 1
        for pos in starts:
            lvl = float(np.mean(y[max(0,pos-12):pos])) or 1.0
            for step in range(1, h + 1):
                if pos + step - 1 >= n: continue
                row = make_row(y, m, pos, step, n) + [float(FREQ_MAP.get(fr,3)), 0.0]
                X.append(row); Y.append(y[pos + step - 1] / lvl)
    return np.array(X, float), np.array(Y, float)

PARAMS = dict(objective='mae', learning_rate=0.05, num_leaves=127, min_data_in_leaf=40,
              feature_fraction=0.9, bagging_fraction=0.8, bagging_freq=1, n_jobs=4, verbose=-1, seed=7)

def train_group(data, freq, params=PARAMS, rounds=1500):
    X, Y = gen_dataset(data)
    d = lgb.Dataset(X, label=Y)
    return lgb.train(params, d, num_boost_round=rounds)

def predict(bst, y, m, h, freq):
    n = len(y)
    Xp = []
    for step in range(1, h + 1):
        Xp.append(make_row(y, m, n, step, n) + [float(FREQ_MAP.get(freq,3)), 0.0])
    lvl = float(np.mean(y[-min(12, n):])) or 1.0
    out = bst.predict(np.array(Xp, float)) * lvl
    return np.maximum(out, 0)
