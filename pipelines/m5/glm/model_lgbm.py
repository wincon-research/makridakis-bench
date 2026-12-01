import sys, time, json, os
import numpy as np
import pandas as pd
sys.path.insert(0, '/work')

LAGS_FULL = [1,2,3,4,5,6,7,14,21,28,35,42,49,56,63,70,91,98,105,112,126,140,147,168,182,196,210,224,252,273,292,301,329,336,364]
LAGS_SAFE = [28,29,30,31,32,33,34,35,42,49,56,63,70,77,84,91,98,105,112,119,126,140,147,168,182,196,210,224,252,273,292,301,329,336,364,371,392]
ROLLS = [(7,28),(14,28),(28,28),(60,28),(91,28),(180,28),(364,28),(7,364),(28,364)]
CATS = ['item_code','store_code','dept_code','cat_code','state_code','wday','month','et1','et2']

class FeatureCtx:
    def __init__(self, Y, meta, cal, PM, snap_map, horizon=28):
        self.meta = meta
        n, T = Y.shape
        self.n = n; self.T = T; self.horizon = horizon
        self.Tc = len(cal)
        self.wday = cal['wday'].values.astype(np.int16)
        self.month = cal['month'].values.astype(np.int16)
        self.doy = pd.DatetimeIndex(cal['date']).dayofyear.values.astype(np.int16)
        ev1 = cal['event_type_1'].fillna('none')
        ev2 = cal['event_type_2'].fillna('none')
        self.et1 = pd.factorize(ev1)[0].astype(np.int16)
        self.et2 = pd.factorize(ev2)[0].astype(np.int16)
        self.evflag = ((cal['event_name_1'].notna()) | (cal['event_name_2'].notna())).values.astype(np.int8)
        self.snap = np.zeros((n, self.Tc), dtype=np.int8)
        for st, col in snap_map.items():
            m = (meta['state_id'] == st).values
            self.snap[m] = cal[col].values.astype(np.int8)[None, :]
        self.PM = PM
        self.Tp = PM.shape[1]
        pmean = np.nanmean(PM, axis=1)
        self.price_norm = np.nan_to_num(PM / np.maximum(pmean[:, None], 1e-6), nan=1.0).astype(np.float32)
        self.item_code = pd.factorize(meta['item_id'])[0].astype(np.int16)
        self.store_code = pd.factorize(meta['store_id'])[0].astype(np.int16)
        self.dept_code = pd.factorize(meta['dept_id'])[0].astype(np.int16)
        self.cat_code = pd.factorize(meta['cat_id'])[0].astype(np.int16)
        self.state_code = pd.factorize(meta['state_id'])[0].astype(np.int16)
        self.hist = None

    def set_hist(self, hist):
        self.hist = hist.astype(np.float32)


def day_matrix(ctx, d, minlag=28):
    'Features for target day d; if minlag>=horizon all features come from day < d-minlag+1.'
    H = ctx.hist
    n = ctx.n
    LAGS = LAGS_FULL if minlag <= 1 else LAGS_SAFE
    cols = {}
    for L in LAGS:
        cols['lag%d' % L] = H[:, d - L]
    S = max(minlag, 28)
    cs = np.cumsum(H, axis=1)
    cs2 = np.cumsum(H * H, axis=1)
    zeros = np.zeros(n, dtype=np.float32)
    for W, SH in ROLLS:
        hi = cs[:, d - SH]; hi2 = cs2[:, d - SH]
        lo = cs[:, d - SH - W] if d - SH - W >= 0 else zeros
        lo2 = cs2[:, d - SH - W] if d - SH - W >= 0 else zeros
        m = (hi - lo) / W
        v = np.maximum((hi2 - lo2) / W - m * m, 0.0)
        cols['rm%d_%d' % (W, SH)] = m
        cols['rs%d_%d' % (W, SH)] = np.sqrt(v)
    # same-weekday means at safe offsets (d - 28 - 7k)
    for k in (0, 1, 2, 3):
        cols['sdw%d' % k] = H[:, d - 28 - 7 * k]
    wm = np.zeros(n, dtype=np.float32)
    for k in range(0, 8):
        wm += H[:, d - 28 - 7 * k]
    cols['sdwm8'] = wm / 8.0
    cols['trend28_364'] = cols['rm28_28'] / (cols['rm364_28'] + 1e-2)
    cols['trend7_28'] = cols['rm7_28'] / (cols['rm28_28'] + 1e-2)
    pi = min(d, ctx.Tp - 1)
    cols['price'] = ctx.price_norm[:, pi]
    cols['price_d7'] = ctx.price_norm[:, pi] - ctx.price_norm[:, max(d - 7, 0)]
    cols['price_d28'] = ctx.price_norm[:, pi] - ctx.price_norm[:, max(d - 28, 0)]
    j = min(d, ctx.Tc - 1)
    cols['snap'] = ctx.snap[:, j].astype(np.float32)
    df = pd.DataFrame(cols, index=range(n))
    df['wday'] = np.int16(ctx.wday[j])
    df['month'] = np.int16(ctx.month[j])
    df['doy'] = np.int16(ctx.doy[j])
    df['et1'] = np.int16(ctx.et1[j])
    df['et2'] = np.int16(ctx.et2[j])
    df['evflag'] = np.int8(ctx.evflag[j])
    df['item_code'] = ctx.item_code
    df['store_code'] = ctx.store_code
    df['dept_code'] = ctx.dept_code
    df['cat_code'] = ctx.cat_code
    df['state_code'] = ctx.state_code
    df['age'] = np.float32(d)
    return df


def build_train(ctx, day_idx, minlag=28):
    frames = [day_matrix(ctx, d, minlag) for d in day_idx]
    X = pd.concat(frames, axis=0, ignore_index=True)
    y = np.concatenate([ctx.hist[:, d] for d in day_idx]).astype(np.float64)
    return X, y


def train_lgbm(X, y, params, rounds, cats=CATS, valid=None):
    import lightgbm as lgb
    for c in cats:
        X[c] = X[c].astype('category')
    dtrain = lgb.Dataset(X, label=y, categorical_feature=cats, free_raw_data=False)
    dval = None
    if valid is not None:
        Xv, yv = valid
        for c in cats:
            Xv[c] = Xv[c].astype('category')
        dval = lgb.Dataset(Xv, label=yv, categorical_feature=cats, reference=dtrain)
    t0 = time.time()
    cb = [lgb.early_stopping(60, verbose=False)] if dval is not None else None
    m = lgb.train(params, dtrain, num_boost_round=rounds,
                  valid_sets=[dval] if dval is not None else None, callbacks=cb)
    print('lgbm train', round(time.time()-t0, 1), 's rounds', m.num_trees(), flush=True)
    return m


def direct_predict(ctx, model, start, horizon, minlag=28, cats=CATS):
    'No-recursion prediction: every step uses only history < start.'
    pred = np.zeros((ctx.n, horizon), dtype=np.float32)
    for s in range(horizon):
        f = day_matrix(ctx, start + s, minlag)
        for c in cats:
            f[c] = f[c].astype('category')
        p = model.predict(f)
        pred[:, s] = np.maximum(np.nan_to_num(p, nan=0.0), 0.0)
    return pred


def recursive_predict(ctx, model, start, horizon, minlag=1, cats=CATS):
    pred = np.zeros((ctx.n, horizon), dtype=np.float32)
    for s in range(horizon):
        d = start + s
        f = day_matrix(ctx, d, minlag)
        for c in cats:
            f[c] = f[c].astype('category')
        p = np.maximum(np.nan_to_num(model.predict(f), nan=0.0), 0.0)
        pred[:, s] = p
        ctx.hist[:, d] = p
    return pred
