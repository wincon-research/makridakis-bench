#!/usr/bin/env python
"""M5-style hierarchical retail forecaster.
Direct multi-horizon LightGBM (tweedie) per forecast-week group on origin-anchored features,
optionally blended with a GPU-trained MLP; falls back to a seasonal weekday-mean baseline when
fitted artifacts are unavailable. All predictions are computed from --input."""
import argparse, json, os, sys
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(HERE, 'models')
CAT_COLS = ['dept_id', 'cat_id', 'store_id', 'state_id']


def load_data(inp):
    ys, rows = [], []
    with open(os.path.join(inp, 'train.jsonl')) as f:
        for line in f:
            if not line.strip():
                continue
            d = json.loads(line)
            ys.append(np.nan_to_num(np.asarray(d.pop('y'), dtype=np.float32)))
            rows.append(d)
    meta = pd.DataFrame(rows)
    N = len(ys)
    T = max(len(y) for y in ys)
    Y = np.zeros((N, T), np.float32)
    for k, y in enumerate(ys):
        if len(y):
            Y[k, T - len(y):] = y
    H = int(meta['horizon'].max()) if 'horizon' in meta else 28
    for c in ['item_id'] + CAT_COLS:
        if c not in meta:
            meta[c] = 'NA'
    # calendar
    cpath = os.path.join(inp, 'calendar.csv')
    if os.path.exists(cpath):
        cal = pd.read_csv(cpath)
    else:
        cal = pd.DataFrame({'date': pd.date_range('2011-01-29', periods=T + H).strftime('%Y-%m-%d')})
    if len(cal) < T + H:
        last = pd.to_datetime(cal['date'].iloc[-1])
        ext = pd.DataFrame({'date': pd.date_range(last + pd.Timedelta(days=1), periods=T + H - len(cal)).strftime('%Y-%m-%d')})
        cal = pd.concat([cal, ext], ignore_index=True)
    cal = cal.iloc[:T + H].reset_index(drop=True)
    dates = pd.to_datetime(cal['date'])
    if 'wm_yr_wk' not in cal or cal['wm_yr_wk'].isna().any():
        wk = ((np.arange(len(cal))) // 7).astype(np.int64)
        if 'wm_yr_wk' in cal:
            known = cal['wm_yr_wk'].notna().values
            wkv = cal['wm_yr_wk'].values.astype(float)
            mx = np.nanmax(wkv) if known.any() else 0
            add = np.cumsum(~known) // 7 + 1
            wkv = np.where(known, wkv, mx + 100000 + add)
            wk = wkv.astype(np.int64)
        cal['wm_yr_wk'] = wk
    for c in ['event_name_1', 'event_type_1', 'event_name_2', 'event_type_2']:
        if c not in cal:
            cal[c] = np.nan
    skeys = {}
    kp = os.path.join(inp, 'calendar_state_keys.json')
    if os.path.exists(kp):
        skeys = json.load(open(kp))
    # prices
    P = np.full((N, T + H), np.nan, np.float32)
    ppath = os.path.join(inp, 'sell_prices.csv')
    if os.path.exists(ppath):
        sp = pd.read_csv(ppath)
        stores = pd.Index(meta['store_id'].unique())
        items = pd.Index(meta['item_id'].unique())
        sc = stores.get_indexer(sp['store_id'])
        ic = items.get_indexer(sp['item_id'])
        lut = np.full((len(stores), len(items)), -1, np.int64)
        lut[stores.get_indexer(meta['store_id']), items.get_indexer(meta['item_id'])] = np.arange(N)
        weeks = np.unique(cal['wm_yr_wk'].values)
        wc = np.searchsorted(weeks, sp['wm_yr_wk'].values)
        wc_ok = (wc < len(weeks))
        wc_ok &= weeks[np.minimum(wc, len(weeks) - 1)] == sp['wm_yr_wk'].values
        ok = (sc >= 0) & (ic >= 0) & wc_ok
        sidx = np.where(ok, lut[np.maximum(sc, 0), np.maximum(ic, 0)], -1)
        ok &= sidx >= 0
        PW = np.full((N, len(weeks)), np.nan, np.float32)
        PW[sidx[ok], wc[ok]] = sp['sell_price'].values[ok].astype(np.float32)
        P = PW[:, np.searchsorted(weeks, cal['wm_yr_wk'].values)]
        P = pd.DataFrame(P).ffill(axis=1).values.astype(np.float32)
    return dict(Y=Y, meta=meta, cal=cal, dates=dates, P=P, H=H, skeys=skeys)


def make_maps(D):
    maps = {}
    for c in CAT_COLS:
        maps[c] = sorted(D['meta'][c].astype(str).unique().tolist())
    cal = D['cal']
    for c in ['event_name_1', 'event_type_1']:
        vals = set(cal[c].dropna().astype(str).tolist())
        c2 = c.replace('_1', '_2')
        vals |= set(cal[c2].dropna().astype(str).tolist())
        maps[c] = sorted(vals)
    return maps


def _code(vals, lst):
    m = {v: k for k, v in enumerate(lst)}
    return np.array([m.get(str(v), -1) if not (isinstance(v, float) and np.isnan(v)) else -1 for v in vals], np.int32)


def build_ctx(D, maps, Tend=None):
    """Context using only sales before Tend (exclusive)."""
    Yfull = D['Y']
    T = Yfull.shape[1] if Tend is None else Tend
    H = D['H']
    Y = np.ascontiguousarray(Yfull[:, :T])
    N = Y.shape[0]
    c = dict(T=T, H=H, N=N, Y=Y)
    z = np.zeros((N, 1))
    c['CS'] = np.concatenate([z, np.cumsum(Y, axis=1, dtype=np.float64)], axis=1).astype(np.float32)
    c['CS2'] = np.concatenate([z, np.cumsum(Y.astype(np.float64) ** 2, axis=1)], axis=1)
    nzm = Y > 0
    c['CNZ'] = np.concatenate([z, np.cumsum(nzm, axis=1, dtype=np.float64)], axis=1).astype(np.float32)
    idx = np.where(nzm, np.arange(T, dtype=np.int32)[None, :], -1)
    c['LAST'] = np.maximum.accumulate(idx, axis=1).astype(np.int32)
    first = np.where(nzm.any(1), nzm.argmax(1), T).astype(np.int32)
    c['FIRST'] = first
    meta = D['meta']
    P = D['P'][:, :T + H]
    if P.shape[1] < T + H:
        P = np.concatenate([P, np.repeat(P[:, -1:], T + H - P.shape[1], 1)], 1)
    c['P'] = P
    P0 = np.nan_to_num(P).astype(np.float64)
    c['PCS'] = np.concatenate([z, np.cumsum(P0, axis=1)], axis=1)
    c['PCN'] = np.concatenate([z, np.cumsum(~np.isnan(P), axis=1, dtype=np.float64)], axis=1).astype(np.float32)
    with np.errstate(all='ignore'):
        c['PMAX'] = np.nanmax(np.where(np.isnan(P), -np.inf, P), axis=1)
        c['PMAX'] = np.where(np.isfinite(c['PMAX']), c['PMAX'], np.nan).astype(np.float32)
    # groups
    gi = pd.factorize(meta['item_id'])[0]
    gsd = pd.factorize(meta['store_id'].astype(str) + '|' + meta['dept_id'].astype(str))[0]
    gs = pd.factorize(meta['store_id'])[0]
    gst = pd.factorize(meta['state_id'])[0]
    c['gi'], c['gsd'], c['gs'], c['gst'] = gi, gsd, gs, gst

    def agg(g):
        ng = g.max() + 1
        A = np.zeros((ng, T), np.float64)
        np.add.at(A, g, Y) if ng * T < 1 else None
        df = pd.DataFrame(Y).groupby(g).sum().values
        return np.concatenate([np.zeros((ng, 1)), np.cumsum(df, axis=1, dtype=np.float64)], axis=1)
    c['CSI'] = agg(gi)
    c['CSSD'] = agg(gsd)
    c['CSS'] = agg(gs)
    cnt_i = np.bincount(gi).astype(np.float64)
    c['CNTI'] = cnt_i
    c['CNTSD'] = np.bincount(gsd).astype(np.float64)
    with np.errstate(all='ignore'):
        PI = pd.DataFrame(P).groupby(gi).mean().values.astype(np.float32)
    c['PI'] = PI
    # calendar
    cal = D['cal'].iloc[:T + H]
    dates = pd.to_datetime(cal['date'])
    c['wday'] = dates.dt.dayofweek.values.astype(np.int32)
    c['month'] = dates.dt.month.values.astype(np.int32)
    c['mday'] = dates.dt.day.values.astype(np.int32)
    c['woy'] = dates.dt.isocalendar().week.values.astype(np.int32)
    c['doy'] = dates.dt.dayofyear.values.astype(np.int32)
    c['ev1'] = _code(cal['event_name_1'].values, maps['event_name_1'])
    c['evt1'] = _code(cal['event_type_1'].values, maps['event_type_1'])
    c['ev2'] = _code(cal['event_name_2'].values, maps['event_name_1'])
    states = pd.unique(meta['state_id'])
    snap = np.zeros((len(states), T + H), np.float32)
    for k, s in enumerate(states):
        col = D['skeys'].get(s)
        if col is not None and col in cal:
            snap[k] = cal[col].fillna(0).values[:T + H]
    c['snap'] = snap
    for col in CAT_COLS:
        c[col] = _code(meta[col].astype(str).values, maps[col])
    return c


FEATS = None


def feats(c, i, o, d):
    """Features for series index i, origin o (last observed day index) and target day index d (>o)."""
    i = np.asarray(i); o = np.asarray(o); d = np.asarray(d)
    h = d - o
    L = 7 * ((h + 6) // 7)
    F = {}

    def g(M, r, t):
        return M[r, np.clip(t, 0, M.shape[1] - 1)]

    def rm(M, r, end, w):
        return ((g(M, r, end + 1) - g(M, r, end + 1 - w)) / w).astype(np.float32)

    F['h'] = h
    for w in (7, 14, 28, 56, 112, 364):
        F['rm%d' % w] = rm(c['CS'], i, o, w)
    F['std28'] = np.sqrt(np.maximum(rm(c['CS2'], i, o, 28) - F['rm28'].astype(np.float64) ** 2, 0))
    F['nz28'] = rm(c['CNZ'], i, o, 28)
    F['nz112'] = rm(c['CNZ'], i, o, 112)
    F['dsl'] = np.minimum(o - g(c['LAST'], i, o), 400)
    F['age'] = np.minimum(o - c['FIRST'][i], 3000)
    for k in range(7):
        F['y%d' % k] = g(c['Y'], i, o - k)
    wl = [g(c['Y'], i, d - L - 7 * k) for k in range(8)]
    for k in range(4):
        F['wl%d' % k] = wl[k]
    F['wm4'] = (wl[0] + wl[1] + wl[2] + wl[3]) / 4
    F['wm8'] = sum(wl) / 8
    F['ya7'] = rm(c['CS'], i, d - 364 + 3, 7)
    F['ya28o'] = rm(c['CS'], i, o - 364, 28)
    F['ya28d'] = rm(c['CS'], i, d - 364 + 14, 28)
    F['r7_28'] = F['rm7'] / (F['rm28'] + 0.01)
    F['r28_112'] = F['rm28'] / (F['rm112'] + 0.01)
    gi = c['gi'][i]; gsd = c['gsd'][i]; gs = c['gs'][i]
    ci = c['CNTI'][gi]
    F['it_rm7'] = rm(c['CSI'], gi, o, 7) / ci
    F['it_rm28'] = rm(c['CSI'], gi, o, 28) / ci
    itw = sum((g(c['CSI'], gi, d - L - 7 * k + 1) - g(c['CSI'], gi, d - L - 7 * k)) for k in range(4)) / 4
    F['it_wm4'] = itw / ci
    F['it_ya'] = rm(c['CSI'], gi, d - 364 + 14, 28) / (rm(c['CSI'], gi, o - 364, 28) + 0.1)
    sd28 = rm(c['CSSD'], gsd, o, 28)
    F['sd_rm28'] = sd28 / c['CNTSD'][gsd]
    F['sd_r7'] = rm(c['CSSD'], gsd, o, 7) / (sd28 + 0.1)
    sdw = sum((g(c['CSSD'], gsd, d - L - 7 * k + 1) - g(c['CSSD'], gsd, d - L - 7 * k)) for k in range(4)) / 4
    F['sd_wd'] = sdw / (sd28 + 0.1)
    F['sd_ya'] = rm(c['CSSD'], gsd, d - 364 + 14, 28) / (rm(c['CSSD'], gsd, o - 364, 28) + 0.1)
    F['sd_yaw'] = rm(c['CSSD'], gsd, d - 364 + 3, 7) / (rm(c['CSSD'], gsd, o - 364, 28) + 0.1)
    s28 = rm(c['CSS'], gs, o, 28)
    F['s_r7'] = rm(c['CSS'], gs, o, 7) / (s28 + 0.1)
    sw = sum((g(c['CSS'], gs, d - L - 7 * k + 1) - g(c['CSS'], gs, d - L - 7 * k)) for k in range(4)) / 4
    F['s_wd'] = sw / (s28 + 0.1)
    p = g(c['P'], i, d)
    F['price'] = p
    with np.errstate(all='ignore'):
        pm = (g(c['PCS'], i, o + 1) - g(c['PCS'], i, o + 1 - 28)) / (g(c['PCN'], i, o + 1) - g(c['PCN'], i, o + 1 - 28))
        F['p_rel28'] = p / pm
        F['p_relmax'] = p / c['PMAX'][i]
        F['p_relitem'] = p / g(c['PI'], gi, d)
        F['p_relo'] = p / g(c['P'], i, o)
    for nm in ('wday', 'month', 'mday', 'woy', 'ev1', 'evt1', 'ev2'):
        F[nm] = c[nm][d]
    F['ev1_next'] = c['ev1'][np.minimum(d + 1, len(c['ev1']) - 1)]
    F['ev1_prev'] = c['ev1'][np.maximum(d - 1, 0)]
    F['snap'] = c['snap'][c['gst'][i], d]
    # snap share in feature window (same weekday lags are affected by snap)
    for col in CAT_COLS:
        F[col] = c[col][i]
    names = list(F.keys())
    X = np.empty((len(i), len(names)), np.float32)
    for k, n in enumerate(names):
        X[:, k] = F[n]
    X[~np.isfinite(X)] = np.nan
    return X, names


CATF = ['ev1', 'evt1', 'ev2', 'ev1_next', 'ev1_prev'] + CAT_COLS


def baseline(c):
    """Seasonal weekday mean of last 8 weeks blended with 28-day level."""
    Y, T, H = c['Y'], c['T'], c['H']
    out = np.zeros((c['N'], H), np.float32)
    for h in range(1, H + 1):
        d = T - 1 + h
        L = 7 * ((h + 6) // 7)
        idx = [d - L - 7 * k for k in range(8)]
        idx = [t for t in idx if t >= 0]
        out[:, h - 1] = Y[:, idx].mean(1) if idx else 0
    lvl = Y[:, max(T - 28, 0):].mean(1, keepdims=True)
    return 0.7 * out + 0.3 * lvl


def predict_lgb(c, model_dir, cfg):
    import lightgbm as lgb
    N, T, H = c['N'], c['T'], c['H']
    out = np.zeros((N, H), np.float32)
    ng = cfg['n_groups']
    ii = np.arange(N)
    for h in range(1, H + 1):
        gk = min((h - 1) // 7, ng - 1)
        X, names = feats(c, ii, np.full(N, T - 1), np.full(N, T - 1 + h))
        preds = []
        for mf in cfg['models'][gk]:
            bst = predict_lgb.cache.get(mf)
            if bst is None:
                bst = lgb.Booster(model_file=os.path.join(model_dir, mf))
                predict_lgb.cache[mf] = bst
            preds.append(bst.predict(X, num_threads=8))
        out[:, h - 1] = np.mean(preds, 0)
    return out
predict_lgb.cache = {}


def predict_nn(c, model_dir, cfg):
    import torch
    sys.path.insert(0, HERE)
    from nn_model import nn_predict
    return nn_predict(c, model_dir, cfg, feats)


def forecast(D, model_dir=MODEL_DIR, Tend=None):
    cfgp = os.path.join(model_dir, 'config.json')
    cfg = json.load(open(cfgp)) if os.path.exists(cfgp) else None
    maps = cfg['maps'] if cfg else make_maps(D)
    c = build_ctx(D, maps, Tend)
    base = baseline(c)
    pred = base
    if cfg:
        try:
            pl = predict_lgb(c, model_dir, cfg)
            pred = pl
            wn = cfg.get('w_nn', 0.0)
            if wn > 0:
                try:
                    pn = predict_nn(c, model_dir, cfg)
                    pred = (1 - wn) * pl + wn * pn
                except Exception as e:
                    print('nn failed', repr(e), file=sys.stderr)
            wb = cfg.get('w_base', 0.0)
            pred = (1 - wb) * pred + wb * base
            pred = pred * cfg.get('scale', 1.0)
        except Exception as e:
            print('lgb failed, baseline used', repr(e), file=sys.stderr)
            pred = base
    pred = np.nan_to_num(pred, nan=0.0, posinf=0.0, neginf=0.0)
    return np.maximum(pred, 0).astype(np.float64), c


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--input', default='/task')
    ap.add_argument('--output', default='/work/submission.csv')
    a = ap.parse_args()
    D = load_data(a.input)
    pred, c = forecast(D)
    N, H = pred.shape
    origin = 'origin_0'
    tp = os.path.join(a.input, 'task.json')
    if os.path.exists(tp):
        origin = json.load(open(tp)).get('origin_id', origin)
    sid = D['meta']['series_id'].values
    hz = D['meta']['horizon'].values.astype(int) if 'horizon' in D['meta'] else np.full(N, H)
    step = np.tile(np.arange(1, H + 1), N)
    keep = step <= np.repeat(hz, H)
    df = pd.DataFrame({'origin_id': origin, 'series_id': np.repeat(sid, H)[keep], 'step': step[keep],
                       'prediction': np.round(pred.reshape(-1)[keep], 4)})
    df.to_csv(a.output, index=False)
    print('wrote', a.output, df.shape, 'mean', df.prediction.mean())


if __name__ == '__main__':
    main()
