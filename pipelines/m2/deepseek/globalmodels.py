import numpy as np, warnings
warnings.filterwarnings("ignore")

def feats(y, m, t, k, sid_num):
    """features at origin index t (inclusive) for horizon k>=1, using log-ratios."""
    ly = np.log(np.maximum(y[:t+1], 1e-9))
    n = t + 1
    f = []
    def lr(lag):
        if n - 1 - lag >= 0: return ly[-1] - ly[-1-lag]
        return 0.0
    f += [lr(1), lr(2), lr(3)]
    f += [lr(m) if n > m else 0.0]
    if n >= m:
        f += [ly[-1] - ly[-m:].mean()]
    else:
        f += [0.0]
    if n >= 2 * m:
        f += [ly[-m:].mean() - ly[-2*m:-m].mean()]
        f += [np.std(np.diff(ly[-2*m:])) if n >= 2*m else 0.0]
        sl = np.polyfit(np.arange(m), ly[-m:], 1)[0] if m >= 2 else 0.0
        f += [sl]
        s = np.exp(ly[-m:] - ly[-m:].mean())
        f += [float(np.std(s)), float(np.max(s) - np.min(s))]
    else:
        f += [0.0, 0.0, 0.0, 0.0, 0.0]
    f += [np.std(np.diff(ly[-min(n,6):])) if n >= 3 else 0.0]
    f += [float(t % m), float(k), float(np.sin(2*np.pi*k/m)), float(np.cos(2*np.pi*k/m)), float(k % m), float(m), float(k * (f[10] if len(f) > 10 else 0.0))]
    f += [float(np.log(n)), sid_num]
    return f

NVAL = 22

def build_dataset(y, m, sid_num, max_t, hmax, tmin):
    """samples for origins t in [tmin, max_t], targets up to t+hmax <= len(y)"""
    n = len(y)
    X, Y, META = [], [], []
    for t in range(tmin, min(max_t, n - 2) + 1):
        f = feats(y, m, t, 1, sid_num)  # base features (k dependent ones re-done)
        for k in range(1, hmax + 1):
            if t + k >= n: break
            fk = feats(y, m, t, k, sid_num)
            tgt = np.log(np.maximum(y[t + k], 1e-9)) - np.log(np.maximum(y[t], 1e-9))
            X.append(fk); Y.append(tgt); META.append((t, k))
    return np.asarray(X, float), np.asarray(Y, float), META

def predict_origin(model, y, m, sid_num, t, hmax):
    n = len(y); out = []
    for k in range(1, hmax + 1):
        if t >= n: break
        f = np.asarray(feats(y, m, t, k, sid_num), float)[None, :]
        d = model.predict(f)[0]
        out.append(float(np.log(max(y[t], 1e-9)) + d))
    return np.exp(np.asarray(out))
