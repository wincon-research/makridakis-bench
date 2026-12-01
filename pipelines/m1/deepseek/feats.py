import numpy as np
EPS = 1e-9

def make_feats(y, s, T, k):
    """Features for origin T (last observed index) and horizon step k (1-based)."""
    n = T + 1
    ly = np.log(np.maximum(y[:n], EPS))
    lv = ly[-1]
    diffs = np.diff(ly) if n > 1 else np.array([0.0])
    f = {}
    for j in (1, 2, 3, 4, 6):
        f['lr%d' % j] = lv - ly[-1 - j] if n > j else 0.0
    for tag, w in (('s', s), ('2s', 2 * s), ('3s', 3 * s)):
        f['lr' + tag] = lv - ly[-1 - w] if (s > 1 and n > w) else 0.0
    for tag, w in (('2', 2), ('3', 3), ('5', 5), ('S', s), ('2S', 2 * s)):
        w = max(1, int(w))
        f['lm' + tag] = lv - np.mean(ly[-w:]) if n >= 1 else 0.0
    for tag, w in (('4', 4), ('S', s), ('2S', 2 * s)):
        w = max(2, int(w))
        d = diffs[-w:]
        f['sd' + tag] = float(np.std(d)) if len(d) > 1 else 0.0
    f['sdall'] = float(np.std(diffs)) if len(diffs) > 1 else 0.0
    f['mdS'] = float(np.mean(diffs[-max(1, int(s)):]))
    f['mdAll'] = float(np.mean(diffs))
    for tag, w in (('S', s), ('2S', 2 * s), ('5', 5)):
        w = max(2, int(w)); w = min(w, n)
        x = np.arange(w)
        f['sl' + tag] = float(np.polyfit(x, ly[-w:], 1)[0]) if w >= 2 else 0.0
    # seasonal structure
    if s > 1 and n >= 2 * s:
        z = ly[-2 * s:]
        ph = np.array([np.mean(z[i::s]) for i in range(s)])
        f['seasamp'] = float(np.std(ph) / (np.std(z) + EPS))
        f['seaslast'] = float(lv - np.mean(ph))
        # mean of diffs at same phase
        f['seasdif'] = float(np.mean(z[s:] - z[:-s]))
    else:
        f['seasamp'] = 0.0; f['seaslast'] = 0.0; f['seasdif'] = 0.0
    # autocorrelations
    if len(diffs) >= 4:
        d = diffs - np.mean(diffs)
        v = np.dot(d, d) + EPS
        f['ac1'] = float(np.dot(d[1:], d[:-1]) / v)
    else:
        f['ac1'] = 0.0
    if s > 1 and len(diffs) > s + 2:
        d = diffs - np.mean(diffs); v = np.dot(d, d) + EPS
        f['acs'] = float(np.dot(d[s:], d[:-s]) / v)
    else:
        f['acs'] = 0.0
    # level / shape
    f['lvl'] = lv
    f['logn'] = float(np.log(max(n, 2)))
    f['pos'] = float(T) / max(n, 2)
    span = np.max(ly) - np.min(ly)
    f['relrange'] = float((lv - np.min(ly)) / (span + EPS))
    f['k'] = int(k)
    f['s'] = int(s)
    f['ks'] = float(k) / max(s, 1)
    return f

FKEYS = None
CATS = ['freq_code', 'cat_code']

def to_matrix(rows, keys):
    X = np.array([[r[k] for k in keys] for r in rows], dtype=np.float64)
    return X

def all_keys():
    y = np.abs(np.random.RandomState(0).randn(60)) + 1.0
    f = make_feats(y, 12, 59, 1)
    return list(f.keys())
