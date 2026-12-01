"""Shared feature/dataset utilities for GBM and neural models."""
import json
import numpy as np

FREQS = ["MONTHLY", "QUARTERLY", "YEARLY", "OTHER"]
CATS = ["MICRO", "MACRO", "INDUSTRY", "DEMOGRAPHIC", "FINANCE", "OTHER"]
EPS = 1e-6


def load_series(path="/task/train.jsonl"):
    return [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]


def prep(r, cut=None):
    y = np.asarray(r["y"], float)
    if cut is not None:
        y = y[:cut]
    return y, int(r["horizon"]), max(1, int(r.get("season_length") or 1))


def feats(y, t, s, freq, cat, h, j):
    """Features at origin t (inclusive) for horizon step j."""
    yt = max(y[t], EPS)
    f = []
    NLAG = 26
    maxlag = max(0, min(t, NLAG))
    for i in range(1, maxlag + 1):
        f.append(np.log(max(y[t - i], EPS) / yt))
    f += [np.nan] * (NLAG - maxlag)
    # rolling mean ratios
    for k in (min(s, t + 1), min(2 * s, t + 1), min(3, t + 1), min(6, t + 1)):
        f.append(np.log(max(np.mean(y[t - k + 1:t + 1]), EPS) / yt))
    # seasonal naive change
    if t - s >= 0:
        f.append(np.log(max(y[t - s], EPS) / yt))
    else:
        f.append(0.0)
    # log-linear slopes
    for k in (min(s, t + 1), min(2 * s, t + 1), min(3 * s, t + 1)):
        z = np.log(np.maximum(y[t - k + 1:t + 1], EPS))
        xx = np.arange(k) - (k - 1) / 2.0
        f.append(float((xx * (z - z.mean())).sum() / max((xx * xx).sum(), 1e-9)))
    # volatility of log diffs
    z = np.log(np.maximum(y[max(0, t - 2 * s):t + 1], EPS))
    d = np.diff(z)
    f.append(float(np.std(d)) if len(d) else 0.0)
    f.append(float(np.mean(np.abs(d))) if len(d) else 0.0)
    # last diff
    f.append(float(np.log(max(y[t], EPS) / max(y[t - 1], EPS))) if t >= 1 else 0.0)
    # meta
    f.append(float(FREQS.index(freq)) if freq in FREQS else 3.0)
    f.append(float(CATS.index(cat)) if cat in CATS else 5.0)
    f.append(float(s))
    f.append(float(j))
    f.append(float(t + 1))
    f.append(float(np.log(t + 1)))
    f.append(float(np.mean(y[max(0, t - s + 1):t + 1]) / yt))
    f.append(float(np.std(y[max(0, t - s + 1):t + 1]) / yt))
    return f


def build_examples(series, cut_of, stride=None):
    """Training examples: origins t <= cut - h, targets inside history up to cut."""
    X, Y, G, W = [], [], [], []
    for gi, r in enumerate(series):
        y, h, s = prep(r, cut_of.get(r["series_id"]))
        c = len(y)
        tmin = min(max(2 * s, 8), max(2, c - h - 1))
        st = stride or (1 if c <= 60 else 2)
        for t in range(tmin, c - h, st):
            if t < 2:
                continue
            yt = max(y[t], EPS)
            tgt = np.log(np.maximum(y[t + 1:t + 1 + h], EPS) / yt)
            for j in range(h):
                X.append(feats(y, t, s, r["frequency"], r["category"], h, j + 1))
                Y.append(tgt[j])
                G.append(gi)
                W.append(1.0)
    return (np.asarray(X, np.float32), np.asarray(Y, np.float32),
            np.asarray(G, np.int32), np.asarray(W, np.float32))


def predict_rows(series, cut_of=None):
    """Prediction rows at the end of each (possibly truncated) series."""
    X, meta = [], []
    for gi, r in enumerate(series):
        y, h, s = prep(r, cut_of.get(r["series_id"]))
        t = len(y) - 1
        for j in range(h):
            X.append(feats(y, t, s, r["frequency"], r["category"], h, j + 1))
            meta.append((gi, j))
    return np.asarray(X, np.float32), np.asarray(meta, np.int32)
