#!/usr/bin/env python
"""Forecasting entrypoint: python forecast.py --input <dir> --output <csv>

Statistical ensemble (Theta/DynamicOptimizedTheta/AutoETS/naive family/
Holt family/AutoARIMA-where-affordable) with per-frequency weights learned on
a chronological training-only validation split (/work/ensemble.json), plus
optional artifact-based adjustments (LightGBM/torch) via /work/adjust.py.
All predictions are computed from --input at runtime.
"""
import argparse, json, os, sys, math, warnings
import numpy as np

warnings.filterwarnings("ignore")
WORK = os.path.dirname(os.path.abspath(__file__))


def load_records(input_dir):
    path = os.path.join(input_dir, "train.jsonl")
    recs = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                recs.append(json.loads(line))
    return recs


def _numpy_models(y, h, m):
    n = len(y)
    out = {}
    out["naive"] = np.full(h, y[-1], dtype=float)
    out["mean"] = np.full(h, float(y.mean()), dtype=float)
    if n >= 2:
        out["drift"] = y[-1] + np.arange(1, h + 1, dtype=float) * ((y[-1] - y[0]) / (n - 1.0))
    if m > 1 and n >= m:
        out["snaive"] = np.resize(y[-m:], h).astype(float)
    if m > 1 and n >= 2 * m:
        out["seasmean"] = np.resize(y[-m:].astype(float), h)
    k = min(n, max(4, m * 3))
    yy = y[-k:]
    b = np.polyfit(np.arange(k, dtype=float), yy, 1)
    out["lin"] = b[0] * np.arange(k, k + h, dtype=float) + b[1]
    return out


def _sf_models(y, h, m):
    from statsforecast.models import (Theta, DynamicOptimizedTheta, AutoETS,
        SeasonalNaive, HistoricAverage, RandomWalkWithDrift, SeasonalExponentialSmoothing,
        AutoARIMA, AutoTheta, OptimizedTheta, DynamicTheta, Holt, HoltWinters,
        WindowAverage, SeasonalWindowAverage, SimpleExponentialSmoothingOptimized,
        SeasonalExponentialSmoothingOptimized)
    cand = [("theta", Theta(season_length=m)), ("dot", DynamicOptimizedTheta(season_length=m)),
            ("ets", AutoETS(season_length=m)), ("snaive_sf", SeasonalNaive(season_length=m)),
            ("ha", HistoricAverage()), ("rwd", RandomWalkWithDrift())]
    if m > 1 and len(y) >= 2 * m + 2:
        cand.append(("ses", SeasonalExponentialSmoothing(season_length=m, alpha=0.3)))
    if m == 1 or len(y) <= 60:
        cand.append(("aarima", AutoARIMA(season_length=m)))
    cand += [("autotheta", AutoTheta(season_length=m)),
             ("otheta", OptimizedTheta(season_length=m)),
             ("dtheta", DynamicTheta(season_length=m)),
             ("holt", Holt()),
             ("sesopt", SimpleExponentialSmoothingOptimized()),
             ("winavg", WindowAverage(window_size=3))]
    if m > 1 and len(y) >= 2 * m + 2:
        cand += [("hwin", HoltWinters(season_length=m)),
                 ("seasopt", SeasonalExponentialSmoothingOptimized(season_length=m)),
                 ("seaswin", SeasonalWindowAverage(season_length=m, window_size=2))]
    out = {}
    for name, M in cand:
        try:
            out[name] = np.asarray(M.forecast(y=y, h=h)["mean"], dtype=float)
        except Exception:
            pass
    return out


def _get_w(weights, freq, name):
    by = weights.get("by_freq")
    if by:
        wts = by.get(freq) or weights.get("default") or {}
    else:
        wts = weights
    w = wts.get(name, None)
    if w is None:
        return 0.0
    return float(w)


def forecast_one(rec, weights, use_sf=True):
    y = np.asarray(rec["y"], dtype=float)
    h = int(rec["horizon"])
    m = max(1, int(rec.get("season_length", 1)))
    freq = rec.get("frequency", "OTHER")
    models = _numpy_models(y, h, m)
    if use_sf:
        try:
            models.update(_sf_models(y, h, m))
        except Exception:
            pass
    num = np.zeros(h, dtype=float)
    den = 0.0
    for name, p in models.items():
        w = _get_w(weights, freq, name)
        if w <= 0:
            continue
        p = np.asarray(p, dtype=float)
        if not np.all(np.isfinite(p)):
            continue
        num += w * p
        den += w
    if den <= 0:
        pred = np.full(h, y[-1], dtype=float)
    else:
        pred = num / den
    floor = max(1e-8, 1e-6 * float(np.mean(np.abs(y))))
    return np.maximum(pred, floor)


def _worker(args):
    rec, weights = args
    try:
        return forecast_one(rec, weights)
    except Exception:
        y = np.asarray(rec["y"], dtype=float)
        return np.full(int(rec["horizon"]), max(y[-1], 1e-8), dtype=float)


def load_weights():
    w = {"_default": 1.0}
    p = os.path.join(WORK, "ensemble.json")
    if os.path.exists(p):
        try:
            with open(p) as f:
                data = json.load(f)
            if isinstance(data, dict) and "by_freq" in data:
                w = data
            else:
                w.update({k: float(v) for k, v in data.items()})
        except Exception:
            pass
    return w


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()

    recs = load_records(args.input)
    weights = load_weights()

    adj = None
    adj_path = os.path.join(WORK, "adjust.py")
    if os.path.exists(adj_path):
        try:
            import importlib.util
            spec = importlib.util.spec_from_file_location("adjust", adj_path)
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            adj = mod.build_adjustment(recs, WORK)
        except Exception as e:
            print(f"adjustment disabled: {e}", file=sys.stderr)

    import multiprocessing as mp
    with mp.get_context("fork").Pool(args.workers) as pool:
        preds = pool.map(_worker, [(r, weights) for r in recs], chunksize=16)

    rows = ["origin_id,series_id,step,prediction"]
    oid = "origin_0"
    task_p = os.path.join(args.input, "task.json")
    if os.path.exists(task_p):
        try:
            with open(task_p) as f:
                oid = json.load(f).get("origin_id", oid)
        except Exception:
            pass
    for rec, p in zip(recs, preds):
        p = np.asarray(p, dtype=float)
        if adj is not None:
            try:
                p = adj(rec, p)
            except Exception:
                pass
        p = np.maximum(p, 1e-8)
        for i, v in enumerate(p, start=1):
            rows.append(f"{oid},{rec['series_id']},{i},{float(v):.10g}")
    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    with open(args.output, "w") as f:
        f.write("\n".join(rows) + "\n")
    print(f"wrote {len(rows)-1} rows to {args.output}")


if __name__ == "__main__":
    main()
