#!/usr/bin/env python3
"""Statistical ensemble with a LightGBM direct-horizon blend on seasonal series."""
import argparse
import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from statsforecast import StatsForecast
from statsforecast.models import (
    AutoETS,
    DynamicOptimizedTheta,
    Naive,
    RandomWalkWithDrift,
)

warnings.filterwarnings("ignore")

LAGS = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 15, 18, 24, 36]
# Blend weights chosen on a chronological last-horizon holdout.
# stat_w is the weight on the statistical forecast; the rest is LightGBM.
POLICY = {
    # (dot, ets, rwd, lgb_weight)
    "MONTHLY": (0.7, 0.3, 0.0, 0.40),
    "QUARTERLY": (0.4, 0.6, 0.0, 0.25),
    "YEARLY": (0.6, 0.0, 0.4, 0.3),
    "OTHER": (0.5, 0.5, 0.0, 0.5),
}


def feats(hist, season, step, cat_code):
    hist = np.asarray(hist, dtype=np.float64)
    L = len(hist)
    season = max(int(season), 1)
    scale = float(np.mean(hist[-season:])) if L else 1.0
    if not np.isfinite(scale) or scale <= 1e-8:
        scale = float(np.mean(hist)) if L and np.mean(hist) > 1e-8 else 1.0
    hs = hist / scale
    f = []
    last = hs[-1] if L else 0.0
    for lag in LAGS:
        f.append(hs[-lag] if L >= lag else last)
    f.append(hs[-season] if L >= season else last)
    f.append(hs[-2 * season] if L >= 2 * season else last)
    if season > 1 and L >= season:
        w = hs[-season:]
    else:
        w = hs[-min(L, 6):] if L else np.zeros(1)
    f.append(float(np.mean(w)))
    f.append(float(np.std(w)) if len(w) else 0.0)
    f.append(float(np.mean(hs[-3:])) if L else 0.0)
    f.append(float(np.mean(hs[-min(6, L):])) if L else 0.0)
    f.append(float(hs[-1] - hs[-1 - season]) if L > season else 0.0)
    f.append(float(np.log1p(L)))
    f.append(step / 18.0)
    f.append(float((hs[-1] - hs[-6]) / 5.0) if L >= 6 else 0.0)
    f.append(float(cat_code) / 6.0)
    f.append(float(last))
    # step-aligned seasonal anchors and a linear drift projection
    def _at(k_back):
        pos = L - k_back * season + (step - 1) % season
        if 0 <= pos < L:
            return float(hs[pos])
        return float(last)
    sn1, sn2, sn3 = _at(1), _at(2), _at(3)
    f.append(sn1)
    f.append(sn2)
    f.append((sn1 + sn2 + sn3) / 3.0)
    if L >= 2:
        drift = (hist[-1] - hist[0]) / (L - 1)
        f.append(float((hist[-1] + step * drift) / scale))
    else:
        f.append(float(last))
    return np.asarray(f, dtype=np.float32), scale


def build_df(records):
    rows = []
    for o in records:
        y = np.asarray(o["y"], dtype=np.float64)
        uid = o["series_id"]
        for t, v in enumerate(y):
            rows.append((uid, t, float(v)))
    return pd.DataFrame(rows, columns=["unique_id", "ds", "y"])


def forecast_group(records):
    h = int(records[0]["horizon"])
    s = max(int(records[0]["season_length"]), 1)
    freq = records[0]["frequency"]
    dot_w, ets_w, rwd_w, lgb_w = POLICY.get(freq, (0.5, 0.5, 0.0, 0.0))
    # renormalize stat weights to sum to 1, then mix with lgb
    stat_mass = dot_w + ets_w + rwd_w
    df = build_df(records)
    models = [
        DynamicOptimizedTheta(season_length=s),
        AutoETS(season_length=s),
        RandomWalkWithDrift(),
        Naive(),
    ]
    sf = StatsForecast(models=models, freq=1, n_jobs=8, fallback_model=Naive())
    fc = sf.forecast(df=df, h=h).reset_index()
    out = {}
    last_map = {o["series_id"]: float(o["y"][-1]) for o in records}
    for uid, sub in fc.groupby("unique_id", sort=False):
        sub = sub.sort_values("ds")
        parts = {
            "dot": sub["DynamicOptimizedTheta"].to_numpy(dtype=np.float64)[:h],
            "ets": sub["AutoETS"].to_numpy(dtype=np.float64)[:h],
            "rwd": sub["RWD"].to_numpy(dtype=np.float64)[:h],
            "naive": sub["Naive"].to_numpy(dtype=np.float64)[:h],
        }
        stat = (
            dot_w * parts["dot"] + ets_w * parts["ets"] + rwd_w * parts["rwd"]
        ) / stat_mass
        naive = parts["naive"]
        bad = ~np.isfinite(stat)
        if bad.any():
            fill = np.where(np.isfinite(naive), naive, 0.0)
            stat = stat.copy()
            stat[bad] = fill[bad]
        out[uid] = np.maximum(stat, 0.0)
    return out, lgb_w


def lgb_predict(records, booster, cat_map):
    h = int(records[0]["horizon"])
    s = max(int(records[0]["season_length"]), 1)
    xs = []
    scales = []
    ids = []
    for o in records:
        y = np.asarray(o["y"], dtype=np.float64)
        code = cat_map.get(o["category"], -1)
        for step in range(1, h + 1):
            f, scale = feats(y, s, step, code)
            xs.append(f)
            scales.append(scale)
            ids.append(o["series_id"])
    X = np.vstack(xs)
    # boosters may be a list of (Booster, transform) with transform in {ratio, log}
    specs = booster if isinstance(booster, list) else [(booster, "ratio")]
    acc = None
    for item in specs:
        if isinstance(item, tuple):
            m, transform = item
        else:
            m, transform = item, "ratio"
        raw = m.predict(X)
        if transform == "log":
            ratios = np.exp(np.clip(raw, -5.0, 5.0))
        else:
            ratios = np.maximum(raw, 0.0)
        acc = ratios if acc is None else acc + ratios
    pred = (acc / len(specs)) * np.asarray(scales)
    out = {}
    i = 0
    for o in records:
        out[o["series_id"]] = pred[i : i + h]
        i += h
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True, type=Path)
    ap.add_argument("--output", required=True, type=Path)
    args = ap.parse_args()
    task = json.loads((args.input / "task.json").read_text())
    origin = task["origin_id"]
    here = Path(__file__).resolve().parent
    meta_path = here / "lgb_meta.json"
    cat_map = {}
    boosters = {}
    if meta_path.exists():
        meta = json.loads(meta_path.read_text())
        cat_map = meta["cat_map"]
        import lightgbm as lgb

        for freq, rel in meta["models"].items():
            rels = rel if isinstance(rel, list) else [rel]
            transforms = meta.get("transforms", {})
            boosters[freq] = [
                (lgb.Booster(model_file=str(here / r)), transforms.get(r, "ratio"))
                for r in rels
            ]

    groups = {}
    order = []
    with open(args.input / "train.jsonl") as f:
        for line in f:
            o = json.loads(line)
            key = (o["frequency"], int(o["horizon"]), int(o["season_length"]))
            groups.setdefault(key, []).append(o)
            order.append((o["series_id"], o["frequency"]))

    preds = {}
    for key, recs in groups.items():
        freq = key[0]
        stat, lgb_w = forecast_group(recs)
        if lgb_w > 0 and freq in boosters:
            lp = lgb_predict(recs, boosters[freq], cat_map)
            for sid, sp in stat.items():
                preds[sid] = (1.0 - lgb_w) * sp + lgb_w * lp[sid]
        else:
            preds.update(stat)
        # Post-blend geometric shrink toward the last observation.
        # On a last-horizon MD5 split, quarterly a=0.05 improved both halves
        # versus shrinking only the statistical component. Yearly shrink
        # raised the blended eval error, so it is not applied.
        if freq == "QUARTERLY":
            a = 0.05
            for o in recs:
                sid = o["series_id"]
                last = max(float(o["y"][-1]), 1e-8)
                p = np.asarray(preds[sid], dtype=np.float64)
                preds[sid] = np.exp((1.0 - a) * np.log(np.maximum(p, 1e-8)) + a * np.log(last))

    rows = []
    for sid, freq in order:
        p = preds[sid]
        for step, val in enumerate(np.asarray(p, dtype=np.float64), start=1):
            if not np.isfinite(val):
                val = 0.0
            rows.append((origin, sid, step, float(max(val, 0.0))))
    df = pd.DataFrame(rows, columns=["origin_id", "series_id", "step", "prediction"])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.output, index=False)


if __name__ == "__main__":
    main()
