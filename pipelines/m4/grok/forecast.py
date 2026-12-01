#!/usr/bin/env python3
"""M4-style point forecasts. Frequency-specific statistical ensemble.

Models chosen on a chronological holdout (last horizon of each series):
  YEARLY:    mean(Holt AAN, damped Holt AAdN)
  QUARTERLY: Dynamic Optimized Theta
  MONTHLY:   mean(Dynamic Optimized Theta, ETS ANA)
  WEEKLY:    Holt AAN
  DAILY:     Holt AAN
  HOURLY:    seasonal naive (period = season_length)
  other:     Dynamic Optimized Theta, else seasonal naive
"""
from __future__ import annotations

import argparse
import json
import os
from collections import defaultdict

import numpy as np
import torch
import pandas as pd

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

from statsforecast import StatsForecast
from statsforecast.models import (
    AutoETS,
    DynamicOptimizedTheta,
    SeasonalNaive,
)


def seasonal_naive(y: np.ndarray, h: int, season: int) -> np.ndarray:
    y = np.asarray(y, dtype=np.float64)
    m = int(season) if int(season) > 1 else 1
    if len(y) == 0:
        return np.zeros(h, dtype=np.float64)
    if m == 1 or len(y) < m:
        return np.repeat(float(y[-1]), h)
    idx = np.arange(h) % m
    return y[-m:][idx].astype(np.float64, copy=False)


def _models_for(freq: str, season: int):
    s = max(int(season), 1)
    if freq == "YEARLY":
        return [
            AutoETS(season_length=1, model="AAN", alias="HOLT"),
            AutoETS(season_length=1, model="AAN", damped=True, alias="DAMP"),
        ], "mean"
    if freq == "QUARTERLY":
        return [DynamicOptimizedTheta(season_length=s, alias="DOT")], "mean"
    if freq == "MONTHLY":
        return [
            DynamicOptimizedTheta(season_length=s, alias="DOT"),
            AutoETS(season_length=s, model="ANA", alias="ANA"),
        ], "mean"
    if freq == "WEEKLY":
        return [AutoETS(season_length=1, model="AAN", alias="HOLT")], "mean"
    if freq == "DAILY":
        return [AutoETS(season_length=1, model="AAN", alias="HOLT")], "mean"
    if freq == "HOURLY":
        return [SeasonalNaive(season_length=s, alias="SN")], "mean"
    return [DynamicOptimizedTheta(season_length=s, alias="DOT")], "mean"


def _forecast_block(df: pd.DataFrame, models, h: int, n_jobs: int) -> pd.DataFrame:
    """Forecast a block. On failure, split so one bad series cannot abort the run."""
    if len(df) == 0:
        return pd.DataFrame()
    ids = df["unique_id"].unique()
    try:
        sf = StatsForecast(models=models, freq=1, n_jobs=n_jobs, verbose=False)
        return sf.forecast(df=df, h=h)
    except Exception:
        if len(ids) == 1:
            return pd.DataFrame()
        mid = len(ids) // 2
        left_ids = set(ids[:mid])
        right = df[~df["unique_id"].isin(left_ids)]
        left = df[df["unique_id"].isin(left_ids)]
        jobs = 1 if len(ids) < 8 else n_jobs
        a = _forecast_block(left, models, h, jobs)
        b = _forecast_block(right, models, h, jobs)
        if len(a) == 0:
            return b
        if len(b) == 0:
            return a
        return pd.concat([a, b], ignore_index=True)


def _combine(fc: pd.DataFrame, sid: str, h: int, y: np.ndarray, season: int) -> np.ndarray:
    sn = seasonal_naive(y, h, season)
    if fc is None or len(fc) == 0 or sid not in fc.index:
        return sn
    sub = fc.loc[sid]
    if isinstance(sub, pd.Series):
        sub = sub.to_frame().T
    sub = sub.sort_values("ds")
    cols = [c for c in sub.columns if c != "ds"]
    mats = []
    for c in cols:
        p = sub[c].to_numpy(dtype=np.float64)
        if p.shape[0] != h or not np.isfinite(p).all():
            continue
        mats.append(p)
    if not mats:
        return sn
    pred = np.mean(mats, axis=0)
    # Guard against explosive ETS fits.
    scale = float(np.nanmax(np.abs(y))) if len(y) else 1.0
    scale = max(scale, 1.0)
    if not np.isfinite(pred).all() or np.nanmax(np.abs(pred)) > 1000.0 * scale:
        bad = ~np.isfinite(pred) | (np.abs(pred) > 1000.0 * scale)
        pred = pred.copy()
        pred[bad] = sn[bad]
    return pred


NN_WEIGHT = {
    "YEARLY": 0.80,
    "QUARTERLY": 0.40,
    "MONTHLY": 0.70,
    "WEEKLY": 0.60,
    "DAILY": 1.00,
    "HOURLY": 0.40,
}

class _Net(torch.nn.Module):
    def __init__(self, d, h, hidden):
        super().__init__()
        self.net = torch.nn.Sequential(
            torch.nn.Linear(d, hidden),
            torch.nn.GELU(),
            torch.nn.Linear(hidden, hidden),
            torch.nn.GELU(),
            torch.nn.Linear(hidden, h),
        )

    def forward(self, x):
        return self.net(x)


def _load_nn(freq: str):
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models", f"{freq}.pt")
    if not os.path.exists(path):
        return None
    ck = torch.load(path, map_location="cpu", weights_only=False)
    d, h, hidden = int(ck["d"]), int(ck["horizon"]), int(ck["hidden"])
    keys = ck["state"].keys()
    if any(k.startswith("net.5.") for k in keys):
        model = torch.nn.Sequential(
            torch.nn.Linear(d, hidden),
            torch.nn.GELU(),
            torch.nn.Dropout(0.05),
            torch.nn.Linear(hidden, hidden),
            torch.nn.GELU(),
            torch.nn.Linear(hidden, h),
        )
        # wrap so forward matches _Net
        class _Wrap(torch.nn.Module):
            def __init__(self, net):
                super().__init__()
                self.net = net
            def forward(self, x):
                return self.net(x)
        model = _Wrap(model)
    else:
        model = _Net(d, h, hidden)
    model.load_state_dict(ck["state"])
    model.eval()
    return ck, model


def _nn_forecast(ck, model, y: np.ndarray) -> np.ndarray | None:
    season = int(ck["season"])
    h = int(ck["horizon"])
    lookback = int(ck["lookback"])
    y = np.asarray(y, dtype=np.float64)
    if len(y) < lookback:
        return None
    logy = np.log(np.clip(y, 1e-8, None))
    t = len(y)
    hist = logy[t - lookback:t]
    hist = hist - hist[-1]
    m = max(season, 1)
    slope = float(logy[t - 1] - logy[max(0, t - m)])
    vol = float(np.std(logy[t - lookback:t]))
    seas = float(logy[t - 1] - logy[t - m]) if t >= m else 0.0
    feat = np.concatenate(
        [hist.astype(np.float32), np.array([slope, vol, seas, np.log1p(t)], np.float32)]
    )
    x = (feat - ck["mu"]) / ck["sd"]
    with torch.no_grad():
        resid = model(torch.from_numpy(x).unsqueeze(0)).numpy()[0]
    resid = np.clip(resid, -1.5, 1.5)
    if m == 1:
        sn = np.repeat(y[-1], h)
    else:
        sn = y[-m:][np.arange(h) % m]
    return sn * np.exp(resid)


def forecast_all(series_rows, n_jobs: int = 8) -> dict:
    """series_rows: list of dicts with series_id, y, horizon, season_length, frequency."""
    groups = defaultdict(list)
    for o in series_rows:
        groups[o["frequency"]].append(o)

    out = {}
    for freq, items in groups.items():
        # Bucket by (season, horizon) because models and h must match.
        buckets = defaultdict(list)
        for o in items:
            buckets[(int(o["season_length"]), int(o["horizon"]))].append(o)
        for (season, h), bucket in buckets.items():
            models, _ = _models_for(freq, season)
            # Build panel. Integer time index is enough for these models.
            frames = []
            ys = {}
            for o in bucket:
                y = np.asarray(o["y"], dtype=np.float64)
                ys[o["series_id"]] = y
                n = len(y)
                frames.append(
                    pd.DataFrame(
                        {
                            "unique_id": o["series_id"],
                            "ds": np.arange(n, dtype=np.int32),
                            "y": y,
                        }
                    )
                )
            df = pd.concat(frames, ignore_index=True)
            print(f"forecast {freq} season={season} h={h} n={len(bucket)} rows={len(df)}", flush=True)
            fc = _forecast_block(df, models, h, n_jobs=n_jobs)
            print(f"done {freq} season={season}", flush=True)
            if len(fc):
                fc = fc.set_index("unique_id")
            else:
                fc = None
            nn_pack = _load_nn(freq) if freq in NN_WEIGHT else None
            w = NN_WEIGHT.get(freq, 0.0)
            for o in bucket:
                sid = o["series_id"]
                pred = _combine(fc, sid, h, ys[sid], season)
                if nn_pack is not None and w > 0:
                    ck, model = nn_pack
                    if int(ck["horizon"]) == h:
                        nn_p = _nn_forecast(ck, model, ys[sid])
                        if nn_p is not None and len(nn_p) == h and np.isfinite(nn_p).all():
                            pred = w * nn_p + (1.0 - w) * pred
                out[sid] = pred
            del df, frames, fc
    return out


def load_series(path: str):
    rows = []
    with open(path) as f:
        for line in f:
            if not line.strip():
                continue
            o = json.loads(line)
            rows.append(o)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True, help="Directory with train.jsonl and task.json")
    ap.add_argument("--output", required=True)
    ap.add_argument("--n-jobs", type=int, default=8)
    args = ap.parse_args()

    task_path = os.path.join(args.input, "task.json")
    train_path = os.path.join(args.input, "train.jsonl")
    with open(task_path) as f:
        task = json.load(f)
    origin = task["origin_id"]

    series = load_series(train_path)
    preds = forecast_all(series, n_jobs=args.n_jobs)

    # Stream CSV in input order.
    with open(args.output, "w") as w:
        w.write("origin_id,series_id,step,prediction\n")
        for o in series:
            sid = o["series_id"]
            h = int(o["horizon"])
            p = preds.get(sid)
            if p is None or len(p) != h or not np.isfinite(p).all():
                p = seasonal_naive(np.asarray(o["y"], dtype=np.float64), h, int(o["season_length"]))
            for step in range(1, h + 1):
                w.write(f"{origin},{sid},{step},{p[step-1]:.8g}\n")


if __name__ == "__main__":
    main()
