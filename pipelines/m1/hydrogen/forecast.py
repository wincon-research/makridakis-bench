#!/usr/bin/env python3
"""Three-family forecasting entrypoint: Statistical (StatsForecast) + Tabular (LightGBM) + Neural (PyTorch CUDA/CPU)."""

import argparse
import json
import os
import warnings
from typing import Dict, List, Tuple

import lightgbm as lgb
import numpy as np
import pandas as pd
import torch
from statsforecast import StatsForecast
from statsforecast.models import AutoETS, AutoTheta, DynamicOptimizedTheta, SeasonalNaive

from feature_lib import CAT_MAP, FREQ_MAP, MAX_H, extract_nn_sample, make_lgb_eval_df
from nn_models import MultiScaleNHiTS, TCNResNet

warnings.filterwarnings("ignore")

SEEDS = (42, 1024, 2025, 7, 99)

# 5-fold OOF-validated log-space simplex blend weights per frequency
FREQ_WEIGHTS = {
    "MONTHLY": {
        "dot_log": 0.05,
        "ets_log": 0.04,
        "theta_log": 0.05,
        "lgb_q41": 0.54,
        "lgb_mape": 0.25,
        "nn_tcn": 0.07,
        "nn_nhits": 0.00,
    },
    "QUARTERLY": {
        "dot_log": 0.38,
        "ets_log": 0.00,
        "theta_log": 0.02,
        "lgb_q41": 0.07,
        "lgb_mape": 0.06,
        "nn_tcn": 0.40,
        "nn_nhits": 0.07,
    },
    "YEARLY": {
        "dot_log": 0.33,
        "ets_log": 0.00,
        "theta_log": 0.07,
        "lgb_q41": 0.08,
        "lgb_mape": 0.03,
        "nn_tcn": 0.35,
        "nn_nhits": 0.14,
    },
    "DEFAULT": {
        "dot_log": 0.03,
        "ets_log": 0.02,
        "theta_log": 0.14,
        "lgb_q41": 0.44,
        "lgb_mape": 0.27,
        "nn_tcn": 0.10,
        "nn_nhits": 0.00,
    },
}


def load_task(input_dir: str) -> Tuple[str, List[dict]]:
    task_path = os.path.join(input_dir, "task.json")
    train_path = os.path.join(input_dir, "train.jsonl")
    origin_id = "origin_0"
    if os.path.exists(task_path):
        with open(task_path, "r") as f:
            task_meta = json.load(f)
            origin_id = str(task_meta.get("origin_id", origin_id))
    with open(train_path, "r") as f:
        rows = [json.loads(line) for line in f]
    return origin_id, rows


def _sanitize_stat(p: np.ndarray, fb: np.ndarray, last_val: float, log_space: bool) -> np.ndarray:
    if log_space:
        p = np.exp(np.clip(p, -20.0, 30.0))
        fb = np.exp(np.clip(fb, -20.0, 30.0))
    bad = ~np.isfinite(p) | (p <= 0.0) | (p > 1e12)
    if np.any(bad):
        fb_bad = ~np.isfinite(fb) | (fb <= 0.0) | (fb > 1e12)
        fb = np.where(fb_bad, max(last_val, 1e-6), fb)
        p = np.where(bad, fb, p)
    return p


def predict_statistical(rows: List[dict]) -> Dict[str, Dict[str, np.ndarray]]:
    """Compute log-space DynamicOptimizedTheta, AutoETS, and AutoTheta forecasts directly from input series."""
    out = {"dot_log": {}, "ets_log": {}, "theta_log": {}}
    groups: Dict[Tuple[int, int], List[dict]] = {}
    for r in rows:
        groups.setdefault((int(r["season_length"]), int(r["horizon"])), []).append(r)

    for (sl, h), sub in groups.items():
        records_all = []
        records_ets = []
        last_vals = {}
        min_theta = max(5, sl + 1)
        min_ets = max(10, 2 * sl + 4)

        for r in sub:
            sid = r["series_id"]
            y = np.asarray(r["y"], dtype=np.float64)
            last_vals[sid] = float(y[-1])
            log_y = np.log(np.maximum(y, 1e-6))

            if len(y) < min_theta:
                fb = np.full(h, max(last_vals[sid], 1e-6), dtype=np.float64)
                out["dot_log"][sid] = fb
                out["theta_log"][sid] = fb
                out["ets_log"][sid] = fb
                continue

            for i, v in enumerate(log_y):
                records_all.append((sid, i + 1, float(v)))
            if len(y) >= min_ets:
                for i, v in enumerate(log_y):
                    records_ets.append((sid, i + 1, float(v)))
            else:
                out["ets_log"][sid] = None  # filled by dot_log below

        if records_all:
            df_all = pd.DataFrame(records_all, columns=["unique_id", "ds", "y"])
            sf = StatsForecast(
                models=[
                    DynamicOptimizedTheta(season_length=sl, alias="DOT"),
                    AutoTheta(season_length=sl, alias="Theta"),
                    SeasonalNaive(season_length=sl, alias="SN"),
                ],
                freq=1,
                n_jobs=4,
            )
            fc = sf.forecast(df=df_all, h=h)
            for sid, grp in fc.groupby("unique_id", sort=False):
                grp = grp.sort_values("ds")
                sn = grp["SN"].to_numpy(dtype=np.float64)
                out["dot_log"][sid] = _sanitize_stat(grp["DOT"].to_numpy(dtype=np.float64), sn, last_vals[sid], True)
                out["theta_log"][sid] = _sanitize_stat(grp["Theta"].to_numpy(dtype=np.float64), sn, last_vals[sid], True)

        if records_ets:
            df_ets = pd.DataFrame(records_ets, columns=["unique_id", "ds", "y"])
            sf_ets = StatsForecast(
                models=[
                    AutoETS(season_length=sl, alias="ETS"),
                    SeasonalNaive(season_length=sl, alias="SN"),
                ],
                freq=1,
                n_jobs=4,
            )
            fc_ets = sf_ets.forecast(df=df_ets, h=h)
            for sid, grp in fc_ets.groupby("unique_id", sort=False):
                grp = grp.sort_values("ds")
                sn = grp["SN"].to_numpy(dtype=np.float64)
                out["ets_log"][sid] = _sanitize_stat(grp["ETS"].to_numpy(dtype=np.float64), sn, last_vals[sid], True)

        for r in sub:
            sid = r["series_id"]
            if out["ets_log"].get(sid) is None:
                out["ets_log"][sid] = out["dot_log"][sid]

    return out


def predict_lgbm(rows: List[dict], artifact_dir: str) -> Dict[str, Dict[str, np.ndarray]]:
    """Compute LightGBM quantile and MAPE-objective forecasts using saved boosters."""
    X_eval, meta = make_lgb_eval_df(rows)
    b_q41 = lgb.Booster(model_file=os.path.join(artifact_dir, "lgbm_v4_q41.txt"))
    b_mape = lgb.Booster(model_file=os.path.join(artifact_dir, "lgbm_v4_mape.txt"))

    pr_q41 = b_q41.predict(X_eval)
    pr_mape = b_mape.predict(X_eval)

    out = {"lgb_q41": {}, "lgb_mape": {}}
    for (sid, step, anc), p1, p2 in zip(meta, pr_q41, pr_mape):
        out["lgb_q41"].setdefault(sid, []).append(float(np.exp(np.clip(anc + p1, -20.0, 30.0))))
        out["lgb_mape"].setdefault(sid, []).append(float(np.exp(np.clip(anc + p2, -20.0, 30.0))))

    for k in out:
        for sid in out[k]:
            out[k][sid] = np.asarray(out[k][sid], dtype=np.float64)
    return out


def predict_neural(rows: List[dict], artifact_dir: str) -> Dict[str, Dict[str, np.ndarray]]:
    """Compute 5-seed TCNResNet and 5-seed MultiScaleNHiTS forecasts on CUDA or CPU."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    seqs, sps, spms, sns, fids, cids, ancs, hs, sids = [], [], [], [], [], [], [], [], []
    for r in rows:
        y = np.asarray(r["y"], dtype=np.float64)
        log_y = np.log(np.maximum(y, 1e-6))
        sl, h = int(r["season_length"]), int(r["horizon"])
        fid = FREQ_MAP.get(r.get("frequency", "MONTHLY"), 0)
        cid = CAT_MAP.get(r.get("category", ""), -1)
        anc, seq, sp, spm, sn, fi, ci = extract_nn_sample(log_y, sl, h, fid, cid)
        seqs.append(seq); sps.append(sp); spms.append(spm); sns.append(sn)
        fids.append(fi); cids.append(ci); ancs.append(anc); hs.append(h); sids.append(r["series_id"])

    seq_t = torch.tensor(np.array(seqs), device=device)
    sp_t = torch.tensor(np.array(sps), device=device)
    spm_t = torch.tensor(np.array(spms), device=device)
    sn_t = torch.tensor(np.array(sns), device=device)
    fid_t = torch.tensor(np.array(fids), dtype=torch.long, device=device)
    cid_t = torch.tensor(np.array(cids), dtype=torch.long, device=device)
    snum_dim = sn_t.shape[1]

    def run_ensemble(cls, prefix):
        preds_list = []
        for seed in SEEDS:
            model = cls(snum_dim=snum_dim).to(device)
            ckpt = os.path.join(artifact_dir, f"{prefix}_seed{seed}.pt")
            model.load_state_dict(torch.load(ckpt, map_location=device, weights_only=True))
            model.eval()
            with torch.no_grad():
                preds_list.append(model(seq_t, sp_t, spm_t, sn_t, fid_t, cid_t).cpu().numpy())
        avg_lp = np.mean(preds_list, axis=0)
        res = {}
        for i, (sid, anc, h) in enumerate(zip(sids, ancs, hs)):
            if h <= MAX_H:
                res[sid] = np.exp(np.clip(anc + avg_lp[i, :h], -20.0, 30.0))
            else:
                tail = np.full(h - MAX_H, avg_lp[i, -1], dtype=np.float64)
                full_lp = np.concatenate([avg_lp[i], tail])
                res[sid] = np.exp(np.clip(anc + full_lp, -20.0, 30.0))
        return res

    return {
        "nn_tcn": run_ensemble(TCNResNet, "tcn"),
        "nn_nhits": run_ensemble(MultiScaleNHiTS, "nhits"),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, help="Directory containing train.jsonl and task.json")
    parser.add_argument("--output", required=True, help="Output CSV path")
    args = parser.parse_args()

    work_dir = os.path.dirname(os.path.abspath(__file__))
    artifact_dir = os.path.join(work_dir, "artifacts")
    origin_id, rows = load_task(args.input)

    stat_preds = predict_statistical(rows)
    lgb_preds = predict_lgbm(rows, artifact_dir)
    nn_preds = predict_neural(rows, artifact_dir)

    models_all = {**stat_preds, **lgb_preds, **nn_preds}

    out_records = []
    for r in rows:
        sid = r["series_id"]
        h = int(r["horizon"])
        freq = r.get("frequency", "DEFAULT")
        w_map = FREQ_WEIGHTS.get(freq, FREQ_WEIGHTS["DEFAULT"])

        log_blend = np.zeros(h, dtype=np.float64)
        for mname, w in w_map.items():
            if w > 0.0:
                p = np.maximum(models_all[mname][sid], 1e-8)
                log_blend += w * np.log(p)
        pred = np.exp(np.clip(log_blend, -20.0, 30.0))
        if not np.all(np.isfinite(pred)):
            pred = np.where(np.isfinite(pred), pred, float(r["y"][-1]))

        for step in range(1, h + 1):
            out_records.append((origin_id, sid, step, float(pred[step - 1])))

    out_df = pd.DataFrame(out_records, columns=["origin_id", "series_id", "step", "prediction"])
    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    out_df.to_csv(args.output, index=False)


if __name__ == "__main__":
    main()
