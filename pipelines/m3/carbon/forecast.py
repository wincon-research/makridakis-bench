#!/usr/bin/env python3
import os
import sys

os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
sys.dont_write_bytecode = True

import argparse
import csv
import json
import math
import pickle
import warnings
import numpy as np

warnings.filterwarnings("ignore")

WORK_DIR = os.path.dirname(os.path.abspath(__file__))
if WORK_DIR not in sys.path:
    sys.path.insert(0, WORK_DIR)

from stat_runner import compute_all_statistical_forecasts
from lgb_models import train_lgb_group, predict_lgb_group


def run_neural_inference_or_fit(rows, artifact_path: str):
    import torch
    from neural_models import (
        DampedNBEATS,
        MultiScaleNHiTS,
        get_lookbacks,
        extract_window_tensors,
        train_single_neural_model,
        predict_single_neural_model,
    )
    from es_gru_models import (
        ESGRUForecaster,
        get_gru_lookback,
        build_es_gru_tensors,
        train_es_gru_group,
        predict_es_gru_group,
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    preds_nbeats = [None] * len(rows)
    preds_nhits = [None] * len(rows)
    preds_es_gru = [None] * len(rows)

    saved_bundle = None
    if os.path.exists(artifact_path):
        saved_bundle = torch.load(artifact_path, map_location="cpu", weights_only=False)

    groups = {}
    for idx, r in enumerate(rows):
        key = (str(r.get("frequency", "OTHER")), max(1, int(r.get("season_length", 1))), int(r["horizon"]))
        groups.setdefault(key, []).append(idx)

    for (freq, m, h), idxs in sorted(groups.items()):
        sub_records = [rows[i] for i in idxs]
        gkey = f"{freq}_{m}_{h}"
        nb_bag, nh_bag = [], []

        if saved_bundle is not None and gkey in saved_bundle:
            gdata = saved_bundle[gkey]
            for item in gdata["nbeats"]:
                L = int(item["L"])
                net = DampedNBEATS(L=L, H=h, m=m, meta_dim=int(item["meta_dim"])).to(device)
                net.load_state_dict(item["state_dict"])
                nb_bag.append(predict_single_neural_model(net, sub_records, L=L, m=m, h=h, device=device))

            for item in gdata["nhits"]:
                L = int(item["L"])
                net = MultiScaleNHiTS(L=L, H=h, m=m, meta_dim=int(item["meta_dim"])).to(device)
                net.load_state_dict(item["state_dict"])
                nh_bag.append(predict_single_neural_model(net, sub_records, L=L, m=m, h=h, device=device))

            gru_nets = []
            L_gru = int(gdata["es_gru"][0]["L"])
            for item in gdata["es_gru"]:
                gnet = ESGRUForecaster(H=h, meta_dim=int(item["meta_dim"])).to(device)
                gnet.load_state_dict(item["state_dict"])
                gru_nets.append(gnet)
            p_gru_sub = predict_es_gru_group(gru_nets, sub_records, L=L_gru, m=m, h=h, device=device)
        else:
            for L in get_lookbacks(freq, m, h):
                dd = extract_window_tensors(sub_records, L=L, m=m, h=h, is_train=True, max_windows_per_series=40)
                epochs = 40 if len(dd["x"]) < 15000 else 30
                bs = 256 if len(dd["x"]) < 15000 else 1024
                m_nb = train_single_neural_model("nbeats", dd, L=L, H=h, m=m, device=device, seed=101 + L, epochs=epochs, batch_size=bs)
                nb_bag.append(predict_single_neural_model(m_nb, sub_records, L=L, m=m, h=h, device=device))
                m_nh = train_single_neural_model("nhits", dd, L=L, H=h, m=m, device=device, seed=601 + L, epochs=epochs, batch_size=bs)
                nh_bag.append(predict_single_neural_model(m_nh, sub_records, L=L, m=m, h=h, device=device))

            L_gru = get_gru_lookback(freq, m, h)
            dd_gru = build_es_gru_tensors(sub_records, L=L_gru, m=m, h=h, is_train=True, max_windows=36)
            gru_nets = [train_es_gru_group(dd_gru, H=h, device=device, seed=s, epochs=30, batch_size=512) for s in [11, 22]]
            p_gru_sub = predict_es_gru_group(gru_nets, sub_records, L=L_gru, m=m, h=h, device=device)

        for loc_i, glob_i in enumerate(idxs):
            preds_nbeats[glob_i] = np.exp(np.mean([np.log(np.maximum(bag[loc_i], 1e-8)) for bag in nb_bag], axis=0))
            preds_nhits[glob_i] = np.exp(np.mean([np.log(np.maximum(bag[loc_i], 1e-8)) for bag in nh_bag], axis=0))
            preds_es_gru[glob_i] = p_gru_sub[loc_i]

    return {
        "gpu_nbeats": preds_nbeats,
        "gpu_nhits": preds_nhits,
        "gpu_es_gru": preds_es_gru,
    }


def run_lgb_inference_or_fit(rows, artifact_path: str):
    preds_deseas = [None] * len(rows)
    preds_rawlog = [None] * len(rows)

    saved_bundle = None
    if os.path.exists(artifact_path):
        with open(artifact_path, "rb") as f:
            saved_bundle = pickle.load(f)

    groups = {}
    for idx, r in enumerate(rows):
        key = (str(r.get("frequency", "OTHER")), max(1, int(r.get("season_length", 1))), int(r["horizon"]))
        groups.setdefault(key, []).append(idx)

    for (freq, m, h), idxs in sorted(groups.items()):
        sub_recs = [rows[i] for i in idxs]
        gkey = f"{freq}_{m}_{h}"
        if saved_bundle is not None and gkey in saved_bundle:
            d_models = saved_bundle[gkey]["deseas"]
            r_models = saved_bundle[gkey]["rawlog"]
        else:
            d_models = [train_lgb_group(sub_recs, m=m, h=h, mode="deseas", n_jobs=6, seed=42)]
            r_models = [train_lgb_group(sub_recs, m=m, h=h, mode="rawlog", n_jobs=6, seed=77)]

        d_preds_bags = [predict_lgb_group(dm, sub_recs, m=m, h=h, mode="deseas") for dm in d_models]
        r_preds_bags = [predict_lgb_group(rm, sub_recs, m=m, h=h, mode="rawlog") for rm in r_models]

        for loc_i, glob_i in enumerate(idxs):
            preds_deseas[glob_i] = np.exp(np.mean([np.log(np.maximum(b[loc_i], 1e-8)) for b in d_preds_bags], axis=0))
            preds_rawlog[glob_i] = np.exp(np.mean([np.log(np.maximum(b[loc_i], 1e-8)) for b in r_preds_bags], axis=0))

    return {
        "lgb_deseas_l1": preds_deseas,
        "lgb_rawlog_l1": preds_rawlog,
    }


def _power_blend_1d(P_mat: np.ndarray, w_vec: np.ndarray, q: float) -> np.ndarray:
    # P_mat: (K, H_slice), w_vec: (K,)
    w = np.maximum(w_vec, 0.0)
    ws = float(np.sum(w))
    if ws <= 0.0:
        w = np.ones_like(w) / len(w)
    else:
        w = w / ws
    P_safe = np.maximum(P_mat, 1e-8)
    if abs(q) < 1e-4:
        return np.exp(np.dot(w, np.log(P_safe)))
    return np.power(np.dot(w, np.power(P_safe, q)), 1.0 / q)


def blend_series_prediction(idx: int, horizon: int, freq: str, all_preds: dict, freq_cfg: dict) -> np.ndarray:
    if freq in freq_cfg:
        fspec = freq_cfg[freq]
        split_h = bool(fspec.get("split_h", False))
        w_ratio = fspec.get("winsor_ratio", None)
        q = float(fspec.get("q", 1.0))

        if split_h:
            m_keys = list(fspec["weights_early"].keys())
        else:
            m_keys = list(fspec["weights"].keys())

        avail_keys = [k for k in m_keys if k in all_preds and all_preds[k][idx] is not None]
        if avail_keys:
            P_mat = np.stack([all_preds[k][idx] for k in avail_keys], axis=0)  # (K, H)
            if w_ratio is not None:
                med = np.median(P_mat, axis=0, keepdims=True)
                P_mat = np.clip(P_mat, med / float(w_ratio), med * float(w_ratio))

            if not split_h:
                w_vec = np.array([float(fspec["weights"][k]) for k in avail_keys], dtype=np.float64)
                return _power_blend_1d(P_mat, w_vec, q)
            else:
                mid = min(horizon, max(1, int(fspec.get("mid", horizon // 2))))
                w_e = np.array([float(fspec["weights_early"][k]) for k in avail_keys], dtype=np.float64)
                w_l = np.array([float(fspec["weights_late"][k]) for k in avail_keys], dtype=np.float64)
                p_e = _power_blend_1d(P_mat[:, :mid], w_e, q)
                p_l = _power_blend_1d(P_mat[:, mid:], w_l, q) if mid < horizon else np.zeros(0, dtype=np.float64)
                return np.concatenate([p_e, p_l], axis=0)

    valid_arrs = [all_preds[m][idx] for m in all_preds if all_preds[m][idx] is not None]
    return np.mean(valid_arrs, axis=0)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, help="Input task directory")
    parser.add_argument("--output", required=True, help="Output submission CSV path")
    args = parser.parse_args()

    task_path = os.path.join(args.input, "task.json")
    train_path = os.path.join(args.input, "train.jsonl")

    with open(task_path, "r", encoding="utf-8") as f:
        task_meta = json.load(f)
    origin_id = str(task_meta["origin_id"])

    rows = []
    with open(train_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))

    stat_preds = compute_all_statistical_forecasts(rows, n_workers=8)
    lgb_preds = run_lgb_inference_or_fit(rows, os.path.join(WORK_DIR, "artifacts", "lgb_suite.pkl"))
    neural_preds = run_neural_inference_or_fit(rows, os.path.join(WORK_DIR, "artifacts", "neural_suite.pt"))

    all_preds = {}
    all_preds.update(stat_preds)
    all_preds.update(lgb_preds)
    all_preds.update(neural_preds)

    cfg_path = os.path.join(WORK_DIR, "artifacts", "ensemble_config.json")
    if os.path.exists(cfg_path):
        with open(cfg_path, "r", encoding="utf-8") as f:
            ens_cfg = json.load(f)
        freq_cfg = ens_cfg.get("frequencies", {})
    else:
        freq_cfg = {}

    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)

    with open(args.output, "w", encoding="utf-8", newline="") as fout:
        writer = csv.writer(fout)
        writer.writerow(["origin_id", "series_id", "step", "prediction"])

        for idx, rec in enumerate(rows):
            series_id = str(rec["series_id"])
            horizon = int(rec["horizon"])
            freq = str(rec.get("frequency", "OTHER"))
            y_hist = np.asarray(rec["y"], dtype=np.float64)
            fallback_val = float(y_hist[-1]) if len(y_hist) > 0 else 1.0

            pred = blend_series_prediction(idx, horizon, freq, all_preds, freq_cfg)

            for step_idx in range(horizon):
                val = float(pred[step_idx])
                if not math.isfinite(val) or val <= 0:
                    val = max(1e-6, fallback_val)
                writer.writerow([origin_id, series_id, step_idx + 1, f"{val:.6f}"])


if __name__ == "__main__":
    main()
