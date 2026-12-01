import hashlib
import io
import os
import pickle
import numpy as np
import lightgbm as lgb
import torch
import torch.nn as nn
import torch.nn.functional as F
from stat_models import (
    extract_seasonality,
    fit_ses_numba,
    compute_ewls_slope,
    theil_sen_slope_numba,
    clean_deseasonalized,
    bc_theta_forecast,
    theilsen_theta_forecast,
    damped_holt_seasonal_forecast,
)

CAT_MAP = {"MICRO": 0, "MACRO": 1, "INDUSTRY": 2, "DEMOGRAPHIC": 3, "FINANCE": 4, "OTHER": 5}
CAND_COLS = [27, 28, 29, 30, 31, 32, 33, 34, 35, 37, 38]
SINV_CONT_COLS = [2, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 26, 37, 38, 39]
STRONG_CANDS = [27, 28, 29, 30, 31, 32, 34, 35, 37, 38]


def compute_rows_signature(rows):
    h = hashlib.sha256()
    h.update(f"n={len(rows)}".encode("utf-8"))
    for i in range(0, len(rows), max(1, len(rows) // 50)):
        r = rows[i]
        y = r["y"]
        h.update(f"{r.get('series_id','')}:{len(y)}:{y[-1] if len(y) else 0:.4f}".encode("utf-8"))
    return h.hexdigest()


def extract_rich_features_for_origin(y_prefix, h_max, m, cat_id):
    y_arr = np.asarray(y_prefix, dtype=np.float64)
    n = len(y_arr)
    z_raw, s_idx, is_seas = extract_seasonality(y_arr, m, shrink=0.05, robust=True)
    z_clean = clean_deseasonalized(z_raw, interior_thresh=4.0, end_thresh=5.0, end_shrink=0.5)
    lz = np.log(np.maximum(z_clean, 1e-3))

    l_anchor, ses_alpha = fit_ses_numba(lz)
    l_last = lz[-1]

    slope_ols, trend_r2 = compute_ewls_slope(lz, 1.0)
    slope_ew96, _ = compute_ewls_slope(lz, 0.96)
    slope_ew88, _ = compute_ewls_slope(lz, 0.88)
    slope_ts = theil_sen_slope_numba(lz, max_win=36)

    w_short = max(4, m if m > 1 else 4)
    slope_short, _ = compute_ewls_slope(lz[-min(n, w_short):], 1.0)
    w_med = max(8, 2 * m if m > 1 else 8)
    slope_med, _ = compute_ewls_slope(lz[-min(n, w_med):], 1.0)
    slope_accel = slope_short - slope_ols

    diffs = np.diff(lz) if n > 1 else np.zeros(1)
    diff_std = float(np.std(diffs))
    diff_mad = float(np.median(np.abs(diffs)))
    lag1_diff = float(lz[-1] - lz[-2]) if n >= 2 else 0.0
    lag2_diff = float(lz[-2] - lz[-3]) if n >= 3 else 0.0
    lagm_diff = float(lz[-1] - lz[-1 - m]) / m if n > m else slope_ols

    ma3 = float(np.mean(lz[-min(n, 3):]))
    mam = float(np.mean(lz[-min(n, w_short):]))
    ma2m = float(np.mean(lz[-min(n, w_med):]))
    l_min, l_max = float(np.min(lz)), float(np.max(lz))
    pos_in_range = (l_last - l_min) / (l_max - l_min + 1e-5)
    seas_amp = float(np.max(s_idx) - np.min(s_idx)) if m > 1 else 0.0

    p_logtheta95 = bc_theta_forecast(y_arr, h_max, m, lam=0.0, decay=0.97, theta=2.0, phi=0.95, shrink=0.05)
    p_logtheta_cl = bc_theta_forecast(y_arr, h_max, m, lam=0.0, decay=0.97, theta=2.0, phi=0.95, shrink=0.05, robust=True, clean=True)
    p_logtheta100 = bc_theta_forecast(y_arr, h_max, m, lam=0.0, decay=1.0, theta=2.0, phi=1.0, shrink=0.0)
    p_theilsen95 = theilsen_theta_forecast(y_arr, h_max, m, lam=0.0, theta=2.0, phi=0.95, shrink=0.05, clean=True)
    p_theilsen100 = theilsen_theta_forecast(y_arr, h_max, m, lam=0.0, theta=2.0, phi=1.0, shrink=0.05, clean=True)
    p_bc025 = bc_theta_forecast(y_arr, h_max, m, lam=0.25, decay=0.98, theta=2.0, phi=0.97, shrink=0.0)
    p_lintheta95 = bc_theta_forecast(y_arr, h_max, m, lam=1.0, decay=0.97, theta=2.0, phi=0.95, shrink=0.05)
    p_logdholt90 = damped_holt_seasonal_forecast(y_arr, h_max, m, phi=0.90, shrink=0.05, log_transform=True)
    p_lindholt85 = damped_holt_seasonal_forecast(y_arr, h_max, m, phi=0.85, shrink=0.05, log_transform=False)

    s_future = (
        np.array([s_idx[(n + j) % m] for j in range(h_max)], dtype=np.float64)
        if m > 1
        else np.ones(h_max, dtype=np.float64)
    )
    log_anchor_future = l_anchor + np.log(np.maximum(s_future, 1e-6))

    f_lt95 = np.log(np.maximum(p_logtheta95, 1e-3)) - log_anchor_future
    f_lt_cl = np.log(np.maximum(p_logtheta_cl, 1e-3)) - log_anchor_future
    f_lt100 = np.log(np.maximum(p_logtheta100, 1e-3)) - log_anchor_future
    f_ts95 = np.log(np.maximum(p_theilsen95, 1e-3)) - log_anchor_future
    f_ts100 = np.log(np.maximum(p_theilsen100, 1e-3)) - log_anchor_future
    f_bc025 = np.log(np.maximum(p_bc025, 1e-3)) - log_anchor_future
    f_lin95 = np.log(np.maximum(p_lintheta95, 1e-3)) - log_anchor_future
    f_ldh90 = np.log(np.maximum(p_logdholt90, 1e-3)) - log_anchor_future
    f_lindh85 = np.log(np.maximum(p_lindholt85, 1e-3)) - log_anchor_future
    f_last = np.full(h_max, l_last - l_anchor, dtype=np.float64)

    traj_strong = np.vstack([f_lt95, f_lt_cl, f_lt100, f_ts95, f_ts100, f_bc025, f_ldh90, f_lindh85])
    f_mean = np.mean(traj_strong, axis=0)
    f_median = np.median(traj_strong, axis=0)
    f_std = np.std(traj_strong, axis=0)

    X = np.empty((h_max, 40), dtype=np.float32)
    for j in range(h_max):
        step = j + 1
        X[j, 0] = cat_id
        X[j, 1] = n
        X[j, 2] = np.log(n)
        X[j, 3] = l_anchor
        X[j, 4] = l_last - l_anchor
        X[j, 5] = ses_alpha
        X[j, 6] = 1.0 if is_seas else 0.0
        X[j, 7] = seas_amp
        X[j, 8] = slope_ols
        X[j, 9] = slope_ew96
        X[j, 10] = slope_ew88
        X[j, 11] = slope_ts
        X[j, 12] = slope_short
        X[j, 13] = slope_med
        X[j, 14] = slope_accel
        X[j, 15] = trend_r2
        X[j, 16] = diff_std
        X[j, 17] = diff_mad
        X[j, 18] = lag1_diff
        X[j, 19] = lag2_diff
        X[j, 20] = lagm_diff
        X[j, 21] = l_last - ma3
        X[j, 22] = l_last - mam
        X[j, 23] = l_last - ma2m
        X[j, 24] = pos_in_range
        X[j, 25] = step
        X[j, 26] = step / h_max
        X[j, 27] = f_lt95[j]
        X[j, 28] = f_lt_cl[j]
        X[j, 29] = f_lt100[j]
        X[j, 30] = f_ts95[j]
        X[j, 31] = f_ts100[j]
        X[j, 32] = f_bc025[j]
        X[j, 33] = f_lin95[j]
        X[j, 34] = f_ldh90[j]
        X[j, 35] = f_lindh85[j]
        X[j, 36] = f_last[j]
        X[j, 37] = f_mean[j]
        X[j, 38] = f_median[j]
        X[j, 39] = f_std[j]

    return X, log_anchor_future, f_mean, f_median


class GpuHybridTrajectoryNet(nn.Module):
    def __init__(self, in_dim=39, n_cands=11, hidden_dim=96):
        super().__init__()
        self.cat_emb = nn.Embedding(6, 6)
        self.in_proj = nn.Sequential(
            nn.Linear(in_dim + 6, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Dropout(0.25),
        )
        self.res_block = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Dropout(0.25),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
        )
        self.gate_head = nn.Linear(hidden_dim, n_cands)
        self.corr_head = nn.Linear(hidden_dim, 1)
        nn.init.zeros_(self.gate_head.weight)
        nn.init.zeros_(self.gate_head.bias)
        with torch.no_grad():
            self.gate_head.bias[-1] = 1.0
            self.gate_head.bias[-2] = 0.5
        nn.init.zeros_(self.corr_head.weight)
        nn.init.zeros_(self.corr_head.bias)

    def forward(self, x_cont, x_cat, cands):
        emb = self.cat_emb(x_cat)
        h = self.in_proj(torch.cat([x_cont, emb], dim=-1))
        h = F.silu(h + 0.5 * self.res_block(h))
        w = F.softmax(self.gate_head(h), dim=-1)
        u_gated = (w * cands).sum(dim=-1)
        corr = 0.12 * torch.tanh(self.corr_head(h).squeeze(-1))
        return u_gated + corr


class GpuScaleInvAttnNet(nn.Module):
    def __init__(self, in_dim=26, n_cands=10, hidden_dim=64):
        super().__init__()
        self.cat_emb = nn.Embedding(6, 4)
        self.net = nn.Sequential(
            nn.Linear(in_dim + 4, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Dropout(0.25),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Dropout(0.25),
        )
        self.gate_head = nn.Linear(hidden_dim, n_cands)
        self.corr_head = nn.Linear(hidden_dim, 1)
        nn.init.zeros_(self.gate_head.weight)
        nn.init.zeros_(self.gate_head.bias)
        with torch.no_grad():
            self.gate_head.bias[-1] = 0.8
            self.gate_head.bias[-2] = 0.4
        nn.init.zeros_(self.corr_head.weight)
        nn.init.zeros_(self.corr_head.bias)

    def forward(self, x_cont, x_cat, cands):
        emb = self.cat_emb(x_cat)
        h = self.net(torch.cat([x_cont, emb], dim=-1))
        w = F.softmax(self.gate_head(h), dim=-1)
        u_gated = (w * cands).sum(dim=-1)
        corr = 0.05 * torch.tanh(self.corr_head(h).squeeze(-1))
        return u_gated + corr


def exact_smape_l1_loss(u_pred, u_true, w_sample):
    diff = u_pred - u_true
    smape = 200.0 * torch.abs(torch.tanh(0.5 * diff))
    l1 = 100.0 * torch.abs(diff)
    loss = 0.6 * smape + 0.4 * l1
    return (loss * w_sample).sum() / w_sample.sum()


def build_rich_dataset_for_freq(freq_rows, m, h_max):
    X_list, y_dir_list, y_res_list, w_list = [], [], [], []
    min_prefix = max(6, 2 * m)
    for r in freq_rows:
        y = np.asarray(r["y"], dtype=np.float64)
        n = len(y)
        cid = CAT_MAP.get(r.get("category", "OTHER"), 5)
        cutoffs = []
        if n - h_max >= min_prefix:
            cutoffs.append((n - h_max, h_max, 1.0))
            step_back = max(2, m if m > 1 else 2)
            for k in range(1, 4):
                c = n - h_max - k * step_back
                if c >= min_prefix:
                    cutoffs.append((c, h_max, 0.85 ** k))
        h_half = max(2, h_max // 2)
        if n - h_half >= min_prefix:
            cutoffs.append((n - h_half, h_half, 0.9))

        for c, h_avail, w_cut in cutoffs:
            X_c, log_anc, f_mean, f_med = extract_rich_features_for_origin(y[:c], h_max, m, cid)
            log_y = np.log(np.maximum(y[c:c + h_avail], 1e-3))
            u_targ = np.clip(log_y - log_anc[:h_avail], -3.0, 3.0)
            r_targ = np.clip(u_targ - f_med[:h_avail], -2.0, 2.0)
            X_list.append(X_c[:h_avail])
            y_dir_list.append(u_targ)
            y_res_list.append(r_targ)
            w_list.append(np.full(h_avail, w_cut, dtype=np.float32))

    return (
        np.vstack(X_list),
        np.concatenate(y_dir_list),
        np.concatenate(y_res_list),
        np.concatenate(w_list),
    )


def fit_all_ml_models_on_rows(rows):
    torch.set_num_threads(1)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    groups = {}
    for idx, r in enumerate(rows):
        key = (r.get("frequency", "OTHER"), int(r.get("season_length", 1)), int(r["horizon"]))
        groups.setdefault(key, []).append((idx, r))

    models_by_key = {}
    for (freq, m, h_max), items in sorted(groups.items()):
        sub_rows = [r for _, r in items]
        X_tr, y_dir, y_res, w_tr = build_rich_dataset_for_freq(sub_rows, m, h_max)

        # 1. Three LightGBM models
        m_res = lgb.LGBMRegressor(
            objective="regression_l1", n_estimators=260, learning_rate=0.03,
            num_leaves=15, min_child_samples=40, subsample=0.8, subsample_freq=1,
            colsample_bytree=0.8, reg_alpha=1.0, reg_lambda=5.0, random_state=42, n_jobs=8, verbose=-1
        )
        m_res.fit(X_tr, y_res, sample_weight=w_tr, categorical_feature=[0])

        m_dir = lgb.LGBMRegressor(
            objective="regression_l1", n_estimators=300, learning_rate=0.03,
            num_leaves=23, min_child_samples=35, subsample=0.8, subsample_freq=1,
            colsample_bytree=0.8, reg_alpha=1.0, reg_lambda=5.0, random_state=100, n_jobs=8, verbose=-1
        )
        m_dir.fit(X_tr, y_dir, sample_weight=w_tr, categorical_feature=[0])

        m_hub = lgb.LGBMRegressor(
            objective="huber", alpha=0.15, n_estimators=240, learning_rate=0.03,
            num_leaves=15, min_child_samples=45, subsample=0.8, subsample_freq=1,
            colsample_bytree=0.8, reg_alpha=1.5, reg_lambda=6.0, random_state=77, n_jobs=8, verbose=-1
        )
        m_hub.fit(X_tr, y_res, sample_weight=w_tr, categorical_feature=[0])

        # 2. GPU Neural Family 1: GpuHybridTrajectoryNet (4 seeds)
        x_tr_cont = X_tr[:, 1:].astype(np.float32)
        hyb_med = np.median(x_tr_cont, axis=0, keepdims=True)
        hyb_scale = np.std(x_tr_cont, axis=0, keepdims=True) + 1e-4
        x_tr_norm = np.clip((x_tr_cont - hyb_med) / hyb_scale, -4.0, 4.0)

        x_t = torch.tensor(x_tr_norm, dtype=torch.float32, device=device)
        cat_t = torch.tensor(X_tr[:, 0].astype(np.int64), dtype=torch.long, device=device)
        cands_t = torch.tensor(X_tr[:, CAND_COLS].astype(np.float32), dtype=torch.float32, device=device)
        u_t = torch.tensor(y_dir.astype(np.float32), dtype=torch.float32, device=device)
        w_t = torch.tensor(w_tr.astype(np.float32), dtype=torch.float32, device=device)

        n_samples = len(X_tr)
        batch_size = min(1024, max(128, n_samples // 12))
        hyb_states = []
        for seed in [101, 202, 303]:
            torch.manual_seed(seed)
            np.random.seed(seed)
            net = GpuHybridTrajectoryNet(in_dim=39, n_cands=len(CAND_COLS), hidden_dim=96).to(device)
            opt = torch.optim.AdamW(net.parameters(), lr=1.5e-3, weight_decay=4e-2)
            epochs = 18
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-4)
            net.train()
            for _ in range(epochs):
                perm = torch.randperm(n_samples, device=device)
                for b in range(0, n_samples, batch_size):
                    bi = perm[b:b + batch_size]
                    opt.zero_grad()
                    u_p = net(x_t[bi], cat_t[bi], cands_t[bi])
                    loss = exact_smape_l1_loss(u_p, u_t[bi], w_t[bi])
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                    opt.step()
                sched.step()
            hyb_states.append({k: v.cpu() for k, v in net.state_dict().items()})

        # 3. GPU Neural Family 2: GpuScaleInvAttnNet (3 seeds)
        x_sinv_cont = X_tr[:, SINV_CONT_COLS].astype(np.float32)
        sinv_med = np.median(x_sinv_cont, axis=0, keepdims=True)
        sinv_scale = np.std(x_sinv_cont, axis=0, keepdims=True) + 1e-4
        x_sinv_norm = np.clip((x_sinv_cont - sinv_med) / sinv_scale, -4.0, 4.0)

        x_s_t = torch.tensor(x_sinv_norm, dtype=torch.float32, device=device)
        cands_s_t = torch.tensor(X_tr[:, STRONG_CANDS].astype(np.float32), dtype=torch.float32, device=device)
        sinv_states = []
        for seed in [11, 22]:
            torch.manual_seed(seed)
            np.random.seed(seed)
            net = GpuScaleInvAttnNet(in_dim=len(SINV_CONT_COLS), n_cands=len(STRONG_CANDS), hidden_dim=64).to(device)
            opt = torch.optim.AdamW(net.parameters(), lr=1.5e-3, weight_decay=5e-2)
            epochs = 16
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-4)
            net.train()
            for _ in range(epochs):
                perm = torch.randperm(n_samples, device=device)
                for b in range(0, n_samples, batch_size):
                    bi = perm[b:b + batch_size]
                    opt.zero_grad()
                    u_p = net(x_s_t[bi], cat_t[bi], cands_s_t[bi])
                    loss = exact_smape_l1_loss(u_p, u_t[bi], w_t[bi])
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                    opt.step()
                sched.step()
            sinv_states.append({k: v.cpu() for k, v in net.state_dict().items()})

        models_by_key[(freq, m, h_max)] = {
            "lgb": (m_res, m_dir, m_hub),
            "hyb_norm": (hyb_med, hyb_scale),
            "hyb_states": hyb_states,
            "sinv_norm": (sinv_med, sinv_scale),
            "sinv_states": sinv_states,
        }

    return {
        "signature": compute_rows_signature(rows),
        "models": models_by_key,
    }


def predict_ml_for_rows(rows, artifact_path=None):
    torch.set_num_threads(1)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    bundle = None
    sig = compute_rows_signature(rows)
    if artifact_path and os.path.exists(artifact_path):
        try:
            with open(artifact_path, "rb") as f:
                loaded = pickle.load(f)
            if loaded.get("signature") == sig:
                bundle = loaded
        except Exception:
            bundle = None

    if bundle is None:
        bundle = fit_all_ml_models_on_rows(rows)

    models_by_key = bundle["models"]
    groups = {}
    for idx, r in enumerate(rows):
        key = (r.get("frequency", "OTHER"), int(r.get("season_length", 1)), int(r["horizon"]))
        groups.setdefault(key, []).append((idx, r))

    out = {
        "LGB_Res": [None] * len(rows),
        "LGB_Dir": [None] * len(rows),
        "LGB_Hub": [None] * len(rows),
        "GPU_Hybrid": [None] * len(rows),
        "GPU_ScaleInv": [None] * len(rows),
    }

    for key, items in sorted(groups.items()):
        freq, m, h_max = key
        entry = models_by_key[key]
        m_res, m_dir, m_hub = entry["lgb"]
        hyb_med, hyb_scale = entry["hyb_norm"]
        sinv_med, sinv_scale = entry["sinv_norm"]

        X_te_list = []
        meta_te = []
        for idx, r in items:
            cid = CAT_MAP.get(r.get("category", "OTHER"), 5)
            X_c, log_anc, f_mean, f_med = extract_rich_features_for_origin(r["y"], h_max, m, cid)
            X_te_list.append(X_c)
            meta_te.append((idx, log_anc, f_med))

        X_te = np.vstack(X_te_list)
        n_items = len(items)

        # LightGBM predictions
        pr = m_res.predict(X_te).reshape(n_items, h_max)
        pd = m_dir.predict(X_te).reshape(n_items, h_max)
        ph = m_hub.predict(X_te).reshape(n_items, h_max)

        # GPU Neural predictions
        cat_te_t = torch.tensor(X_te[:, 0].astype(np.int64), dtype=torch.long, device=device)

        x_hyb_norm = np.clip((X_te[:, 1:].astype(np.float32) - hyb_med) / hyb_scale, -4.0, 4.0)
        x_hyb_t = torch.tensor(x_hyb_norm, dtype=torch.float32, device=device)
        cands_hyb_t = torch.tensor(X_te[:, CAND_COLS].astype(np.float32), dtype=torch.float32, device=device)

        u_hyb_list = []
        with torch.no_grad():
            for st in entry["hyb_states"]:
                net = GpuHybridTrajectoryNet(in_dim=39, n_cands=len(CAND_COLS), hidden_dim=96).to(device)
                net.load_state_dict(st)
                net.eval()
                u_hyb_list.append(net(x_hyb_t, cat_te_t, cands_hyb_t).cpu().numpy())
        u_hyb = np.mean(u_hyb_list, axis=0).reshape(n_items, h_max)

        x_sinv_norm = np.clip((X_te[:, SINV_CONT_COLS].astype(np.float32) - sinv_med) / sinv_scale, -4.0, 4.0)
        x_sinv_t = torch.tensor(x_sinv_norm, dtype=torch.float32, device=device)
        cands_sinv_t = torch.tensor(X_te[:, STRONG_CANDS].astype(np.float32), dtype=torch.float32, device=device)

        u_sinv_list = []
        with torch.no_grad():
            for st in entry["sinv_states"]:
                net = GpuScaleInvAttnNet(in_dim=len(SINV_CONT_COLS), n_cands=len(STRONG_CANDS), hidden_dim=64).to(device)
                net.load_state_dict(st)
                net.eval()
                u_sinv_list.append(net(x_sinv_t, cat_te_t, cands_sinv_t).cpu().numpy())
        u_sinv = np.mean(u_sinv_list, axis=0).reshape(n_items, h_max)

        for k, (idx, log_anc, f_med) in enumerate(meta_te):
            out["LGB_Res"][idx] = np.maximum(np.exp(np.clip(log_anc + f_med + pr[k], -20.0, 20.0)), 1e-3)
            out["LGB_Dir"][idx] = np.maximum(np.exp(np.clip(log_anc + pd[k], -20.0, 20.0)), 1e-3)
            out["LGB_Hub"][idx] = np.maximum(np.exp(np.clip(log_anc + f_med + ph[k], -20.0, 20.0)), 1e-3)
            out["GPU_Hybrid"][idx] = np.maximum(np.exp(np.clip(log_anc + u_hyb[k], -20.0, 20.0)), 1e-3)
            out["GPU_ScaleInv"][idx] = np.maximum(np.exp(np.clip(log_anc + u_sinv[k], -20.0, 20.0)), 1e-3)

    return out
