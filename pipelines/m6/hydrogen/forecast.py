import argparse
import json
import os
import pickle
import warnings
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.covariance import LedoitWolf
from scipy.optimize import minimize

warnings.filterwarnings("ignore")


def _rolling_std(arr: np.ndarray, win: int) -> np.ndarray:
    sub = arr[-win:]
    cnt = np.sum(~np.isnan(sub), axis=0)
    out = np.full(arr.shape[1], np.nan, dtype=np.float64)
    m = cnt >= max(5, win // 3)
    if m.any():
        out[m] = np.nanstd(sub[:, m], axis=0, ddof=1)
    return out


def _ewma_vol(log_r: np.ndarray, span: int) -> np.ndarray:
    alpha = 2.0 / (span + 1.0)
    sub = log_r[-max(span * 4, 60):]
    var = np.full(log_r.shape[1], np.nan, dtype=np.float64)
    for t in range(len(sub)):
        r2 = sub[t] * sub[t]
        valid = ~np.isnan(r2)
        init = valid & np.isnan(var)
        var[init] = r2[init]
        upd = valid & ~np.isnan(var) & ~init
        var[upd] = (1.0 - alpha) * var[upd] + alpha * r2[upd]
    return np.sqrt(np.maximum(var, 1e-10))


def extract_features_at_cutoff(prices: np.ndarray):
    """Strictly causal cross-sectional and time-series feature extractor."""
    T, N = prices.shape
    p_now = prices[-1]
    r = np.diff(prices, axis=0) / prices[:-1]
    log_r = np.log1p(np.clip(r, -0.99, None))

    valid_ret_cnt = np.sum(~np.isnan(log_r[-60:]), axis=0)
    active = (~np.isnan(p_now)) & (valid_ret_cnt >= 15)

    def safe_ret(lag):
        if T <= lag:
            return np.full(N, np.nan)
        p_prev = prices[-1 - lag]
        return np.where((~np.isnan(p_now)) & (~np.isnan(p_prev)) & (p_prev > 0), p_now / p_prev - 1.0, np.nan)

    r1, r5, r10, r20 = safe_ret(1), safe_ret(5), safe_ret(10), safe_ret(20)
    r60, r120, r252 = safe_ret(60), safe_ret(120), safe_ret(252)

    mom_252_20 = (
        np.where((~np.isnan(prices[-21])) & (~np.isnan(prices[-253])), prices[-21] / prices[-253] - 1.0, np.nan)
        if T > 252 else np.full(N, np.nan)
    )
    mom_120_20 = (
        np.where((~np.isnan(prices[-21])) & (~np.isnan(prices[-121])), prices[-21] / prices[-121] - 1.0, np.nan)
        if T > 120 else np.full(N, np.nan)
    )

    v5 = _rolling_std(log_r, 5)
    v10 = _rolling_std(log_r, 10)
    v20 = _rolling_std(log_r, 20)
    v60 = _rolling_std(log_r, 60)
    v120 = _rolling_std(log_r, 120)
    v252 = _rolling_std(log_r, 252)
    ew10 = _ewma_vol(log_r, 10)
    ew30 = _ewma_vol(log_r, 30)

    sub60 = log_r[-60:]
    down60 = np.sqrt(np.nanmean(np.minimum(sub60, 0.0) ** 2, axis=0))
    up60 = np.sqrt(np.nanmean(np.maximum(sub60, 0.0) ** 2, axis=0))
    semi_ratio = (down60 + 1e-6) / (up60 + 1e-6)

    max_abs_20 = np.nanmax(np.abs(log_r[-20:]), axis=0)
    max_abs_60 = np.nanmax(np.abs(sub60), axis=0)
    m60 = np.nanmean(sub60, axis=0)
    s60 = np.where(v60 > 1e-6, v60, np.nan)
    z60 = (sub60 - m60[None, :]) / s60[None, :]
    skew60 = np.nanmean(z60 ** 3, axis=0)
    kurt60 = np.nanmean(z60 ** 4, axis=0)

    if len(log_r) >= 60:
        v_chunks = [
            np.nanstd(log_r[-60 + i * 10 : (-60 + (i + 1) * 10) if i < 5 else None], axis=0, ddof=1)
            for i in range(6)
        ]
        vol_of_vol = np.nanstd(np.stack(v_chunks, axis=0), axis=0, ddof=1)
    else:
        vol_of_vol = np.full(N, np.nan)

    mkt_60 = np.nanmedian(sub60, axis=1)
    mkt_var_60 = np.var(mkt_60, ddof=1) + 1e-10
    beta60 = np.full(N, np.nan)
    corr60 = np.full(N, np.nan)
    idio_vol60 = np.full(N, np.nan)
    for i in range(N):
        col = sub60[:, i]
        m = ~np.isnan(col)
        if m.sum() >= 20:
            cm, mm = col[m], mkt_60[m]
            cov_im = np.cov(cm, mm, ddof=1)[0, 1]
            b = cov_im / mkt_var_60
            beta60[i] = b
            corr60[i] = cov_im / (np.std(cm, ddof=1) * np.std(mm, ddof=1) + 1e-10)
            idio_vol60[i] = np.std(cm - b * mm, ddof=1)

    sub252 = log_r[-min(252, len(log_r)):]
    mkt_252 = np.nanmedian(sub252, axis=1)
    mkt_var_252 = np.var(mkt_252, ddof=1) + 1e-10
    beta252 = np.full(N, np.nan)
    idio_vol252 = np.full(N, np.nan)
    for i in range(N):
        col = sub252[:, i]
        m = ~np.isnan(col)
        if m.sum() >= 60:
            cm, mm = col[m], mkt_252[m]
            b = np.cov(cm, mm, ddof=1)[0, 1] / mkt_var_252
            beta252[i] = b
            idio_vol252[i] = np.std(cm - b * mm, ddof=1)

    mkt_r20 = np.nanmedian(r20)
    mkt_r60 = np.nanmedian(r60)
    idio_r20 = r20 - beta60 * mkt_r20
    idio_r60 = r60 - beta60 * mkt_r60

    sub14 = r[-14:]
    up14 = np.nanmean(np.maximum(sub14, 0.0), axis=0)
    dn14 = np.nanmean(np.maximum(-sub14, 0.0), axis=0)
    rsi14 = up14 / (up14 + dn14 + 1e-8)

    hi60 = np.nanmax(prices[-60:], axis=0)
    lo60 = np.nanmin(prices[-60:], axis=0)
    dist_hi60 = p_now / hi60 - 1.0
    pos_60 = (p_now - lo60) / (hi60 - lo60 + 1e-8)

    hi252 = np.nanmax(prices[-min(252, T):], axis=0)
    lo252 = np.nanmin(prices[-min(252, T):], axis=0)
    dist_hi252 = p_now / hi252 - 1.0
    pos_252 = (p_now - lo252) / (hi252 - lo252 + 1e-8)

    sh20 = r20 / (v20 * np.sqrt(20) + 1e-6)
    sh60 = r60 / (v60 * np.sqrt(60) + 1e-6)
    sh120 = r120 / (v120 * np.sqrt(120) + 1e-6)
    sh252 = r252 / (v252 * np.sqrt(252) + 1e-6)

    vr_5_20 = v5 / (v20 + 1e-6)
    vr_20_60 = v20 / (v60 + 1e-6)
    vr_60_252 = v60 / (v252 + 1e-6)
    ew_ratio = ew10 / (ew30 + 1e-6)

    cs_vol_med_60 = np.nanmedian(v60[active]) if active.any() else 0.015
    rel_vol_60 = v60 / (cs_vol_med_60 + 1e-6)
    rel_ew_30 = ew30 / (np.nanmedian(ew30[active]) + 1e-6)

    raw_feats = {
        "r1": r1, "r5": r5, "r10": r10, "r20": r20, "r60": r60, "r120": r120, "r252": r252,
        "mom_252_20": mom_252_20, "mom_120_20": mom_120_20,
        "v5": v5, "v10": v10, "v20": v20, "v60": v60, "v120": v120, "v252": v252,
        "ew10": ew10, "ew30": ew30, "rel_vol_60": rel_vol_60, "rel_ew_30": rel_ew_30,
        "down60": down60, "up60": up60, "semi_ratio": semi_ratio,
        "max_abs_20": max_abs_20, "max_abs_60": max_abs_60, "skew60": skew60, "kurt60": kurt60,
        "vol_of_vol": vol_of_vol,
        "beta60": beta60, "corr60": corr60, "idio_vol60": idio_vol60,
        "beta252": beta252, "idio_vol252": idio_vol252,
        "idio_r20": idio_r20, "idio_r60": idio_r60,
        "rsi14": rsi14, "dist_hi60": dist_hi60, "pos_60": pos_60,
        "dist_hi252": dist_hi252, "pos_252": pos_252,
        "sh20": sh20, "sh60": sh60, "sh120": sh120, "sh252": sh252,
        "vr_5_20": vr_5_20, "vr_20_60": vr_20_60, "vr_60_252": vr_60_252, "ew_ratio": ew_ratio,
    }

    rank_keys = [
        "r5", "r10", "r20", "r60", "r120", "r252", "mom_252_20",
        "v10", "v20", "v60", "v120", "v252", "ew10", "ew30",
        "beta60", "idio_vol60", "idio_r20", "idio_r60",
        "sh20", "sh60", "sh252", "rsi14", "pos_60", "pos_252",
        "skew60", "kurt60", "max_abs_60", "vr_20_60"
    ]

    feat_list, feat_names, cleaned = [], [], {}
    for k, arr in raw_feats.items():
        med = np.nanmedian(arr[active]) if np.any(~np.isnan(arr[active])) else 0.0
        if np.isnan(med):
            med = 0.0
        c_arr = np.where(np.isnan(arr) | np.isinf(arr), med, arr)
        cleaned[k] = c_arr
        feat_list.append(c_arr)
        feat_names.append(k)

    for k in rank_keys:
        arr = cleaned[k]
        act_vals = arr[active]
        if active.sum() > 5:
            act_sorted = np.sort(act_vals)
            ranks = np.searchsorted(act_sorted, arr, side="right") / float(len(act_sorted))
        else:
            ranks = np.argsort(np.argsort(arr)) / max(1.0, float(N - 1))
        feat_list.append(ranks)
        feat_names.append(f"{k}_csrank")

        mu = np.mean(act_vals) if active.any() else 0.0
        sd = np.std(act_vals, ddof=1) if active.sum() > 2 else 1.0
        z = np.clip((arr - mu) / (sd + 1e-8), -4.0, 4.0)
        feat_list.append(z)
        feat_names.append(f"{k}_csz")

    X = np.stack(feat_list, axis=1).astype(np.float32)
    X = np.nan_to_num(X, nan=0.0, posinf=4.0, neginf=-4.0)
    return X, active, feat_names


def probs_from_cum(cum_probs: np.ndarray) -> np.ndarray:
    c = np.clip(cum_probs, 0.0, 1.0)
    for k in range(1, 4):
        c[:, k] = np.maximum(c[:, k], c[:, k - 1])
    p = np.zeros((len(c), 5), dtype=np.float64)
    p[:, 0] = c[:, 0]
    p[:, 1] = c[:, 1] - c[:, 0]
    p[:, 2] = c[:, 2] - c[:, 1]
    p[:, 3] = c[:, 3] - c[:, 2]
    p[:, 4] = 1.0 - c[:, 3]
    p = np.clip(p, 1e-6, 1.0)
    p /= p.sum(axis=1, keepdims=True)
    return p


class OrdinalResNet(nn.Module):
    def __init__(self, in_dim: int, hidden: int = 32, dropout: float = 0.5):
        super().__init__()
        self.lin = nn.Linear(in_dim, 4)
        self.mlp = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, 4),
        )
        self.ret_head = nn.Linear(in_dim, 1)
        init_b = torch.tensor([-1.386, -0.405, 0.405, 1.386], dtype=torch.float32)
        self.bias = nn.Parameter(init_b)

    def forward(self, x, noise_std=0.0):
        if self.training and noise_std > 0:
            x = x + torch.randn_like(x) * noise_std
        cum = torch.sigmoid(self.bias + self.lin(x) + 0.2 * self.mlp(x))
        ret_score = self.ret_head(x).squeeze(-1)
        return cum, ret_score


class GatedOrdinalNet(nn.Module):
    def __init__(self, in_dim: int, hidden: int = 32, dropout: float = 0.5):
        super().__init__()
        self.lin = nn.Linear(in_dim, 4)
        self.gate = nn.Linear(in_dim, hidden)
        self.val = nn.Linear(in_dim, hidden)
        self.drop = nn.Dropout(dropout)
        self.out = nn.Linear(hidden, 4)
        self.ret_head = nn.Linear(in_dim, 1)
        init_b = torch.tensor([-1.386, -0.405, 0.405, 1.386], dtype=torch.float32)
        self.bias = nn.Parameter(init_b)

    def forward(self, x, noise_std=0.0):
        if self.training and noise_std > 0:
            x = x + torch.randn_like(x) * noise_std
        h = self.drop(torch.sigmoid(self.gate(x)) * self.val(x))
        cum = torch.sigmoid(self.bias + self.lin(x) + 0.2 * self.out(h))
        ret_score = self.ret_head(x).squeeze(-1)
        return cum, ret_score


def stat_mc_predict(hist_prices: np.ndarray, horizon_days: int = 20, n_sim: int = 10000, df_t: float = 6.0, seed: int = 42, drift_scale: float = 0.5) -> np.ndarray:
    rng = np.random.default_rng(seed)
    n = hist_prices.shape[1]
    r = np.diff(hist_prices, axis=0) / hist_prices[:-1]
    log_r = np.log1p(np.clip(r, -0.99, None))

    def safe_std(arr):
        cnt = np.sum(~np.isnan(arr), axis=0)
        out = np.full(n, np.nan)
        m = cnt >= 8
        out[m] = np.nanstd(arr[:, m], axis=0, ddof=1)
        return out

    v20 = safe_std(log_r[-20:])
    v60 = safe_std(log_r[-60:])
    v120 = safe_std(log_r[-120:])
    v252 = safe_std(log_r[-252:])
    ew15 = _ewma_vol(log_r, 15)
    med_v = np.nanmedian(v60)
    if np.isnan(med_v):
        med_v = 0.015

    vol_d = (
        0.10 * np.where(np.isnan(ew15), med_v, ew15)
        + 0.15 * np.where(np.isnan(v20), med_v, v20)
        + 0.30 * np.where(np.isnan(v60), med_v, v60)
        + 0.25 * np.where(np.isnan(v120), np.where(np.isnan(v60), med_v, v60), v120)
        + 0.20 * np.where(np.isnan(v252), np.where(np.isnan(v60), med_v, v60), v252)
    )
    vol_d = np.clip(np.where(np.isnan(vol_d), med_v, vol_d), 1e-4, 0.2)

    r_win = log_r[-min(252, len(log_r)):]
    valid = ~np.isnan(r_win).any(axis=0)
    corr = np.eye(n)
    if valid.sum() > 5:
        R_v = r_win[:, valid]
        sd_v = np.clip(np.std(R_v, axis=0, ddof=1), 1e-6, None)
        Z_v = (R_v - np.mean(R_v, axis=0)) / sd_v
        lw = LedoitWolf(assume_centered=True).fit(Z_v)
        c_v = lw.covariance_
        d = np.sqrt(np.diag(c_v))
        corr[np.ix_(valid, valid)] = c_v / np.outer(d, d)

    eigvals, eigvecs = np.linalg.eigh(corr)
    L = eigvecs @ np.diag(np.sqrt(np.clip(eigvals, 1e-5, None)))

    mkt_r = np.nanmean(r_win, axis=1)
    mkt_var = np.var(mkt_r, ddof=1) + 1e-8
    betas = np.ones(n)
    for i in range(n):
        col = r_win[:, i]
        m = ~np.isnan(col)
        if m.sum() >= 40:
            betas[i] = np.cov(col[m], mkt_r[m], ddof=1)[0, 1] / mkt_var
    betas = np.clip(betas, -0.5, 2.5)
    mkt_mu_d = np.clip(np.nanmean(log_r[-min(500, len(log_r)):]), 0.0001, 0.0005)
    mu_h = float(horizon_days) * (drift_scale * betas * mkt_mu_d - 0.5 * (vol_d ** 2))

    Z = rng.standard_normal((n_sim, n)) @ L.T
    chi2 = rng.chisquare(df_t, size=(n_sim, 1))
    T_sim = Z / np.sqrt(chi2 / df_t) * np.sqrt((df_t - 2.0) / df_t)
    sim_r = np.expm1(mu_h[None, :] + T_sim * (vol_d[None, :] * np.sqrt(float(horizon_days))))
    ranks = np.argsort(np.argsort(sim_r, axis=1), axis=1)
    q = np.clip((ranks * 5) // n, 0, 4)
    p = np.zeros((n, 5), dtype=np.float64)
    for k in range(5):
        p[:, k] = np.mean(q == k, axis=0)
    p = 0.96 * p + 0.04 * 0.2
    p /= p.sum(axis=1, keepdims=True)
    return p


def compute_multicorr_weights(hist_prices: np.ndarray, ml_score: np.ndarray, cfg: dict) -> np.ndarray:
    n = hist_prices.shape[1]
    r = np.diff(hist_prices, axis=0) / hist_prices[:-1]

    def get_corr(lb):
        rw = r[-min(lb, len(r)):]
        val = ~np.isnan(rw).any(axis=0)
        C = np.eye(n)
        if val.sum() > 5:
            Rv = rw[:, val]
            sd = np.clip(np.std(Rv, axis=0, ddof=1), 1e-6, None)
            Zv = (Rv - np.mean(Rv, axis=0)) / sd
            c = LedoitWolf(assume_centered=True).fit(Zv).covariance_
            d = np.sqrt(np.diag(c))
            C[np.ix_(val, val)] = c / np.outer(d, d)
        return C, val

    c_60, _ = get_corr(60)
    c0, _ = get_corr(120)
    c1, v1 = get_corr(252)
    c2, _ = get_corr(360)
    w60 = float(cfg.get("w_60", 0.10))
    w120 = float(cfg.get("w_120", 0.15))
    w252 = float(cfg.get("w_252", 0.375))
    w360 = float(cfg.get("w_360", 0.375))
    corr = w60 * c_60 + w120 * c0 + w252 * c1 + w360 * c2
    eye_s = float(cfg.get("eye_shrink", 0.20))
    corr = (1.0 - eye_s) * corr + eye_s * np.eye(n)

    # Valid assets at cutoff
    valid = v1 & (~np.isnan(hist_prices[-1]))
    m = int(valid.sum())
    w = np.zeros(n, dtype=np.float64)
    if m > 5:
        c_sub = corr[np.ix_(valid, valid)]
        rw = r[-min(252, len(r)):, valid]
        sh = np.nanmean(rw, axis=0) / (np.nanstd(rw, axis=0, ddof=1) + 1e-8)
        sh_z = np.clip((sh - np.mean(sh)) / (np.std(sh) + 1e-8), -3.0, 3.0)

        ml_v = ml_score[valid]
        ml_z = np.clip((ml_v - np.mean(ml_v)) / (np.std(ml_v) + 1e-8), -3.0, 3.0)

        alpha_sh = float(cfg.get("alpha_sh", 0.015))
        alpha_ml = float(cfg.get("alpha_ml", 0.004))
        max_w = float(cfg.get("max_w", 0.05))

        w0 = np.full(m, 1.0 / m)
        res = minimize(
            lambda x: 0.5 * (x @ c_sub @ x) - alpha_sh * (sh_z @ x) - alpha_ml * (ml_z @ x),
            w0,
            jac=lambda x: (c_sub @ x) - alpha_sh * sh_z - alpha_ml * ml_z,
            bounds=[(0.0, max_w)] * m,
            constraints={"type": "eq", "fun": lambda x: np.sum(x) - 1.0},
        )
        w[valid] = np.maximum(res.x, 0.0)
    else:
        w[:] = 1.0 / n

    target_l1 = float(cfg.get("target_l1", 0.2500001))
    l1 = np.sum(np.abs(w))
    if l1 > 1e-12:
        w = w / l1 * target_l1
    else:
        w[:] = target_l1 / n
    return w


def load_data(input_dir: str):
    task_path = os.path.join(input_dir, "task.json")
    prices_path = os.path.join(input_dir, "prices.csv")
    with open(task_path, "r") as f:
        task = json.load(f)
    df = pd.read_csv(prices_path)
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values("date").reset_index(drop=True)
    cutoff = pd.to_datetime(task["cutoff"])
    df = df[df["date"] <= cutoff].reset_index(drop=True)
    return task, df


def predict_from_artifacts(task: dict, df: pd.DataFrame, work_dir: str) -> pd.DataFrame:
    assets = task["assets"]
    origin_id = task["origin_id"]
    prices = df[assets].values.astype(np.float64)
    n = len(assets)

    with open(os.path.join(work_dir, "ensemble_config.json"), "r") as f:
        cfg = json.load(f)

    # Approximate trading days in horizon (default 20)
    try:
        bdays = int(np.busday_count(task["cutoff"], task["forecast_end"]))
        horizon_days = max(5, min(30, bdays))
    except Exception:
        horizon_days = 20

    # Family 1: Statistical Student-t Monte Carlo
    p_stat = stat_mc_predict(
        prices,
        horizon_days=horizon_days,
        n_sim=int(cfg.get("n_sim", 10000)),
        df_t=float(cfg.get("df_t", 6.0)),
        seed=42,
        drift_scale=float(cfg.get("drift_scale", 0.5)),
    )

    # Extract causal features dynamically from --input
    X_feat, _, _ = extract_features_at_cutoff(prices)

    # Family 2: LightGBM Ordinal + Return Rank
    with open(os.path.join(work_dir, "lgb_models.pkl"), "rb") as f:
        lgb_bundle = pickle.load(f)

    cum_lgb = np.zeros((n, 4), dtype=np.float64)
    for seed_models in lgb_bundle["ord_models"]:
        cum_lgb += np.column_stack([m.predict(X_feat) for m in seed_models])
    cum_lgb /= len(lgb_bundle["ord_models"])
    p_lgb = probs_from_cum(cum_lgb)

    lgb_ret = np.mean([m.predict(X_feat) for m in lgb_bundle["ret_models"]], axis=0)

    # Family 3: PyTorch OrdinalResNet ensemble
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(os.path.join(work_dir, "torch_models.pt"), map_location=device, weights_only=False)
    mu = ckpt["mu"]
    sd = ckpt["sd"]
    x_norm = np.clip((X_feat - mu) / sd, -4.0, 4.0).astype(np.float32)
    xt = torch.tensor(x_norm, device=device)

    cum_nn = np.zeros((n, 4), dtype=np.float64)
    nn_ret = np.zeros(n, dtype=np.float64)
    arch_types = ckpt.get("arch_types", ["res"] * len(ckpt["states"]))
    with torch.no_grad():
        for state, atype in zip(ckpt["states"], arch_types):
            if atype == "gated":
                model = GatedOrdinalNet(in_dim=X_feat.shape[1], hidden=ckpt["hidden"], dropout=0.5).to(device)
            else:
                model = OrdinalResNet(in_dim=X_feat.shape[1], hidden=ckpt["hidden"], dropout=0.5).to(device)
            model.load_state_dict({k: v.to(device) for k, v in state.items()})
            model.eval()
            c_out, r_out = model(xt, 0.0)
            cum_nn += c_out.cpu().numpy()
            nn_ret += r_out.cpu().numpy()
    cum_nn /= len(ckpt["states"])
    nn_ret /= len(ckpt["states"])
    p_nn = probs_from_cum(cum_nn)

    # 3-Family RPS Ensemble
    w_stat, w_lgb, w_nn = cfg["rps_weights"]
    probs = w_stat * p_stat + w_lgb * p_lgb + w_nn * p_nn
    probs = np.clip(probs, 1e-7, 1.0)
    probs = probs / probs.sum(axis=1, keepdims=True)

    # Portfolio weights: Multi-Window Correlation Minimization + Shrunk Sharpe + ML Tilt
    ml_score = 0.5 * ((lgb_ret - np.mean(lgb_ret)) / (np.std(lgb_ret) + 1e-8)) + \
               0.5 * ((nn_ret - np.mean(nn_ret)) / (np.std(nn_ret) + 1e-8))
    weights = compute_multicorr_weights(prices, ml_score, cfg["portfolio"])

    out = pd.DataFrame({
        "origin_id": origin_id,
        "series_id": assets,
        "p1": probs[:, 0],
        "p2": probs[:, 1],
        "p3": probs[:, 2],
        "p4": probs[:, 3],
        "p5": probs[:, 4],
        "weight": weights,
    })
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    work_dir = os.path.dirname(os.path.abspath(__file__))
    task, df = load_data(args.input)
    out = predict_from_artifacts(task, df, work_dir)
    out.to_csv(args.output, index=False, float_format="%.12f")


if __name__ == "__main__":
    main()
