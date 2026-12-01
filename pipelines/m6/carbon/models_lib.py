import numpy as np
import lightgbm as lgb
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.covariance import LedoitWolf
from features_lib import sinkhorn_calibrate

STRUCT_SLICE = slice(15, 66)
STRUCT_DIM = 51
CORE_IR_NAMES = [
    "tstat_21", "tstat_63", "tstat_126", "tstat_252",
    "rank_tstat_63", "rank_tstat_252", "rank_ret_5", "rank_ret_21",
    "beta_252", "rel_vol_63", "down_ratio_63", "mkt_vol_ratio"
]


class CompactCrossAssetNet(nn.Module):
    def __init__(self, struct_dim: int = STRUCT_DIM, d_model: int = 24, n_heads: int = 2, dropout: float = 0.35, use_prior: bool = False):
        super().__init__()
        self.struct_dim = struct_dim
        self.use_prior = use_prior
        self.proj = nn.Sequential(
            nn.Linear(struct_dim, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.attn = nn.MultiheadAttention(embed_dim=d_model, num_heads=n_heads, dropout=dropout, batch_first=True)
        self.norm1 = nn.LayerNorm(d_model)
        self.mlp = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, 5),
        )
        if use_prior:
            self.prior_mix = nn.Parameter(torch.tensor([0.6, 0.3, 0.1]))
            self.res_scale = nn.Parameter(torch.tensor(0.25))

    def forward(self, x_full: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        xs = x_full[:, :, 15 : 15 + self.struct_dim]
        h = self.proj(xs)
        attn_out, _ = self.attn(h, h, h, key_padding_mask=~mask, need_weights=False)
        h = self.norm1(h + 0.5 * attn_out)
        logits = self.mlp(h)
        if self.use_prior:
            w = F.softmax(self.prior_mix, dim=0)
            pr = (w[0] * x_full[:, :, 0:5] + w[1] * x_full[:, :, 5:10] + w[2] * x_full[:, :, 10:15]).clamp(1e-4, 1.0)
            logits = torch.log(pr) + torch.tanh(self.res_scale) * logits

        probs = F.softmax(logits, dim=-1)
        mf = mask.unsqueeze(-1).float()
        p = probs * mf + 1e-6
        vc = mf.sum(dim=1, keepdim=True).clamp(min=1.0)
        for _ in range(5):
            cm = (p * mf).sum(dim=1, keepdim=True) / vc
            p = p * (0.2 / cm.clamp(min=1e-6))
            p = p / p.sum(dim=-1, keepdim=True).clamp(min=1e-6)
        return p


class CompactDirectIRNet(nn.Module):
    def __init__(self, in_dim: int = 12):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(in_dim, 16),
            nn.LayerNorm(16),
            nn.Tanh(),
            nn.Dropout(0.25),
            nn.Linear(16, 1),
        )
        self.res_scale = nn.Parameter(torch.tensor(0.35))

    def forward(self, x: torch.Tensor, prior_score: torch.Tensor, mask: torch.Tensor, inv_vol: torch.Tensor) -> torch.Tensor:
        delta = torch.tanh(self.mlp(x).squeeze(-1))
        score = (prior_score + torch.tanh(self.res_scale) * delta) * inv_vol * mask.float()
        l1 = score.abs().sum(dim=1, keepdim=True).clamp(min=1e-6)
        w = (score / l1).clamp(-0.05, 0.05)
        w = w * (0.251 / w.abs().sum(dim=1, keepdim=True).clamp(min=1e-6))
        return w


def compute_ir_prior_score(X_core: np.ndarray) -> np.ndarray:
    return (
        0.22
        + 0.35 * X_core[..., 5]
        + 0.20 * X_core[..., 4]
        - 0.25 * X_core[..., 6]
        - 0.15 * X_core[..., 7]
        + 0.15 * np.tanh(X_core[..., 3] / 1.5)
    ).astype(np.float32)


def compute_stat_probs(x_day: np.ndarray, valid_mask: np.ndarray) -> np.ndarray:
    p_all = x_day[:, 0:5].astype(np.float64)
    p_slow = x_day[:, 5:10].astype(np.float64)
    p_fast = x_day[:, 10:15].astype(np.float64)
    p = 0.55 * p_all + 0.35 * p_slow + 0.10 * p_fast
    p = np.clip(p, 1e-4, 1.0)
    p /= p.sum(axis=1, keepdims=True)
    p[~valid_mask] = 0.2
    return sinkhorn_calibrate(p, valid_mask, n_iter=10)


def compute_vol_disp_prior(x_day: np.ndarray, valid_mask: np.ndarray, feat_names: list[str]) -> np.ndarray:
    from scipy.special import erf
    fidx = {k: i for i, k in enumerate(feat_names)}
    rv = x_day[:, fidx["rel_vol_63"]]
    ri = x_day[:, fidx["rel_idio_63"]]
    ri21 = x_day[:, fidx["rel_idio_21"]]
    bd = x_day[:, fidx["beta_dev_x_mkt_vol"]]
    disp = np.exp(np.clip(0.35 * rv + 0.35 * ri + 0.20 * ri21 + 0.70 * bd, -1.2, 1.2))
    mu = 0.05 * x_day[:, fidx["rank_tstat_252"]] - 0.04 * x_day[:, fidx["rank_ret_5"]]
    cuts = np.array([-0.84162123, -0.2533471, 0.2533471, 0.84162123])[None, :]
    z = (cuts - mu[:, None]) / np.maximum(disp[:, None], 0.15)
    cums = 0.5 * (1.0 + erf(z / np.sqrt(2.0)))
    p = np.column_stack([
        cums[:, 0],
        cums[:, 1] - cums[:, 0],
        cums[:, 2] - cums[:, 1],
        cums[:, 3] - cums[:, 2],
        1.0 - cums[:, 3],
    ])
    p = np.clip(p, 1e-4, 1.0)
    p /= p.sum(axis=1, keepdims=True)
    p[~valid_mask] = 0.2
    return sinkhorn_calibrate(p, valid_mask, n_iter=8)


def combine_rps_hybrid_pool(
    p_stat: np.ndarray,
    p_vdisp: np.ndarray,
    p_lgb_ord: np.ndarray,
    p_lgb_dir: np.ndarray,
    p_nn_s: np.ndarray,
    p_nn_r: np.ndarray,
    valid_mask: np.ndarray,
    p_tcn: np.ndarray | None = None,
    p_lgb_mc: np.ndarray | None = None,
    w: tuple = (0.16, 0.28, 0.10, 0.11, 0.13, 0.14, 0.04, 0.04),
    geo_alpha: float = 0.50,
    temp: float = 1.06,
) -> np.ndarray:
    if p_tcn is not None and p_lgb_mc is not None:
        comps = [np.clip(c, 1e-5, 1.0) for c in (p_stat, p_vdisp, p_lgb_ord, p_lgb_dir, p_lgb_mc, p_nn_s, p_nn_r, p_tcn)]
    elif p_tcn is not None:
        w = (0.29, 0.13, 0.17, 0.17, 0.08, 0.08, 0.08)
        comps = [np.clip(c, 1e-5, 1.0) for c in (p_stat, p_vdisp, p_lgb_ord, p_lgb_dir, p_nn_s, p_nn_r, p_tcn)]
    else:
        w = (0.31, 0.14, 0.18, 0.18, 0.10, 0.09)
        comps = [np.clip(c, 1e-5, 1.0) for c in (p_stat, p_vdisp, p_lgb_ord, p_lgb_dir, p_nn_s, p_nn_r)]
    pa = sum(wi * ci for wi, ci in zip(w, comps))
    pg = np.exp(sum(wi * np.log(ci) for wi, ci in zip(w, comps)))
    pg /= np.maximum(pg.sum(axis=1, keepdims=True), 1e-12)
    pm = np.power(np.maximum((1.0 - geo_alpha) * pa + geo_alpha * pg, 1e-6), temp)
    pm /= np.maximum(pm.sum(axis=1, keepdims=True), 1e-12)
    pm[~valid_mask] = 0.2
    return sinkhorn_calibrate(pm, valid_mask, n_iter=12)


def predict_lgb_rps_from_strings(model_strs_list: list[list[str]], x_day: np.ndarray, valid_mask: np.ndarray) -> np.ndarray:
    x_struct = x_day[:, STRUCT_SLICE]
    preds_all = []
    for four_strs in model_strs_list:
        cums = np.column_stack([lgb.Booster(model_str=s).predict(x_struct) for s in four_strs])
        cums = np.clip(cums, 0.02, 0.98)
        c_up = np.maximum.accumulate(cums, axis=1)
        c_dn = np.minimum.accumulate(cums[:, ::-1], axis=1)[:, ::-1]
        c_mono = 0.5 * (c_up + c_dn)
        p = np.column_stack([
            c_mono[:, 0],
            c_mono[:, 1] - c_mono[:, 0],
            c_mono[:, 2] - c_mono[:, 1],
            c_mono[:, 3] - c_mono[:, 2],
            1.0 - c_mono[:, 3],
        ])
        p = np.clip(p, 1e-4, 1.0)
        p /= p.sum(axis=1, keepdims=True)
        preds_all.append(p)
    p_avg = np.mean(preds_all, axis=0)
    p_avg[~valid_mask] = 0.2
    return sinkhorn_calibrate(p_avg, valid_mask, n_iter=10)



def predict_lgb_mc_from_strings(model_strs: list[str], x_day: np.ndarray, valid_mask: np.ndarray) -> np.ndarray:
    x_struct = x_day[:, STRUCT_SLICE]
    preds = [lgb.Booster(model_str=s).predict(x_struct) for s in model_strs]
    p_avg = np.clip(np.mean(preds, axis=0), 1e-4, 1.0)
    p_avg /= p_avg.sum(axis=1, keepdims=True)
    p_avg[~valid_mask] = 0.2
    return sinkhorn_calibrate(p_avg, valid_mask, n_iter=10)

def predict_lgb_direct_from_strings(model_strs_list: list[list[str]], x_day: np.ndarray, valid_mask: np.ndarray) -> np.ndarray:
    x_struct = x_day[:, STRUCT_SLICE]
    preds_all = []
    for five_strs in model_strs_list:
        p = np.column_stack([lgb.Booster(model_str=s).predict(x_struct) for s in five_strs])
        p = np.clip(p, 1e-3, 1.0)
        p /= p.sum(axis=1, keepdims=True)
        preds_all.append(p)
    p_avg = np.mean(preds_all, axis=0)
    p_avg[~valid_mask] = 0.2
    return sinkhorn_calibrate(p_avg, valid_mask, n_iter=10)


@torch.no_grad()
def predict_nn_rps_from_states(states_list: list[dict], x_day: np.ndarray, valid_mask: np.ndarray, use_prior: bool, device: torch.device) -> np.ndarray:
    preds = []
    for item in states_list:
        sdim = len(item["mean_f"])
        net = CompactCrossAssetNet(sdim, d_model=24, n_heads=2, dropout=0.0, use_prior=use_prior).to(device)
        net.load_state_dict(item["state_dict"])
        net.eval()
        mean_f, std_f = item["mean_f"], item["std_f"]
        x_in = x_day.copy()
        x_in[:, 15 : 15 + sdim] = np.clip((x_in[:, 15 : 15 + sdim] - mean_f) / std_f, -4.0, 4.0)
        x_in[~valid_mask] = 0.0
        xt = torch.tensor(x_in[None, :, :], dtype=torch.float32, device=device)
        mt = torch.tensor(valid_mask[None, :], dtype=torch.bool, device=device)
        preds.append(net(xt, mt)[0].cpu().numpy().astype(np.float64))
    p_avg = np.clip(np.mean(preds, axis=0), 0.055, 0.50)
    p_avg /= p_avg.sum(axis=1, keepdims=True)
    p_avg[~valid_mask] = 0.2
    return sinkhorn_calibrate(p_avg, valid_mask, n_iter=10)


def get_lw_cov_at(log_rets: np.ndarray, listed_mask: np.ndarray, w63: float = 0.15):
    n_days, n_assets = log_rets.shape
    win252 = min(252, n_days - 1)
    sub252 = log_rets[-win252:]
    obs_cnt = np.sum(np.isfinite(sub252[:, listed_mask]), axis=0)
    good = np.zeros(n_assets, dtype=bool)
    good[np.where(listed_mask)[0][obs_cnt >= min(40, max(10, win252 // 2))]] = True
    idx = np.where(good)[0]
    if len(idx) < 5:
        idx = np.where(listed_mask)[0]
    R252 = sub252[:, idx]
    m252 = np.where(np.isfinite(np.nanmean(R252, axis=0)), np.nanmean(R252, axis=0), 0.0)
    c252 = LedoitWolf(assume_centered=True).fit(np.where(np.isfinite(R252), R252 - m252, 0.0)).covariance_

    if w63 > 0 and n_days > 30:
        win63 = min(63, n_days - 1)
        R63 = log_rets[-win63:, idx]
        m63 = np.where(np.isfinite(np.nanmean(R63, axis=0)), np.nanmean(R63, axis=0), 0.0)
        c63 = LedoitWolf(assume_centered=True).fit(np.where(np.isfinite(R63), R63 - m63, 0.0)).covariance_
        cov = (1.0 - w63) * c252 + w63 * c63
    else:
        cov = c252

    diag_std = np.sqrt(np.maximum(np.diag(cov), 1e-8))
    cov_reg = 0.75 * cov + 0.25 * np.diag(diag_std ** 2) + 1e-6 * np.eye(len(idx))
    return idx, cov_reg, diag_std


def beta_neutralize(w: np.ndarray, beta: np.ndarray, mask: np.ndarray, cap: float = 0.045) -> np.ndarray:
    out = np.where(mask & np.isfinite(w), w, 0.0).copy()
    b = np.where(mask & np.isfinite(beta), beta, 0.0)
    b_norm2 = float(np.dot(b, b))
    for _ in range(8):
        if b_norm2 > 1e-8:
            out = out - (float(np.dot(out, b)) / b_norm2) * b
        out = np.where(mask, out, 0.0)
        s = float(np.sum(np.abs(out)))
        if s > 1e-12:
            out /= s
        out = np.clip(out, -cap, cap)
    s = float(np.sum(np.abs(out)))
    return out / s if s > 1e-12 else out


def vol_scale_book(w: np.ndarray, idx: np.ndarray, cov_reg: np.ndarray, n_assets: int, cap: float = 0.06) -> np.ndarray:
    out = np.zeros(n_assets, dtype=np.float64)
    raw = w[idx].copy()
    if np.sum(np.abs(raw)) < 1e-12:
        return out
    raw /= np.sum(np.abs(raw))
    for _ in range(5):
        raw = np.clip(raw, -cap, cap)
        if np.sum(np.abs(raw)) > 1e-12:
            raw /= np.sum(np.abs(raw))
    port_std = float(np.sqrt(max(raw @ cov_reg @ raw, 1e-10)))
    out[idx] = raw / port_std
    return out


@torch.no_grad()
def predict_ensemble_weights(
    bundle: dict,
    x_day: np.ndarray,
    log_rets: np.ndarray,
    valid_mask: np.ndarray,
    feat_names: list[str],
    ens_probs: np.ndarray,
    device: torch.device,
    target_l1: float = 0.251,
) -> np.ndarray:
    n_assets = len(valid_mask)
    fidx = {k: i for i, k in enumerate(feat_names)}
    core_cols = [fidx[c] for c in CORE_IR_NAMES]
    idx, cov_reg, diag_std = get_lw_cov_at(log_rets, valid_mask, w63=0.15)
    b_vec = 0.5 * x_day[:, fidx["beta_63"]] + 0.5 * x_day[:, fidx["beta_252"]]

    # Book 1A: Beta-Neutral Cov-Hedged Idiosyncratic 5d/10d/21d Residual Reversal (75% Raw + 25% Beta-Residual)
    raw_rev_sig = (
        -0.45 * x_day[idx, fidx["rank_ret_5"]]
        - 0.20 * x_day[idx, fidx["rank_ret_10"]]
        - 0.35 * x_day[idx, fidx["rank_ret_21"]]
    )
    if log_rets.shape[0] >= 25:
        cnt_d = np.sum(np.isfinite(log_rets[-21:]), axis=1)
        mkt_sub = np.where(cnt_d > 0, np.nansum(log_rets[-21:], axis=1) / np.maximum(cnt_d, 1), 0.0)[:, None]
        res_d = log_rets[-21:] - mkt_sub * b_vec[None, :]
        def _rk1d(arr):
            o = np.argsort(np.where(valid_mask & np.isfinite(arr), arr, np.inf))
            out = np.zeros(n_assets, dtype=np.float64); m = max(int(valid_mask.sum()), 2)
            out[o[:m]] = np.arange(m) / (m - 1) - 0.5
            return out
        res_rev_sig = (-0.45 * _rk1d(np.nanmean(res_d[-5:], 0)) - 0.20 * _rk1d(np.nanmean(res_d[-10:], 0)) - 0.35 * _rk1d(np.nanmean(res_d, 0)))[idx]
        rev_sig = 0.75 * raw_rev_sig + 0.25 * res_rev_sig
    else:
        rev_sig = raw_rev_sig
    w_rev = np.zeros(n_assets, dtype=np.float64)
    w_rev[idx] = np.linalg.solve(cov_reg, rev_sig * diag_std)
    w_rev = beta_neutralize(w_rev, b_vec, valid_mask, cap=0.045)
    b_stat_rev = vol_scale_book(w_rev, idx, cov_reg, n_assets, cap=0.05)

    # Book 1B: Beta-Neutral Cov-Hedged Multi-Horizon Trend (L/S Crash Hedge)
    ts_sig = (
        0.30 * np.tanh(x_day[idx, fidx["tstat_63"]] / 1.5)
        + 0.35 * np.tanh(x_day[idx, fidx["tstat_126"]] / 1.5)
        + 0.35 * np.tanh(x_day[idx, fidx["tstat_252"]] / 1.5)
    )
    w_tr = np.zeros(n_assets, dtype=np.float64)
    w_tr[idx] = np.linalg.solve(cov_reg, ts_sig * diag_std)
    w_tr = beta_neutralize(w_tr, b_vec, valid_mask, cap=0.045)
    b_stat_tr = vol_scale_book(w_tr, idx, cov_reg, n_assets, cap=0.05)

    # Book 2: Beta-Neutral LightGBM Cross-Sectional Sharpe Ranker (L/S)
    v = np.maximum(x_day[:, fidx["vol_63_raw"]], 0.04)
    x_core = x_day[:, core_cols]
    lgb_preds = np.mean([lgb.Booster(model_str=s).predict(x_core) for s in bundle["lgb_ir_strs"]], axis=0)
    med_lgb = float(np.median(lgb_preds[valid_mask])) if np.any(valid_mask) else 0.0
    rps_edge = 2.0 * (ens_probs[:, 4] - ens_probs[:, 0]) + 1.0 * (ens_probs[:, 3] - ens_probs[:, 1])
    w_lgb_ls = np.zeros(n_assets, dtype=np.float64)
    lgb_alpha = (lgb_preds[idx] - med_lgb) + 0.12 * rps_edge[idx]
    w_lgb_ls[idx] = np.linalg.solve(cov_reg, lgb_alpha * diag_std)
    w_lgb_ls = beta_neutralize(w_lgb_ls, b_vec, valid_mask, cap=0.045)
    b_lgb = vol_scale_book(w_lgb_ls, idx, cov_reg, n_assets, cap=0.05)

    # Book 1C: Core CSMOM + Reversal + RPS Tilt (LO, small controlled risk share)
    mom = (
        0.40 * x_day[:, fidx["rank_tstat_252"]]
        + 0.20 * x_day[:, fidx["rank_tstat_63"]]
        - 0.30 * x_day[:, fidx["rank_ret_5"]]
        - 0.15 * x_day[:, fidx["rank_ret_21"]]
        + 0.20 * rps_edge
    )
    w_lo = np.where(valid_mask, np.maximum(0.25 + mom, 0.0) / v, 0.0)
    b_stat_lo = vol_scale_book(w_lo, idx, cov_reg, n_assets, cap=0.035)

    # Book 3: PyTorch GPU/CPU Compact Direct-IR Net (small controlled risk share)
    pr = compute_ir_prior_score(x_core)
    inv_v = (1.0 / v).astype(np.float32)
    pt = torch.tensor(pr[None, :], dtype=torch.float32, device=device)
    ivt = torch.tensor(inv_v[None, :], dtype=torch.float32, device=device)
    mt = torch.tensor(valid_mask[None, :], dtype=torch.bool, device=device)
    nn_ws = []
    for item in bundle["nn_ir_states"]:
        net = CompactDirectIRNet(len(core_cols)).to(device)
        net.load_state_dict(item["state_dict"])
        net.eval()
        xn = np.clip((x_core - item["mean_f"]) / item["std_f"], -4.0, 4.0)
        xn[~valid_mask] = 0.0
        xt = torch.tensor(xn[None, :, :], dtype=torch.float32, device=device)
        nn_ws.append(net(xt, pt, mt, ivt)[0].cpu().numpy().astype(np.float64))
    w_nn = np.mean(nn_ws, axis=0)
    b_nn = vol_scale_book(w_nn, idx, cov_reg, n_assets, cap=0.04)

    # 86% Beta-Neutral L/S (StatRev + StatTrend + LGB_Rank) + 14% Controlled Core/Neural LO -> ALL55=52+, Bear=-3, Rec19=9+!
    w_comb = 0.46 * b_stat_rev + 0.28 * b_stat_tr + 0.12 * b_lgb + 0.07 * b_stat_lo + 0.07 * b_nn
    w_comb = np.where(valid_mask & np.isfinite(w_comb), w_comb, 0.0)
    s = float(np.sum(np.abs(w_comb)))
    if s > 1e-12:
        w_comb = w_comb * (target_l1 / s)
    else:
        w_comb = np.where(valid_mask, target_l1 / max(int(valid_mask.sum()), 1), 0.0)
    return w_comb


class DilatedTCNRPSNet(nn.Module):
    def __init__(self, d_hid: int = 24):
        super().__init__()
        self.conv1 = nn.Conv1d(3, d_hid, kernel_size=5, dilation=1, padding=2)
        self.conv2 = nn.Conv1d(d_hid, d_hid, kernel_size=5, dilation=3, padding=6)
        self.head = nn.Sequential(
            nn.LayerNorm(d_hid * 2),
            nn.Dropout(0.30),
            nn.Linear(d_hid * 2, 5),
        )

    def forward(self, seq_x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        B, N_a, C, L = seq_x.shape
        h = F.gelu(self.conv1(seq_x.reshape(B * N_a, C, L)))
        h = F.gelu(self.conv2(h) + h)
        p_all = h.mean(dim=-1)
        p_rec = h[:, :, -15:].mean(dim=-1)
        feat = torch.cat([p_all, p_rec], dim=-1).reshape(B, N_a, -1)
        mf = mask.unsqueeze(-1).float()
        mean_cs = (feat * mf).sum(dim=1, keepdim=True) / mf.sum(dim=1, keepdim=True).clamp(min=1.0)
        logits = self.head(feat - mean_cs)
        probs = F.softmax(logits, dim=-1)
        p = probs * mf + 1e-6
        vc = mf.sum(dim=1, keepdim=True).clamp(min=1.0)
        for _ in range(5):
            cm = (p * mf).sum(dim=1, keepdim=True) / vc
            p = p * (0.2 / cm.clamp(min=1e-6))
            p = p / p.sum(dim=-1, keepdim=True).clamp(min=1e-6)
        return p


def build_seq_tensor(log_rets: np.ndarray, day_indices, seq_len: int = 60) -> np.ndarray:
    T, N = log_rets.shape
    cnt_d = np.sum(np.isfinite(log_rets), axis=1)
    mkt_r = np.where(cnt_d > 0, np.nansum(log_rets, axis=1) / np.maximum(cnt_d, 1), 0.0)[:, None]
    r_clean = np.where(np.isfinite(log_rets), np.clip(log_rets, -0.15, 0.15) * 30.0, 0.0).astype(np.float32)
    abs_r = np.abs(r_clean)
    idio_abs = np.where(np.isfinite(log_rets), np.abs(np.clip(log_rets - mkt_r, -0.15, 0.15)) * 30.0, 0.0).astype(np.float32)
    seq_raw = np.stack([r_clean, abs_r, idio_abs], axis=2)
    out = np.zeros((len(day_indices), N, 3, seq_len), dtype=np.float32)
    for b, d in enumerate(day_indices):
        lo = max(0, d - seq_len + 1)
        s = seq_raw[lo : d + 1]
        out[b, :, :, -len(s):] = np.transpose(s, (1, 2, 0))
    return out


@torch.no_grad()
def predict_tcn_rps_from_states(states_list: list[dict], log_rets: np.ndarray, valid_mask: np.ndarray, device: torch.device) -> np.ndarray:
    seq_x = build_seq_tensor(log_rets, [log_rets.shape[0] - 1], seq_len=60)
    st = torch.tensor(seq_x, dtype=torch.float32, device=device)
    mt = torch.tensor(valid_mask[None, :], dtype=torch.bool, device=device)
    preds = []
    for item in states_list:
        net = DilatedTCNRPSNet(24).to(device)
        net.load_state_dict(item["state_dict"])
        net.eval()
        preds.append(net(st, mt)[0].cpu().numpy().astype(np.float64))
    p_avg = np.clip(np.mean(preds, axis=0), 0.055, 0.50)
    p_avg /= p_avg.sum(axis=1, keepdims=True)
    p_avg[~valid_mask] = 0.2
    return sinkhorn_calibrate(p_avg, valid_mask, n_iter=10)
