import math
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy import sparse

from features import _group_sum, _group_mean


PAST_LEN = 112  # 16 full weeks


def build_seq_tensors_for_origin(Y, P, snap_all, cal_arr, hier, t0, H=28, past_len=PAST_LEN):
    """
    Build strictly causal sequence tensors for ALL N series at forecast origin t0:
      - x_past: (N, 10, past_len) float32
      - x_fut:  (N, 36, H) float32
      - x_stat: (N, 18) float32
      - anchor: (N, H) float32 (multiplicative baseline scale)
    Works dynamically for any N, t0, H, and hierarchy.
    """
    N = Y.shape[0]
    L = past_len
    Y_tr = Y[:, :t0]

    # --- Past slice [t0-L : t0] ---
    if t0 >= L:
        y_p = Y_tr[:, t0 - L:t0].astype(np.float32)
        p_p = P[:, t0 - L:t0].astype(np.float32)
        sn_p = snap_all[:, t0 - L:t0].astype(np.float32)
        wd_p = cal_arr['wday'][t0 - L:t0]
        he_p = cal_arr['has_ev'][t0 - L:t0]
    else:
        pad = L - t0
        y_p = np.pad(Y_tr.astype(np.float32), ((0, 0), (pad, 0)))
        p_p = np.pad(P[:, :t0].astype(np.float32), ((0, 0), (pad, 0)), mode='edge')
        sn_p = np.pad(snap_all[:, :t0].astype(np.float32), ((0, 0), (pad, 0)))
        wd_p = np.pad(cal_arr['wday'][:t0], (pad, 0), mode='edge')
        he_p = np.pad(cal_arr['has_ev'][:t0], (pad, 0))

    m7 = y_p[:, -7:].mean(axis=1)
    m14 = y_p[:, -14:].mean(axis=1)
    m28 = y_p[:, -28:].mean(axis=1)
    m56 = y_p[:, -56:].mean(axis=1)
    m112 = y_p.mean(axis=1)
    m365 = Y_tr[:, max(0, t0 - 365):t0].mean(axis=1)
    scale_s = np.maximum(0.45 * m28 + 0.35 * m56 + 0.20 * m112, 0.05).astype(np.float32)

    # Item-level & store-dept-level past sequences
    ic, ni = hier['item_codes'], hier['n_item']
    sdc, nsd = hier['sd_codes'], hier['n_sd']
    dc, nd = hier['dept_codes'], hier['n_dept']
    sc, nst = hier['store_codes'], hier['n_store']

    y_item_p = _group_mean(y_p, ic, ni)[ic]
    y_sd_p = _group_sum(y_p, sdc, nsd)
    sd_p_mean = np.maximum(y_sd_p.mean(axis=1, keepdims=True), 1.0)
    y_sd_p_norm = (y_sd_p / sd_p_mean)[sdc]

    # Price past relative to 28d mean
    P_te = P[:, t0:t0 + H].copy()
    P_last = P[:, t0 - 1]
    fill_v = np.nan_to_num(P_last, nan=0.0)
    P_te = np.where(np.isnan(P_te), fill_v[:, None], P_te)
    p_p_clean = np.where(np.isnan(p_p), P_te[:, :1], p_p)
    p_m28 = np.maximum(p_p_clean[:, -28:].mean(axis=1), 0.01)
    p_m112 = np.maximum(p_p_clean.mean(axis=1), 0.01)
    p_max112 = np.maximum(p_p_clean.max(axis=1), 0.01)

    wd_rad_p = 2.0 * np.pi * wd_p / 7.0
    x_past = np.empty((N, 10, L), dtype=np.float32)
    x_past[:, 0, :] = np.log1p(y_p)
    x_past[:, 1, :] = np.clip(y_p / scale_s[:, None], 0.0, 10.0)
    x_past[:, 2, :] = (y_p > 0).astype(np.float32)
    x_past[:, 3, :] = np.log1p(y_item_p)
    x_past[:, 4, :] = np.clip(y_sd_p_norm, 0.0, 4.0)
    x_past[:, 5, :] = sn_p
    x_past[:, 6, :] = np.clip(p_p_clean / p_m28[:, None] - 1.0, -0.5, 0.5)
    x_past[:, 7, :] = he_p[None, :]
    x_past[:, 8, :] = np.sin(wd_rad_p)[None, :]
    x_past[:, 9, :] = np.cos(wd_rad_p)[None, :]

    # --- Causal store x dept seasonal priors (for future covariates & anchor) ---
    win_sd = min(t0, 1095)
    Y_sd_long = _group_sum(Y_tr[:, t0 - win_sd:t0], sdc, nsd)
    w_sd_cal = min(win_sd, 182)
    Y_sd_c = Y_sd_long[:, -w_sd_cal:]
    wd_c = cal_arr['wday'][t0 - w_sd_cal:t0]
    xm_c = cal_arr['is_xmas'][t0 - w_sd_cal:t0] == 0
    sd_wd_mult = np.ones((nsd, 7), dtype=np.float32)
    sd_c_mean = np.maximum(Y_sd_c[:, xm_c].mean(axis=1), 1e-3)
    for wd_i in range(7):
        m = (wd_c == wd_i) & xm_c
        if m.any():
            sd_wd_mult[:, wd_i] = Y_sd_c[:, m].mean(axis=1) / sd_c_mean
    sd_wd_mult /= np.maximum(sd_wd_mult.mean(axis=1, keepdims=True), 1e-3)

    wd_long = cal_arr['wday'][t0 - win_sd:t0]
    xm_long = cal_arr['is_xmas'][t0 - win_sd:t0] == 0
    Y_sd_des = Y_sd_long / np.maximum(sd_wd_mult[:, wd_long], 0.1)
    sd_rep_idx = np.array([np.argmax(sdc == g) for g in range(nsd)], dtype=np.int32)
    sd_snap_tr = snap_all[sd_rep_idx, t0 - win_sd:t0]
    sd_snap_m = np.ones((nsd, 2), dtype=np.float32)
    for g in range(nsd):
        m1 = (sd_snap_tr[g] > 0.5) & xm_long
        m0 = (sd_snap_tr[g] <= 0.5) & xm_long
        if m1.any() and m0.any():
            v1, v0 = Y_sd_des[g, m1].mean(), Y_sd_des[g, m0].mean()
            avg = (v1 * m1.sum() + v0 * m0.sum()) / (m1.sum() + m0.sum())
            sd_snap_m[g, 1] = v1 / max(avg, 1e-3)
            sd_snap_m[g, 0] = v0 / max(avg, 1e-3)

    dm_long = cal_arr['dom'][t0 - win_sd:t0]
    Y_sd_des2 = Y_sd_des / np.maximum(sd_snap_m[np.arange(nsd)[:, None], sd_snap_tr.astype(np.int32)], 0.1)
    sd_dm_m = np.ones((nsd, 31), dtype=np.float32)
    sd_des2_mean = np.maximum(Y_sd_des2[:, xm_long].mean(axis=1), 1e-3)
    for dm_i in range(31):
        m = (dm_long == dm_i) & xm_long
        if m.any():
            cnt = float(m.sum())
            sd_dm_m[:, dm_i] = (Y_sd_des2[:, m].sum(axis=1) / sd_des2_mean + 3.0) / (cnt + 3.0)
    sd_dm_m /= np.maximum(sd_dm_m.mean(axis=1, keepdims=True), 1e-3)

    # Event lifts
    ev1_tr = cal_arr['ev1_idx'][t0 - win_sd:t0]
    ev2_tr = cal_arr['ev2_idx'][t0 - win_sd:t0]
    ev1_te = cal_arr['ev1_idx'][t0:t0 + H]
    ev2_te = cal_arr['ev2_idx'][t0:t0 + H]
    none_i = cal_arr['none_ev_idx']
    cs_sd = np.cumsum(np.pad(Y_sd_des2, ((0, 0), (14, 14)), mode='edge'), axis=1)
    local_sd = np.maximum((cs_sd[:, 28:] - cs_sd[:, :-28]) / 28.0, 1e-3)
    ev_res = Y_sd_des2 / local_sd[:, :win_sd]

    sd_ev_te = np.ones((nsd, H), dtype=np.float32)
    sd_ev_n1_te = np.ones((nsd, H), dtype=np.float32)
    for h_i in range(H):
        lift = np.ones(nsd, dtype=np.float32)
        for ei in (ev1_te[h_i], ev2_te[h_i]):
            if ei != none_i:
                m = (ev1_tr == ei) | (ev2_tr == ei)
                if m.any():
                    cnt = float(m.sum())
                    lift *= np.clip((ev_res[:, m].sum(axis=1) + 1.5) / (cnt + 1.5), 0.1, 1.8)
        sd_ev_te[:, h_i] = lift
        if t0 + h_i + 1 < len(cal_arr['ev1_idx']):
            ei_n = cal_arr['ev1_idx'][t0 + h_i + 1]
            if ei_n != none_i:
                m_n = (ev1_tr[1:] == ei_n) | (ev2_tr[1:] == ei_n)
                if m_n.any():
                    cnt = float(m_n.sum())
                    sd_ev_n1_te[:, h_i] = np.clip((ev_res[:, :-1][:, m_n].sum(axis=1) + 1.5) / (cnt + 1.5), 0.5, 1.6)

    if win_sd >= 392:
        sd_yoy_curr = Y_sd_long[:, win_sd - 364:win_sd - 364 + H].mean(axis=1)
        sd_yoy_prev = Y_sd_long[:, win_sd - 364 - 28:win_sd - 364].mean(axis=1)
        sd_yoy_ratio = np.clip((sd_yoy_curr + 1.0) / (sd_yoy_prev + 1.0), 0.7, 1.4)
    else:
        sd_yoy_ratio = np.ones(nsd, dtype=np.float32)

    # --- Future covariates (N, 36, H) ---
    wd_te = cal_arr['wday'][t0:t0 + H]
    dm_te = cal_arr['dom'][t0:t0 + H]
    dy_te = cal_arr['doy'][t0:t0 + H]
    he_te = cal_arr['has_ev'][t0:t0 + H]
    en1_te = cal_arr['ev_next1'][t0:t0 + H]
    en2_te = cal_arr['ev_next2'][t0:t0 + H]
    ep1_te = cal_arr['ev_prev1'][t0:t0 + H]
    xm_te = cal_arr['is_xmas'][t0:t0 + H]

    snap_te = snap_all[:, t0:t0 + H]
    snap_p1 = snap_all[:, t0 - 1:t0 + H - 1]
    snap_n1 = np.empty_like(snap_te)
    if t0 + H < snap_all.shape[1]:
        snap_n1[:, :] = snap_all[:, t0 + 1:t0 + H + 1]
    else:
        snap_n1[:, :-1] = snap_te[:, 1:]
        snap_n1[:, -1] = snap_te[:, -1]

    # YoY series features
    if t0 >= 392:
        yoy_same = Y_tr[:, t0 - 364:t0 - 364 + H]
        yoy_w7 = np.empty((N, H), dtype=np.float32)
        for h_i in range(H):
            ti = t0 - 364 + h_i
            yoy_w7[:, h_i] = Y_tr[:, max(0, ti - 3):min(t0, ti + 4)].mean(axis=1)
        item_yoy_w7 = _group_mean(yoy_w7, ic, ni)[ic]
    else:
        yoy_same = np.repeat(m28[:, None], H, axis=1)
        yoy_w7 = yoy_same
        item_yoy_w7 = np.repeat(_group_mean(m28, ic, ni)[ic][:, None], H, axis=1)

    sd_wd_b = sd_wd_mult[sdc][:, wd_te]
    sd_sn_b = sd_snap_m[sdc[:, None], snap_te.astype(np.int32)]
    sd_dm_b = sd_dm_m[sdc][:, dm_te]
    sd_ev_b = sd_ev_te[sdc]
    sd_evn1_b = sd_ev_n1_te[sdc]

    dom_rad = 2.0 * np.pi * dm_te / 31.0
    doy_rad = 2.0 * np.pi * dy_te / 365.25

    x_fut = np.empty((N, 36, H), dtype=np.float32)
    for wd_i in range(7):
        x_fut[:, wd_i, :] = (wd_te == wd_i).astype(np.float32)[None, :]
    c = 7
    x_fut[:, c, :] = np.sin(dom_rad)[None, :]; c += 1
    x_fut[:, c, :] = np.cos(dom_rad)[None, :]; c += 1
    x_fut[:, c, :] = (dm_te <= 2).astype(np.float32)[None, :]; c += 1
    x_fut[:, c, :] = ((dm_te >= 13) & (dm_te <= 15)).astype(np.float32)[None, :]; c += 1
    x_fut[:, c, :] = np.sin(doy_rad)[None, :]; c += 1
    x_fut[:, c, :] = np.cos(doy_rad)[None, :]; c += 1
    x_fut[:, c, :] = np.sin(2.0 * doy_rad)[None, :]; c += 1
    x_fut[:, c, :] = np.cos(2.0 * doy_rad)[None, :]; c += 1
    x_fut[:, c, :] = snap_te; c += 1
    x_fut[:, c, :] = snap_p1; c += 1
    x_fut[:, c, :] = snap_n1; c += 1
    x_fut[:, c, :] = he_te[None, :]; c += 1
    x_fut[:, c, :] = en1_te[None, :]; c += 1
    x_fut[:, c, :] = en2_te[None, :]; c += 1
    x_fut[:, c, :] = ep1_te[None, :]; c += 1
    x_fut[:, c, :] = xm_te[None, :]; c += 1
    x_fut[:, c, :] = sd_wd_b - 1.0; c += 1
    x_fut[:, c, :] = sd_sn_b - 1.0; c += 1
    x_fut[:, c, :] = sd_dm_b - 1.0; c += 1
    x_fut[:, c, :] = sd_ev_b - 1.0; c += 1
    x_fut[:, c, :] = sd_evn1_b - 1.0; c += 1
    x_fut[:, c, :] = np.log1p(np.maximum(P_te, 0.0)); c += 1
    x_fut[:, c, :] = np.clip(P_te / p_m28[:, None] - 1.0, -0.5, 0.5); c += 1
    x_fut[:, c, :] = np.clip(P_te / p_m112[:, None] - 1.0, -0.5, 0.5); c += 1
    x_fut[:, c, :] = np.clip(P_te / p_max112[:, None] - 1.0, -0.5, 0.5); c += 1
    x_fut[:, c, :] = np.log1p(yoy_same); c += 1
    x_fut[:, c, :] = np.log1p(yoy_w7); c += 1
    x_fut[:, c, :] = np.log1p(item_yoy_w7); c += 1
    x_fut[:, c, :] = (sd_yoy_ratio[sdc] - 1.0)[:, None]; c += 1
    assert c == 36

    # --- Static snapshot context (N, 18) ---
    z28 = (y_p[:, -28:] == 0).mean(axis=1, dtype=np.float32)
    z112 = (y_p == 0).mean(axis=1, dtype=np.float32)
    rev_nz = (y_p[:, ::-1] > 0)
    tz = np.where(rev_nz.any(axis=1), rev_nz.argmax(axis=1), L).astype(np.float32)
    oos = np.clip(tz * m56, 0.0, 20.0) / 10.0

    item_m28 = _group_mean(m28, ic, ni)[ic]
    sd_m28 = Y_sd_long[:, -28:].mean(axis=1)
    sd_m112 = Y_sd_long[:, -min(win_sd, 112):].mean(axis=1)
    sd_r = np.clip((sd_m28 + 1.0) / (sd_m112 + 1.0), 0.5, 2.0)
    dept_snap = _group_mean(sd_snap_m[sdc, 1], dc, nd)[dc]
    dept_z = _group_mean(z28, dc, nd)[dc]
    store_v = _group_sum(m28, sc, nst)
    store_sh = (store_v / max(store_v.sum(), 1.0))[sc]

    sn_112 = sn_p
    s1 = (y_p * sn_112).sum(axis=1) / np.maximum(sn_112.sum(axis=1), 1.0)
    s0 = (y_p * (1.0 - sn_112)).sum(axis=1) / np.maximum((1.0 - sn_112).sum(axis=1), 1.0)
    item_sn_r = np.clip((s1 + 0.05) / (s0 + 0.05), 0.3, 3.0)

    x_stat = np.stack([
        np.log1p(m7), np.log1p(m14), np.log1p(m28), np.log1p(m56), np.log1p(m112), np.log1p(m365),
        z28, z112, np.log1p(tz) / 5.0, oos,
        np.clip((m7 + 0.05) / (m28 + 0.05), 0.2, 3.0) - 1.0,
        np.clip((m28 + 0.05) / (m112 + 0.05), 0.2, 3.0) - 1.0,
        item_sn_r - 1.0, np.log1p(item_m28), np.log1p(sd_m28[sdc]) / 5.0,
        sd_r[sdc] - 1.0, dept_snap - 1.0, store_sh * 10.0,
    ], axis=1).astype(np.float32)

    # Multiplicative anchor (N, H)
    base_b = np.maximum(0.40 * m28 + 0.30 * m56 + 0.20 * m112 + 0.10 * m14, 0.02).astype(np.float32)
    anchor = base_b[:, None] * sd_wd_b * sd_sn_b * sd_dm_b * sd_ev_b * sd_evn1_b

    return x_past, x_fut, x_stat, anchor.astype(np.float32)


class ResDilatedBlock1D(nn.Module):
    def __init__(self, channels, kernel_size=7, dilation=1, dropout=0.1):
        super().__init__()
        pad = (kernel_size - 1) * dilation // 2
        self.conv1 = nn.Conv1d(channels, channels, kernel_size, padding=pad, dilation=dilation)
        self.norm1 = nn.GroupNorm(8, channels)
        self.conv2 = nn.Conv1d(channels, channels, kernel_size, padding=pad, dilation=dilation)
        self.norm2 = nn.GroupNorm(8, channels)
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        h = F.silu(self.norm1(self.conv1(x)))
        h = self.drop(h)
        h = self.norm2(self.conv2(h))
        return F.silu(x + h)


class M5Seq2HorizonNet(nn.Module):
    """
    Multi-Scale Dilated 1D-CNN Encoder + Weekday-Aligned Future Horizon Decoder.
    Outputs nonnegative bottom-level forecasts via multiplicative + additive residual over anchor.
    """
    def __init__(self, c_past=10, c_fut=36, c_stat=18, d_model=64, dropout=0.1):
        super().__init__()
        self.d_model = d_model
        # Past encoder
        self.past_in = nn.Conv1d(c_past, d_model, kernel_size=1)
        self.past_blocks = nn.Sequential(
            ResDilatedBlock1D(d_model, kernel_size=7, dilation=1, dropout=dropout),
            ResDilatedBlock1D(d_model, kernel_size=7, dilation=2, dropout=dropout),
            ResDilatedBlock1D(d_model, kernel_size=7, dilation=4, dropout=dropout),
            ResDilatedBlock1D(d_model, kernel_size=7, dilation=8, dropout=dropout),
        )
        # Static encoder
        self.stat_net = nn.Sequential(
            nn.Linear(c_stat, d_model),
            nn.LayerNorm(d_model),
            nn.SiLU(),
            nn.Linear(d_model, d_model),
            nn.SiLU(),
        )
        # Future decoder: takes [x_fut (36), past_wday_aligned (d), past_last7_aligned (d), past_global (d), stat (d)]
        dec_in = c_fut + 4 * d_model
        self.dec_proj = nn.Conv1d(dec_in, d_model, kernel_size=1)
        self.dec_blocks = nn.Sequential(
            ResDilatedBlock1D(d_model, kernel_size=3, dilation=1, dropout=dropout),
            ResDilatedBlock1D(d_model, kernel_size=3, dilation=2, dropout=dropout),
            ResDilatedBlock1D(d_model, kernel_size=3, dilation=4, dropout=dropout),
        )
        # Head: outputs log-multiplier over anchor + small additive offset
        self.head_mult = nn.Conv1d(d_model, 1, kernel_size=1)
        self.head_add = nn.Conv1d(d_model, 1, kernel_size=1)
        nn.init.zeros_(self.head_mult.weight)
        nn.init.zeros_(self.head_mult.bias)
        nn.init.zeros_(self.head_add.weight)
        nn.init.constant_(self.head_add.bias, -4.0)  # softplus(-4) ~ 0.018

    def forward(self, x_past, x_fut, x_stat, anchor):
        N, _, L = x_past.shape
        H = x_fut.shape[2]

        hp = self.past_blocks(self.past_in(x_past))  # (N, D, L)
        # Global mean pool over past
        hp_global = hp.mean(dim=2, keepdim=True).expand(-1, -1, H)  # (N, D, H)

        # Last 7 days aligned by (h % 7) -> since L is multiple of 7, t0 - 7 + (h % 7) is same weekday!
        hp_last7 = hp[:, :, -7:]  # (N, D, 7)
        idx_mod7 = torch.arange(H, device=x_past.device) % 7
        hp_last7_al = hp_last7[:, :, idx_mod7]  # (N, D, H)

        # Average per weekday across all L/7 weeks!
        n_wks = L // 7
        hp_wday = hp[:, :, -n_wks * 7:].view(N, self.d_model, n_wks, 7).mean(dim=2)  # (N, D, 7)
        hp_wday_al = hp_wday[:, :, idx_mod7]  # (N, D, H)

        hs = self.stat_net(x_stat).unsqueeze(2).expand(-1, -1, H)  # (N, D, H)

        dec_x = torch.cat([x_fut, hp_wday_al, hp_last7_al, hp_global, hs], dim=1)
        hd = self.dec_blocks(self.dec_proj(dec_x))

        log_m = torch.clamp(self.head_mult(hd).squeeze(1), -2.5, 2.5)
        add = F.softplus(self.head_add(hd).squeeze(1)) * 0.25
        pred = anchor * torch.exp(log_m) + add
        return pred


def scipy_csr_to_torch_sparse(S_csr, device):
    coo = S_csr.tocoo()
    indices = torch.tensor(np.vstack([coo.row, coo.col]), dtype=torch.long, device=device)
    values = torch.tensor(coo.data, dtype=torch.float32, device=device)
    return torch.sparse_coo_tensor(indices, values, size=coo.shape, device=device).coalesce()


def precompute_wrmsse_loss_params(Y, P, S_csr, slices, t0):
    """Fast computation of exact (scales, weights) for origin t0."""
    Y_tr = Y[:, :t0]
    Y_tr_agg = S_csr @ Y_tr.astype(np.float64)
    n_agg, T = Y_tr_agg.shape
    nz_mask = Y_tr_agg > 0
    has_nz = nz_mask.any(axis=1)
    first_nz = nz_mask.argmax(axis=1)
    diffs_sq = np.diff(Y_tr_agg, axis=1) ** 2
    csum_rev = np.cumsum(diffs_sq[:, ::-1], axis=1)[:, ::-1]
    scales = np.zeros(n_agg, dtype=np.float64)
    for i in range(n_agg):
        if has_nz[i] and first_nz[i] < T - 1:
            f = first_nz[i]
            scales[i] = csum_rev[i, f] / ((T - 1) - f)

    p_clean = np.nan_to_num(P[:, t0 - 28:t0], nan=0.0).astype(np.float64)
    dollars_b = (Y_tr[:, -28:].astype(np.float64) * p_clean).sum(axis=1)
    dollars_agg = S_csr @ dollars_b
    weights = np.zeros(n_agg, dtype=np.float64)
    for lo, hi in slices:
        s = dollars_agg[lo:hi].sum()
        if s > 0:
            weights[lo:hi] = (dollars_agg[lo:hi] / s) / len(slices)
    valid = (scales > 0) & (weights > 0)
    inv_sqrt_s = np.zeros(n_agg, dtype=np.float32)
    inv_sqrt_s[valid] = (weights[valid] / np.sqrt(scales[valid])).astype(np.float32)
    return inv_sqrt_s, valid


if __name__ == '__main__':
    import pickle
    from features import precompute_static_hierarchy, precompute_calendar_arrays
    from stat_model import get_snap_matrix

    with open('/tmp/m5_exp/cache.pkl', 'rb') as f:
        cache = pickle.load(f)
    hier = precompute_static_hierarchy(cache['meta'])
    cal_arr = precompute_calendar_arrays(cache['cal'], cache['P'].shape[1])
    snap_all = get_snap_matrix(cache['meta'], cache['cal'], cache['cal_state_keys'], cache['P'].shape[1])

    t0 = time.time()
    xp, xf, xs, anc = build_seq_tensors_for_origin(cache['Y'], cache['P'], snap_all, cal_arr, hier, 1913)
    print(f'Build seq tensors: {time.time()-t0:.2f}s | xp={xp.shape} xf={xf.shape} xs={xs.shape} anc={anc.shape}')

    device = torch.device('cuda')
    net = M5Seq2HorizonNet(d_model=64).to(device)
    S_gpu = scipy_csr_to_torch_sparse(cache['S'], device)

    t1 = time.time()
    with torch.amp.autocast('cuda', dtype=torch.bfloat16):
        out = net(
            torch.from_numpy(xp).to(device),
            torch.from_numpy(xf).to(device),
            torch.from_numpy(xs).to(device),
            torch.from_numpy(anc).to(device),
        )
    out_f32 = out.float()
    agg = torch.sparse.mm(S_gpu, out_f32)
    loss = agg.mean()
    loss.backward()
    torch.cuda.synchronize()
    print(f'GPU fwd+bwd (all 30490 series!): {time.time()-t1:.3f}s | peak VRAM={torch.cuda.max_memory_allocated()/1e9:.2f} GB | pred_mean={out_f32.mean().item():.4f}')
