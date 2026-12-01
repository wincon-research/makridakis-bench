import math
import numba as nb
import numpy as np
import torch
import torch.nn as nn

from stat_models import decompose_eb_shrunk


@nb.njit(parallel=True, cache=True)
def extract_series_meta_features(
    y_flat: np.ndarray,
    offsets: np.ndarray,
    seasons: np.ndarray,
    freq_ids: np.ndarray,
    cat_ids: np.ndarray,
) -> np.ndarray:
    n_series = len(seasons)
    F_out = np.zeros((n_series, 18), dtype=np.float32)

    for i in nb.prange(n_series):
        y = y_flat[offsets[i] : offsets[i + 1]]
        n = len(y)
        fid = freq_ids[i]
        cid = cat_ids[i]
        m_meta = seasons[i]

        if 0 <= cid < 6:
            F_out[i, cid] = 1.0

        m_check = 168 if fid == 5 else (7 if fid == 4 else m_meta)
        f_stat = 0.0
        if m_check > 1 and n >= 2 * m_check + 2:
            sub_y = y[max(0, n - 364) :] if fid == 4 else y
            if len(sub_y) >= 2 * m_check + 2:
                _, _, f_stat = decompose_eb_shrunk(sub_y, m_check, 0.85, 1.5)

        ly = np.empty(n, dtype=np.float64)
        for t in range(n):
            ly[t] = math.log(max(1e-6, y[t]))

        a0 = ly[n - 1]
        long_slope = (a0 - ly[0]) / max(1.0, float(n - 1))

        w_med = min(n, 36)
        v0 = n - w_med
        tb = 0.5 * (w_med - 1.0)
        yb = np.mean(ly[v0:])
        num = 0.0
        den = 0.0
        for j in range(w_med):
            dt = j - tb
            num += dt * (ly[v0 + j] - yb)
            den += dt * dt
        med_slope = num / den if den > 0.0 else 0.0

        k_sh = min(n - 1, max(2, m_meta if m_meta > 1 else 4))
        short_slope = (a0 - ly[n - 1 - k_sh]) / float(max(1, k_sh))

        w_vol = min(n - 1, 48)
        diffs = np.empty(w_vol, dtype=np.float64)
        for j in range(w_vol):
            diffs[j] = ly[n - w_vol + j] - ly[n - w_vol + j - 1]
        mad_d = np.mean(np.abs(diffs)) if w_vol >= 1 else 0.0
        std_d = np.std(diffs) if w_vol >= 2 else 0.0

        acf1 = 0.0
        if w_vol >= 4 and std_d > 1e-9:
            dm = np.mean(diffs)
            cn = 0.0
            cd = 0.0
            for j in range(w_vol):
                cd += (diffs[j] - dm) ** 2
                if j >= 1:
                    cn += (diffs[j] - dm) * (diffs[j - 1] - dm)
            acf1 = cn / cd if cd > 1e-12 else 0.0

        min_r = np.min(ly[v0:])
        max_r = np.max(ly[v0:])
        mean4 = np.mean(ly[max(0, n - 4) :])

        F_out[i, 6] = math.log(float(max(2, n))) / 6.0
        F_out[i, 7] = max(-1.0, min(1.0, long_slope * 10.0))
        F_out[i, 8] = max(-1.0, min(1.0, med_slope * 10.0))
        F_out[i, 9] = max(-1.0, min(1.0, short_slope * 10.0))
        F_out[i, 10] = max(-1.0, min(1.0, (short_slope - med_slope) * 10.0))
        F_out[i, 11] = min(2.0, mad_d * 5.0)
        F_out[i, 12] = min(2.0, std_d * 5.0)
        F_out[i, 13] = max(-1.0, min(1.0, acf1))
        F_out[i, 14] = math.log1p(max(0.0, min(500.0, f_stat))) / 5.0
        F_out[i, 15] = min(4.0, a0 - min_r)
        F_out[i, 16] = min(4.0, max_r - a0)
        F_out[i, 17] = max(-2.0, min(2.0, a0 - mean4))

    return F_out


def build_augmented_meta_features(base_meta_f: np.ndarray, P_f: np.ndarray) -> np.ndarray:
    lp = np.log(np.clip(P_f, 1e-6, 1e15))  # (K, N, H)
    anch_h = lp[0, :, -1]

    key_idxs = [8, 10, 12, 14, 15, 16, 17] if P_f.shape[0] >= 18 else [8, 10, 12, 14, 15, 16]
    key_lp = lp[key_idxs]

    std_step1 = np.std(key_lp[:, :, 0], axis=0)
    std_steph = np.std(key_lp[:, :, -1], axis=0)
    range_steph = np.max(key_lp[:, :, -1], axis=0) - np.min(key_lp[:, :, -1], axis=0)

    d_dotm = np.clip(lp[10, :, -1] - anch_h, -2.0, 2.0)
    d_ari = np.clip(lp[12, :, -1] - anch_h, -2.0, 2.0)
    d_nhits = np.clip(lp[14, :, -1] - anch_h, -2.0, 2.0)
    d_tcn = np.clip(lp[15, :, -1] - anch_h, -2.0, 2.0)
    d_lgb = np.clip(lp[16, :, -1] - anch_h, -2.0, 2.0)
    d_lgb2 = np.clip(lp[17, :, -1] - anch_h, -2.0, 2.0) if P_f.shape[0] >= 18 else d_lgb

    diff_nn_stat = np.clip(0.5 * (d_nhits + d_tcn) - 0.5 * (d_dotm + d_ari), -2.0, 2.0)
    diff_lgb_nn = np.clip(0.5 * (d_lgb + d_lgb2) - 0.5 * (d_nhits + d_tcn), -2.0, 2.0)
    diff_lgb1_2 = np.clip(d_lgb - d_lgb2, -2.0, 2.0)

    extra = np.stack(
        [
            np.clip(std_step1 * 5.0, 0.0, 3.0),
            np.clip(std_steph * 5.0, 0.0, 3.0),
            np.clip(range_steph * 3.0, 0.0, 4.0),
            d_dotm,
            d_ari,
            d_nhits,
            d_tcn,
            d_lgb,
            d_lgb2,
            diff_nn_stat,
            diff_lgb_nn,
            diff_lgb1_2,
        ],
        axis=1,
    ).astype(np.float32)

    return np.concatenate([base_meta_f, extra], axis=1)


class OWAMetaGateNet(nn.Module):
    """
    Dual-Space (Arithmetic + Geometric Convex Hull) Series-and-Step OWA Softmax Portfolio Network!
    Strictly bounded inside [min_k P_k, max_k P_k] for every series and horizon step!
    """
    def __init__(self, in_dim: int, horizon: int, n_models: int, hidden: int = 80, dropout: float = 0.25):
        super().__init__()
        self.horizon = horizon
        self.n_models = n_models
        self.base_logits = nn.Parameter(torch.zeros(1, horizon, n_models))
        self.am_gm_logit = nn.Parameter(torch.zeros(1, horizon))
        self.net = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Linear(in_dim, hidden),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, hidden // 2),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden // 2, n_models * 3 + 1),  # const + linear + quad horizon curves + series am/gm gate!
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

        h1 = torch.linspace(0.0, 1.0, steps=horizon).view(1, horizon, 1)
        h2 = (h1 - 0.5) ** 2
        self.register_buffer("h1", h1)
        self.register_buffer("h2", h2)

    def forward(self, meta_x: torch.Tensor, P_cand: torch.Tensor) -> torch.Tensor:
        B = meta_x.shape[0]
        K = self.n_models
        raw = self.net(meta_x)
        g_w = raw[:, : 3 * K].view(B, 3, K)
        g_am = raw[:, 3 * K :]  # (B, 1)

        logits = (
            self.base_logits
            + g_w[:, 0:1, :]
            + g_w[:, 1:2, :] * self.h1
            + g_w[:, 2:3, :] * self.h2
        )
        weights = torch.softmax(logits, dim=-1)  # (B, H, K)

        P_bhk = torch.clamp(P_cand.transpose(1, 2), min=1e-6)  # (B, H, K)
        pred_am = torch.sum(weights * P_bhk, dim=-1)
        pred_gm = torch.exp(torch.sum(weights * torch.log(P_bhk), dim=-1))

        lam = torch.sigmoid(self.am_gm_logit + g_am)  # (B, H) in (0, 1)
        return lam * pred_am + (1.0 - lam) * pred_gm
