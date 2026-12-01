import math
import numba as nb
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

LOOKBACK_MAP = {
    0: 24,   # YEARLY (h=6)
    1: 40,   # QUARTERLY (h=8)
    2: 84,   # MONTHLY (h=18)
    3: 104,  # WEEKLY (h=13)
    4: 112,  # DAILY (h=14)
    5: 336,  # HOURLY (h=48)
}

SEASON_EFF_MAP = {
    0: 1,
    1: 4,
    2: 12,
    3: 52,
    4: 7,
    5: 168,
}


class ResMLPBlock(nn.Module):
    def __init__(self, dim: int, hidden: int, out_dim: int, dropout: float = 0.1):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.fc1 = nn.Linear(dim, hidden)
        self.fc2 = nn.Linear(hidden, hidden)
        self.head = nn.Linear(hidden, out_dim)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.silu(self.fc1(self.norm(x)))
        h = self.drop(F.silu(self.fc2(h)))
        return self.head(h)


class NHITSBasisNet(nn.Module):
    def __init__(self, lookback: int, horizon: int, m_eff: int, width: int = 256, dropout: float = 0.1):
        super().__init__()
        self.lookback = lookback
        self.horizon = horizon
        self.m_eff = m_eff

        self.cat_emb = nn.Embedding(8, 8)
        p4_len = lookback // 4
        p2_len = lookback // 2
        ctx_dim = 15

        t_grid = torch.arange(1, horizon + 1, dtype=torch.float32) / float(horizon)
        phi94 = torch.cumsum(0.94 ** torch.arange(1, horizon + 1, dtype=torch.float32), dim=0) / float(horizon)
        phi85 = torch.cumsum(0.85 ** torch.arange(1, horizon + 1, dtype=torch.float32), dim=0) / float(horizon)
        trend_basis = torch.stack([torch.ones_like(t_grid), t_grid, phi94, phi85], dim=0)
        self.register_buffer("trend_basis", trend_basis)

        n_harm = min(6, max(2, m_eff // 2)) if m_eff > 1 else 2
        period = float(m_eff) if m_eff > 1 else float(horizon * 2)
        steps = torch.arange(1, horizon + 1, dtype=torch.float32)
        harm_list = []
        for k in range(1, n_harm + 1):
            ang = 2.0 * math.pi * k * steps / period
            harm_list.append(torch.sin(ang))
            harm_list.append(torch.cos(ang))
        fourier_basis = torch.stack(harm_list, dim=0)
        self.register_buffer("fourier_basis", fourier_basis)

        # Vectorized seasonal lag gather indices!
        slag_idxs = []
        if m_eff > 1 and lookback >= m_eff:
            for k in (1, 2, 3):
                for s in range(horizon):
                    idx = lookback + s - k * m_eff
                    slag_idxs.append(max(0, min(lookback - 1, idx)))
        self.has_slags = len(slag_idxs) > 0
        if self.has_slags:
            self.register_buffer("slag_idx", torch.tensor(slag_idxs, dtype=torch.long))

        self.block_trend = ResMLPBlock(p4_len * 2 + ctx_dim, width, lookback + 4, dropout)
        self.block_seas = ResMLPBlock(p2_len * 2 + ctx_dim, width, lookback + 2 * n_harm, dropout)
        b3_in = lookback * 3 + ctx_dim + len(slag_idxs)
        self.block_fine1 = ResMLPBlock(b3_in, width, lookback + horizon, dropout)
        self.block_fine2 = ResMLPBlock(lookback + ctx_dim, width // 2, horizon, dropout)
        self.anchor_weight = nn.Parameter(torch.tensor(0.5))

    def forward(self, x_log_seq: torch.Tensor, valid_mask: torch.Tensor, stats: torch.Tensor, cat_id: torch.Tensor):
        W = self.lookback
        last_val = x_log_seq[:, -1:]
        k_anch = min(self.m_eff if self.m_eff > 1 else 3, W)
        mean_recent = x_log_seq[:, -k_anch:].mean(dim=1, keepdim=True)
        aw = torch.sigmoid(self.anchor_weight)
        anchor = aw * last_val + (1.0 - aw) * mean_recent

        res = x_log_seq - anchor
        scale = torch.clamp((res[:, 1:] - res[:, :-1]).abs().mean(dim=1, keepdim=True), min=1e-3)
        ctx = torch.cat([self.cat_emb(cat_id), stats], dim=-1)

        r_p4 = F.avg_pool1d(res.unsqueeze(1), kernel_size=4, stride=4).squeeze(1)
        out1 = self.block_trend(torch.cat([r_p4, r_p4 / scale, ctx], dim=-1))
        res1 = res - out1[:, :W] * valid_mask
        fc_trend = torch.matmul(out1[:, W:], self.trend_basis)

        r_p2 = F.avg_pool1d(res1.unsqueeze(1), kernel_size=2, stride=2).squeeze(1)
        out2 = self.block_seas(torch.cat([r_p2, r_p2 / scale, ctx], dim=-1))
        res2 = res1 - out2[:, :W] * valid_mask
        fc_seas = torch.matmul(out2[:, W:], self.fourier_basis)

        if self.has_slags:
            in3 = torch.cat([res2, res2 / scale, valid_mask, ctx, res[:, self.slag_idx]], dim=-1)
        else:
            in3 = torch.cat([res2, res2 / scale, valid_mask, ctx], dim=-1)

        out3 = self.block_fine1(in3)
        res3 = res2 - out3[:, :W] * valid_mask
        fc_fine2 = self.block_fine2(torch.cat([res3, ctx], dim=-1))

        log_pred = anchor + fc_trend + fc_seas + out3[:, W:] + fc_fine2
        log_pred = torch.clamp(log_pred, min=anchor - 3.5, max=anchor + 3.5)
        return torch.exp(log_pred)


class PatchMixerBlock(nn.Module):
    def __init__(self, n_patches: int, d_model: int, dropout: float = 0.1):
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.time_mlp = nn.Sequential(
            nn.Linear(n_patches, n_patches * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(n_patches * 2, n_patches),
        )
        self.norm2 = nn.LayerNorm(d_model)
        self.chan_mlp = nn.Sequential(
            nn.Linear(d_model, d_model * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 2, d_model),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, P, D)
        h = self.norm1(x).transpose(1, 2)
        x = x + self.time_mlp(h).transpose(1, 2)
        x = x + self.chan_mlp(self.norm2(x))
        return x


class TCNGRUSeqNet(nn.Module):
    """
    Distinct GPU Architecture 2: Ratio-Domain Patch-TSMixer Network!
    Splits [ratio, diff1, diff_m, mask] into temporal patches, mixes across patches & channels
    with TSMixer blocks, and predicts ratio trajectory y_{n+h} / scale in linear ratio space.
    """
    def __init__(self, lookback: int, horizon: int, m_eff: int, hidden: int = 128, dropout: float = 0.1):
        super().__init__()
        self.lookback = lookback
        self.horizon = horizon
        self.m_eff = m_eff

        self.patch_len = 8 if lookback >= 160 else 4
        self.n_patches = lookback // self.patch_len
        d_model = hidden

        self.cat_emb = nn.Embedding(8, 8)
        self.patch_proj = nn.Linear(self.patch_len * 4, d_model)
        self.pos_emb = nn.Parameter(torch.zeros(1, self.n_patches, d_model))
        self.b1 = PatchMixerBlock(self.n_patches, d_model, dropout)
        self.b2 = PatchMixerBlock(self.n_patches, d_model, dropout)
        self.b3 = PatchMixerBlock(self.n_patches, d_model, dropout)

        slag_idxs = []
        if m_eff > 1 and lookback >= m_eff:
            for k in (1, 2):
                for s in range(horizon):
                    idx = lookback + s - k * m_eff
                    slag_idxs.append(max(0, min(lookback - 1, idx)))
        self.has_slag = len(slag_idxs) > 0
        if self.has_slag:
            self.register_buffer("slag_idx", torch.tensor(slag_idxs, dtype=torch.long))

        dec_in = d_model * 3 + 15 + len(slag_idxs)
        self.dec = nn.Sequential(
            nn.LayerNorm(dec_in),
            nn.Linear(dec_in, d_model * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 2, horizon),
        )

    def forward(self, x_log_seq: torch.Tensor, valid_mask: torch.Tensor, stats: torch.Tensor, cat_id: torch.Tensor):
        B, W = x_log_seq.shape
        y_seq = torch.exp(x_log_seq)
        k_sc = min(self.m_eff if self.m_eff > 1 else 4, W)
        scale = torch.clamp(y_seq[:, -k_sc:].mean(dim=1, keepdim=True), min=1e-6)
        r = torch.clamp(y_seq / scale - 1.0, min=-5.0, max=10.0)

        d1 = F.pad(r[:, 1:] - r[:, :-1], (1, 0))
        if self.m_eff > 1 and W > self.m_eff:
            dm = F.pad(r[:, self.m_eff :] - r[:, : -self.m_eff], (self.m_eff, 0))
        else:
            dm = torch.zeros_like(r)

        # (B, W, 4) -> (B, P, patch_len * 4)
        feats_seq = torch.stack([r, d1, dm, valid_mask], dim=-1).reshape(B, self.n_patches, self.patch_len * 4)
        z = self.patch_proj(feats_seq) + self.pos_emb
        z = self.b3(self.b2(self.b1(z)))

        z_last = z[:, -1, :]
        z_prev = z[:, -2, :] if self.n_patches >= 2 else z_last
        z_mean = z.mean(dim=1)

        feats = [z_last, z_prev, z_mean, self.cat_emb(cat_id), stats]
        if self.has_slag:
            feats.append(r[:, self.slag_idx])

        delta = self.dec(torch.cat(feats, dim=-1))
        pred_ratio = F.softplus((1.0 + r[:, -1:] * 0.6 + delta) * 2.0) / 2.0 + 1e-4
        return pred_ratio * scale


@nb.njit(cache=True)
def compute_one_window_features(y: np.ndarray, t0: int, W: int, m_eff: int, m_meta: int):
    x_log = np.empty(W, dtype=np.float32)
    mask = np.zeros(W, dtype=np.float32)

    y0 = max(1e-6, y[0])
    ly0 = math.log(y0)
    ly_last = math.log(max(1e-6, y[t0 - 1]))

    if t0 >= W:
        start = t0 - W
        for j in range(W):
            x_log[j] = math.log(max(1e-6, y[start + j]))
            mask[j] = 1.0
        v_start = 0
    else:
        pad = W - t0
        for j in range(pad):
            x_log[j] = ly0
            mask[j] = 0.0
        for j in range(t0):
            x_log[pad + j] = math.log(max(1e-6, y[j]))
            mask[pad + j] = 1.0
        v_start = pad

    v_len = W - v_start
    if v_len >= 2:
        t_bar = 0.5 * (v_len - 1.0)
        y_bar = 0.0
        for j in range(v_start, W):
            y_bar += x_log[j]
        y_bar /= v_len
        num = 0.0
        den = 0.0
        for j in range(v_start, W):
            dt = (j - v_start) - t_bar
            num += dt * (x_log[j] - y_bar)
            den += dt * dt
        med_slope = num / den if den > 0.0 else 0.0
    else:
        med_slope = 0.0

    k_sh = min(max(1, v_len - 1), max(3, m_eff if m_eff <= 24 else 24))
    short_slope = (x_log[W - 1] - x_log[W - 1 - k_sh]) / float(k_sh) if k_sh >= 1 else 0.0
    long_slope = (ly_last - ly0) / max(1.0, float(t0 - 1))

    abs_d = 0.0
    min_v = x_log[v_start]
    max_v = x_log[v_start]
    for j in range(v_start, W):
        vj = x_log[j]
        if vj < min_v:
            min_v = vj
        if vj > max_v:
            max_v = vj
        if j > v_start:
            abs_d += abs(vj - x_log[j - 1])
    mad_d = abs_d / max(1, v_len - 1)

    stats = np.empty(7, dtype=np.float32)
    stats[0] = math.log(float(max(2, t0))) / 8.0
    stats[1] = max(-1.0, min(1.0, long_slope * 10.0))
    stats[2] = max(-1.0, min(1.0, med_slope * 10.0))
    stats[3] = max(-1.0, min(1.0, short_slope * 10.0))
    stats[4] = min(2.0, mad_d * 5.0)
    stats[5] = min(5.0, x_log[W - 1] - min_v)
    stats[6] = min(5.0, max_v - x_log[W - 1])

    denom = 0.0
    if t0 > m_meta:
        s_abs = 0.0
        for t in range(m_meta, t0):
            s_abs += abs(y[t] - y[t - m_meta])
        denom = s_abs / float(t0 - m_meta)
    if denom <= 1e-8:
        denom = max(1e-4, abs(y[t0 - 1]) * 0.05)

    return x_log, mask, stats, float(denom)


@nb.njit(parallel=True, cache=True)
def build_inference_tensors_numba(y_flat, offsets, indices, cat_ids, W, m_eff, m_meta):
    n = len(indices)
    X_log = np.empty((n, W), dtype=np.float32)
    Mask = np.empty((n, W), dtype=np.float32)
    Stats = np.empty((n, 7), dtype=np.float32)
    Cats = np.empty(n, dtype=np.int64)
    for idx_i in nb.prange(n):
        s_i = indices[idx_i]
        y = y_flat[offsets[s_i] : offsets[s_i + 1]]
        xl, mk, st, _ = compute_one_window_features(y, len(y), W, m_eff, m_meta)
        X_log[idx_i] = xl
        Mask[idx_i] = mk
        Stats[idx_i] = st
        Cats[idx_i] = cat_ids[s_i]
    return X_log, Mask, Stats, Cats


@nb.njit(parallel=True, cache=True)
def build_training_windows_numba(y_flat, offsets, series_indices, t0_list, cat_ids, W, H, m_eff, m_meta):
    n_win = len(series_indices)
    X_log = np.empty((n_win, W), dtype=np.float32)
    Mask = np.empty((n_win, W), dtype=np.float32)
    Stats = np.empty((n_win, 7), dtype=np.float32)
    Cats = np.empty(n_win, dtype=np.int64)
    Y_tgt = np.empty((n_win, H), dtype=np.float32)
    Denoms = np.empty(n_win, dtype=np.float32)
    for w_i in nb.prange(n_win):
        s_i = series_indices[w_i]
        t0 = t0_list[w_i]
        y = y_flat[offsets[s_i] : offsets[s_i + 1]]
        xl, mk, st, den = compute_one_window_features(y, t0, W, m_eff, m_meta)
        X_log[w_i] = xl
        Mask[w_i] = mk
        Stats[w_i] = st
        Cats[w_i] = cat_ids[s_i]
        Denoms[w_i] = den
        for h_s in range(H):
            Y_tgt[w_i, h_s] = y[t0 + h_s]
    return X_log, Mask, Stats, Cats, Y_tgt, Denoms
