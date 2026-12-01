"""Shared feature extractors, PyTorch architectures, and training helpers."""

import math
import random
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

MAX_LEN = 60
NN_HORIZON = 18


def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _lin_slope(arr: np.ndarray) -> float:
    m = len(arr)
    if m < 3:
        return 0.0
    x = np.arange(m, dtype=np.float64) - 0.5 * (m - 1)
    return float(np.dot(x, arr - np.mean(arr)) / (np.dot(x, x) + 1e-12))


def extract_lgb_features(y: np.ndarray, t: int, horizons: np.ndarray, anchor_mode: str = "a12"):
    """Extract scale-invariant log-space tabular features strictly from y[:t]."""
    z = np.log(np.maximum(y[:t], 1e-6))
    n = len(z)
    a12 = float(np.mean(z[max(0, n - 12):n]))
    med12 = float(np.median(z[max(0, n - 12):n]))

    seas_idx = np.zeros(12, dtype=np.float64)
    seas_med = np.zeros(12, dtype=np.float64)
    if n >= 24:
        n_years = n // 12
        tail = z[n - n_years * 12:]
        yr_means = tail.reshape(n_years, 12).mean(axis=1, keepdims=True)
        res = tail.reshape(n_years, 12) - yr_means
        w = np.linspace(0.4, 1.0, n_years)[:, None]
        raw_s = np.sum(res * w, axis=0) / np.sum(w)
        raw_s -= np.mean(raw_s)
        raw_med = np.median(res, axis=0)
        raw_med -= np.mean(raw_med)
        for j in range(12):
            pos = (n - n_years * 12 + j) % 12
            seas_idx[pos] = raw_s[j]
            seas_med[pos] = raw_med[j]
    elif n >= 12:
        raw_s = z[-12:] - np.mean(z[-12:])
        for j in range(12):
            pos = (n - 12 + j) % 12
            seas_idx[pos] = raw_s[j]
            seas_med[pos] = raw_s[j]

    deseas = np.array([z[j] - seas_idx[j % 12] for j in range(n)], dtype=np.float64)
    lvl_fast = deseas[0]
    lvl_slow = deseas[0]
    for v in deseas[1:]:
        lvl_fast = 0.45 * v + 0.55 * lvl_fast
        lvl_slow = 0.25 * v + 0.75 * lvl_slow

    anchor = a12 if anchor_mode == "a12" else float(0.5 * lvl_fast + 0.5 * lvl_slow)

    lags = np.full(24, np.nan, dtype=np.float32)
    for k in range(1, min(25, n + 1)):
        lags[k - 1] = z[n - k] - anchor

    dlags = np.full(12, np.nan, dtype=np.float32)
    for k in range(1, min(13, n + 1)):
        dlags[k - 1] = deseas[n - k] - anchor

    diff_1 = float(z[-1] - z[-2]) if n >= 2 else 0.0
    diff_2 = float(z[-1] - z[-3]) if n >= 3 else 0.0
    diff_12 = float(z[-1] - z[-13]) if n >= 13 else 0.0
    ddiff_1 = float(deseas[-1] - deseas[-2]) if n >= 2 else 0.0

    m3 = float(np.mean(z[max(0, n - 3):n]) - anchor)
    m6 = float(np.mean(z[max(0, n - 6):n]) - anchor)
    m12 = float(a12 - anchor)
    m_prev12 = float(np.mean(z[max(0, n - 24):max(1, n - 12)]) - anchor) if n >= 13 else m12
    m24 = float(np.mean(z[max(0, n - 24):n]) - anchor) if n >= 13 else m12
    m36 = float(np.mean(z[max(0, n - 36):n]) - anchor) if n >= 25 else m24

    std12 = float(np.std(z[max(0, n - 12):n]))
    std24 = float(np.std(z[max(0, n - 24):n]))
    std_d1 = float(np.std(np.diff(z))) if n >= 3 else 0.0
    std_d12 = float(np.std(z[12:] - z[:-12])) if n >= 15 else std12
    iqr24 = float(np.percentile(z[max(0, n - 24):n], 75) - np.percentile(z[max(0, n - 24):n], 25))

    slope12 = _lin_slope(z[max(0, n - 12):n])
    slope24 = _lin_slope(z[max(0, n - 24):n])
    slope_all = _lin_slope(z)
    dslope12 = _lin_slope(deseas[max(0, n - 12):n])
    dslope24 = _lin_slope(deseas[max(0, n - 24):n])

    dz = z - np.mean(z)
    denom = float(np.dot(dz, dz)) + 1e-12
    acf1 = float(np.dot(dz[1:], dz[:-1]) / denom) if n >= 3 else 0.0
    acf2 = float(np.dot(dz[2:], dz[:-2]) / denom) if n >= 4 else 0.0
    acf12 = float(np.dot(dz[12:], dz[:-12]) / denom) if n >= 14 else 0.0

    mod_vals = {m: z[m::12] - anchor for m in range(12)}

    static_part = np.concatenate([
        lags, dlags,
        np.array([
            med12 - anchor, m12, m12 - m_prev12, m3 - m12, m6 - m12,
            diff_1, diff_2, diff_12, ddiff_1,
            m3, m6, m24, m36,
            std12, std24, std_d1, std_d12, iqr24,
            slope12, slope24, slope_all, dslope12, dslope24,
            acf1, acf2, acf12,
            float(lvl_fast - anchor), float(lvl_slow - anchor),
            float(n), float(z[-1] - med12) / (std12 + 1e-4),
            float(deseas[-1] - lvl_fast) / (std12 + 1e-4),
        ], dtype=np.float32)
    ])

    rows = np.empty((len(horizons), len(static_part) + 19), dtype=np.float32)
    for idx_h, h in enumerate(horizons):
        target_t = n + h - 1
        mod = target_t % 12
        mv = mod_vals[mod]
        s_lag1 = float(mv[-1]) if len(mv) >= 1 else np.nan
        s_lag2 = float(mv[-2]) if len(mv) >= 2 else np.nan
        s_lag3 = float(mv[-3]) if len(mv) >= 3 else np.nan
        s_mean = float(np.mean(mv)) if len(mv) >= 1 else np.nan
        s_rec2 = float(np.mean(mv[-2:])) if len(mv) >= 1 else np.nan
        if len(mv) >= 1:
            w_ewm = 0.65 ** np.arange(len(mv) - 1, -1, -1)
            s_ewm = float(np.sum(mv * w_ewm) / np.sum(w_ewm))
        else:
            s_ewm = np.nan
        s_std = float(np.std(mv)) if len(mv) >= 2 else 0.0
        s_yoy = float(s_lag1 - s_lag2) if len(mv) >= 2 else 0.0

        damp_sum = sum(0.90 ** k for k in range(1, h + 1))
        decomp_w = float(lvl_fast - anchor) + dslope12 * damp_sum + float(seas_idx[mod])
        decomp_med = float(lvl_slow - anchor) + dslope24 * damp_sum + float(seas_med[mod])
        lin_proj_24 = slope24 * (h + 5.5)

        dyn = np.array([
            float(h), np.log(float(h)), float((h - 1) % 12), float(h > 12),
            np.sin(2.0 * np.pi * h / 12.0), np.cos(2.0 * np.pi * h / 12.0),
            s_lag1, s_lag2, s_lag3, s_mean, s_rec2, s_ewm, s_std, s_yoy,
            float(seas_idx[mod]), float(seas_med[mod]),
            decomp_w, decomp_med, lin_proj_24 + acf12 * float(seas_idx[mod]),
        ], dtype=np.float32)
        rows[idx_h, :len(static_part)] = static_part
        rows[idx_h, len(static_part):] = dyn
    return rows, anchor


def make_seq_v1(y_hist: np.ndarray):
    """Sequence tensor builder for DecompResNet."""
    z = np.log(np.maximum(y_hist, 1e-6))
    n = len(z)
    mu = float(np.mean(z[max(0, n - 12):n]))
    std = max(float(np.std(z[max(0, n - 24):n])), 1e-3)
    take = min(n, MAX_LEN)
    pad = MAX_LEN - take
    seq = np.zeros((MAX_LEN, 4), dtype=np.float32)
    seq[pad:, 0] = z[n - take:] - mu
    seq[pad:, 1] = 1.0
    pos = np.arange(-MAX_LEN, 0, dtype=np.float32)
    seq[:, 2] = np.sin(2.0 * np.pi * pos / 12.0)
    seq[:, 3] = np.cos(2.0 * np.pi * pos / 12.0)

    seas_12 = np.zeros(12, dtype=np.float32)
    for m in range(12):
        idxs = [j for j in range(n - 12 + m, -1, -12)]
        if idxs:
            vals = z[idxs] - mu
            w = 0.7 ** np.arange(len(vals))
            seas_12[m] = float(np.sum(vals * w) / np.sum(w))
    aux = np.array([
        np.log1p(n) / 5.0,
        std,
        float(z[-1] - mu),
        float(np.mean(z[max(0, n - 3):n]) - mu),
        float(np.mean(z[max(0, n - 24):n]) - mu) if n >= 13 else 0.0,
    ], dtype=np.float32)
    return seq, seas_12, aux, mu


def make_seq_v2(y_hist: np.ndarray):
    """Sequence tensor builder for GRUAttnV2 and TCNAttnNet."""
    z = np.log(np.maximum(y_hist, 1e-6))
    n = len(z)
    a12 = float(np.mean(z[max(0, n - 12):n]))
    seas_idx = np.zeros(12, dtype=np.float64)
    if n >= 24:
        n_years = n // 12
        tail = z[n - n_years * 12:]
        res = tail.reshape(n_years, 12) - tail.reshape(n_years, 12).mean(axis=1, keepdims=True)
        w = np.linspace(0.4, 1.0, n_years)[:, None]
        raw_s = np.sum(res * w, axis=0) / np.sum(w)
        raw_s -= np.mean(raw_s)
        for j in range(12):
            seas_idx[(n - n_years * 12 + j) % 12] = raw_s[j]
    elif n >= 12:
        raw_s = z[-12:] - np.mean(z[-12:])
        for j in range(12):
            seas_idx[(n - 12 + j) % 12] = raw_s[j]
    deseas = np.array([z[j] - seas_idx[j % 12] for j in range(n)], dtype=np.float64)
    lvl = deseas[0]
    for v in deseas[1:]:
        lvl = 0.35 * v + 0.65 * lvl
    mu = float(0.5 * a12 + 0.5 * lvl)

    take = min(n, MAX_LEN)
    pad = MAX_LEN - take
    seq = np.zeros((MAX_LEN, 6), dtype=np.float32)
    seq[pad:, 0] = z[n - take:] - mu
    seq[pad:, 1] = deseas[n - take:] - mu
    seq[pad:, 2] = 1.0
    pos = np.arange(-MAX_LEN, 0, dtype=np.float32)
    seq[:, 3] = np.sin(2.0 * np.pi * pos / 12.0)
    seq[:, 4] = np.cos(2.0 * np.pi * pos / 12.0)
    seq[:, 5] = pos / float(MAX_LEN)

    seas_12 = np.zeros(12, dtype=np.float32)
    for m in range(12):
        idxs = [j for j in range(n - 12 + m, -1, -12)]
        if idxs:
            vals = z[idxs] - mu
            w = 0.65 ** np.arange(len(vals))
            seas_12[m] = float(np.sum(vals * w) / np.sum(w))

    aux = np.array([
        np.log1p(n) / 5.0,
        float(np.std(z[max(0, n - 24):n])),
        float(z[-1] - mu),
        float(deseas[-1] - mu),
        float(a12 - mu),
        float(np.mean(z[max(0, n - 3):n]) - mu),
    ], dtype=np.float32)
    return seq, seas_12, aux, mu


class DecompResNet(nn.Module):
    def __init__(self, hidden=128, dropout=0.2):
        super().__init__()
        self.lin_trend = nn.Linear(MAX_LEN, NN_HORIZON)
        self.lin_seas = nn.Linear(MAX_LEN, NN_HORIZON)
        self.lin_s12 = nn.Linear(12, NN_HORIZON)
        in_dim = MAX_LEN * 2 + 12 + 5
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, NN_HORIZON),
        )

    def forward(self, seq, seas_12, aux, mu):
        x = seq[:, :, 0]
        mask = seq[:, :, 1]
        x_pad = F.pad(x.unsqueeze(1), (11, 0), mode="replicate")
        trend = F.avg_pool1d(x_pad, kernel_size=12, stride=1).squeeze(1) * mask
        rem = (x - trend) * mask
        base = self.lin_trend(trend) + self.lin_seas(rem) + self.lin_s12(seas_12)
        feat = torch.cat([x, mask, seas_12, aux], dim=-1)
        delta = torch.clamp(base + 0.5 * self.net(feat), -6.0, 6.0)
        return torch.exp(mu.unsqueeze(1) + delta)


class GRUAttnV2(nn.Module):
    def __init__(self, d_model=96, dropout=0.25):
        super().__init__()
        self.in_proj = nn.Linear(6, d_model)
        self.gru = nn.GRU(d_model, d_model, num_layers=2, batch_first=True, dropout=dropout)
        self.h_queries = nn.Parameter(torch.randn(1, NN_HORIZON, d_model) * 0.02)
        self.attn = nn.MultiheadAttention(d_model, num_heads=4, dropout=dropout, batch_first=True)
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Sequential(
            nn.Linear(d_model + 12 + 6, d_model),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, 1),
        )
        self.s12_proj = nn.Linear(12, NN_HORIZON)

    def forward(self, seq, seas_12, aux, mu):
        B = seq.size(0)
        pad_mask = seq[:, :, 2] == 0
        h = F.silu(self.in_proj(seq))
        enc, _ = self.gru(h)
        q = self.h_queries.expand(B, -1, -1)
        ctx, _ = self.attn(q, enc, enc, key_padding_mask=pad_mask)
        ctx = self.norm(ctx + q)
        extra = torch.cat([seas_12, aux], dim=-1).unsqueeze(1).expand(-1, NN_HORIZON, -1)
        out = self.head(torch.cat([ctx, extra], dim=-1)).squeeze(-1)
        delta = torch.clamp(out + self.s12_proj(seas_12), -6.0, 6.0)
        return torch.exp(mu.unsqueeze(1) + delta)


class TCNAttnNet(nn.Module):
    def __init__(self, d_model=96, dropout=0.25):
        super().__init__()
        self.in_proj = nn.Conv1d(6, d_model, kernel_size=1)
        self.conv1 = nn.Conv1d(d_model, d_model, kernel_size=3, padding=2, dilation=1)
        self.conv2 = nn.Conv1d(d_model, d_model, kernel_size=3, padding=4, dilation=2)
        self.conv3 = nn.Conv1d(d_model, d_model, kernel_size=3, padding=8, dilation=4)
        self.norm1 = nn.GroupNorm(8, d_model)
        self.norm2 = nn.GroupNorm(8, d_model)
        self.norm3 = nn.GroupNorm(8, d_model)
        self.drop = nn.Dropout(dropout)
        self.h_queries = nn.Parameter(torch.randn(1, NN_HORIZON, d_model) * 0.02)
        self.attn = nn.MultiheadAttention(d_model, num_heads=4, dropout=dropout, batch_first=True)
        self.norm_q = nn.LayerNorm(d_model)
        self.head = nn.Sequential(
            nn.Linear(d_model + 12 + 6, d_model),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, 1),
        )
        self.s12_proj = nn.Linear(12, NN_HORIZON)

    def forward(self, seq, seas_12, aux, mu):
        B = seq.size(0)
        pad_mask = seq[:, :, 2] == 0
        x = seq.transpose(1, 2)
        h = F.silu(self.in_proj(x))
        h = h + self.drop(F.silu(self.norm1(self.conv1(h)[:, :, :MAX_LEN])))
        h = h + self.drop(F.silu(self.norm2(self.conv2(h)[:, :, :MAX_LEN])))
        h = h + self.drop(F.silu(self.norm3(self.conv3(h)[:, :, :MAX_LEN])))
        enc = h.transpose(1, 2)
        q = self.h_queries.expand(B, -1, -1)
        ctx, _ = self.attn(q, enc, enc, key_padding_mask=pad_mask)
        ctx = self.norm_q(ctx + q)
        extra = torch.cat([seas_12, aux], dim=-1).unsqueeze(1).expand(-1, NN_HORIZON, -1)
        out = self.head(torch.cat([ctx, extra], dim=-1)).squeeze(-1)
        delta = torch.clamp(out + self.s12_proj(seas_12), -6.0, 6.0)
        return torch.exp(mu.unsqueeze(1) + delta)
