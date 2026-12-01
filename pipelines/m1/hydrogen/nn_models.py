"""PyTorch neural forecaster architectures for clean-room inference."""

import torch
import torch.nn as nn
from feature_lib import MAX_H


class TCNResNet(nn.Module):
    """Dilated 1D ConvNet + Residual MLP + Seasonal & Trend Basis."""

    def __init__(self, snum_dim: int = 30, hidden: int = 256, dropout: float = 0.25):
        super().__init__()
        self.freq_emb = nn.Embedding(4, 16)
        self.cat_emb = nn.Embedding(10, 16)
        self.conv1 = nn.Sequential(nn.Conv1d(5, 48, kernel_size=3, padding=1), nn.GELU())
        self.conv2 = nn.Sequential(nn.Conv1d(48, 48, kernel_size=3, dilation=2, padding=2), nn.GELU())
        self.conv3 = nn.Sequential(nn.Conv1d(48, 48, kernel_size=3, dilation=4, padding=4), nn.GELU())
        self.conv_proj = nn.Linear(48 * 3, 128)

        in_dim = 128 + MAX_H * 2 + snum_dim + 16 + 16
        self.in_norm = nn.LayerNorm(in_dim)
        self.fc1 = nn.Linear(in_dim, hidden)
        self.blk1 = nn.Sequential(nn.LayerNorm(hidden), nn.GELU(), nn.Dropout(dropout), nn.Linear(hidden, hidden))
        self.blk2 = nn.Sequential(nn.LayerNorm(hidden), nn.GELU(), nn.Dropout(dropout), nn.Linear(hidden, hidden))
        self.out_norm = nn.LayerNorm(hidden)
        self.head = nn.Linear(hidden, MAX_H)
        self.gate_sp = nn.Linear(hidden, MAX_H)
        self.gate_spm = nn.Linear(hidden, MAX_H)
        steps = torch.arange(1, MAX_H + 1, dtype=torch.float32) / float(MAX_H)
        basis = torch.stack([torch.ones_like(steps), steps, 1.0 - torch.exp(-3.0 * steps)], dim=0)
        self.register_buffer("basis", basis)
        self.trend_head = nn.Linear(hidden, 3)

    def forward(self, seq, sp, spm, sn, fid, cid):
        x = seq.transpose(1, 2)
        c1 = self.conv1(x)
        c2 = c1 + self.conv2(c1)
        c3 = c2 + self.conv3(c2)
        mask = seq[:, :, 1:2]
        c3_t = c3.transpose(1, 2)
        c_last = c3_t[:, -1, :]
        c_mean = (c3_t * mask).sum(dim=1) / torch.clamp(mask.sum(dim=1), min=1.0)
        c_max = c3_t.masked_fill(mask < 0.5, -1e9).max(dim=1).values
        c_feat = torch.relu(self.conv_proj(torch.cat([c_last, c_mean, c_max], dim=-1)))

        feat = torch.cat([c_feat, sp, spm, sn, self.freq_emb(fid), self.cat_emb(cid)], dim=-1)
        h = self.fc1(self.in_norm(feat))
        h = h + self.blk1(h)
        h = h + self.blk2(h)
        h = self.out_norm(h)
        trend = self.trend_head(h) @ self.basis
        g1 = torch.sigmoid(self.gate_sp(h))
        g2 = torch.sigmoid(self.gate_spm(h))
        return trend + 0.5 * (g1 * sp + g2 * spm) + self.head(h)


class MultiScaleNHiTS(nn.Module):
    """N-HiTS-inspired Multi-Rate AvgPool + Residual MLP + Seasonal Basis."""

    def __init__(self, snum_dim: int = 30, hidden: int = 256, dropout: float = 0.25):
        super().__init__()
        self.freq_emb = nn.Embedding(4, 16)
        self.cat_emb = nn.Embedding(10, 16)
        self.pool2 = nn.AvgPool1d(2, stride=2)
        self.pool4 = nn.AvgPool1d(4, stride=4)
        self.pool12 = nn.AvgPool1d(12, stride=12)
        in_dim = 176 + 12 * 5 + MAX_H * 2 + snum_dim + 32
        self.in_norm = nn.LayerNorm(in_dim)
        self.fc1 = nn.Linear(in_dim, hidden)
        self.blk1 = nn.Sequential(nn.LayerNorm(hidden), nn.GELU(), nn.Dropout(dropout), nn.Linear(hidden, hidden))
        self.blk2 = nn.Sequential(nn.LayerNorm(hidden), nn.GELU(), nn.Dropout(dropout), nn.Linear(hidden, hidden))
        self.blk3 = nn.Sequential(nn.LayerNorm(hidden), nn.GELU(), nn.Dropout(dropout), nn.Linear(hidden, hidden))
        self.out_norm = nn.LayerNorm(hidden)
        self.head = nn.Linear(hidden, MAX_H)
        self.gate_sp = nn.Linear(hidden, MAX_H)
        self.gate_spm = nn.Linear(hidden, MAX_H)
        steps = torch.arange(1, MAX_H + 1, dtype=torch.float32) / float(MAX_H)
        basis = torch.stack([torch.ones_like(steps), steps, 1.0 - torch.exp(-3.0 * steps)], dim=0)
        self.register_buffer("basis", basis)
        self.trend_head = nn.Linear(hidden, 3)

    def forward(self, seq, sp, spm, sn, fid, cid):
        b = seq.shape[0]
        v = seq[:, :, [0, 4]].transpose(1, 2)
        p1 = v.reshape(b, -1)
        p2 = self.pool2(v).reshape(b, -1)
        p4 = self.pool4(v).reshape(b, -1)
        p12 = self.pool12(v).reshape(b, -1)
        recent = seq[:, -12:, :].reshape(b, -1)
        feat = torch.cat([p1, p2, p4, p12, recent, sp, spm, sn, self.freq_emb(fid), self.cat_emb(cid)], dim=-1)
        h = self.fc1(self.in_norm(feat))
        h = h + self.blk1(h)
        h = h + self.blk2(h)
        h = h + self.blk3(h)
        h = self.out_norm(h)
        trend = self.trend_head(h) @ self.basis
        return trend + 0.5 * (torch.sigmoid(self.gate_sp(h)) * sp + torch.sigmoid(self.gate_spm(h)) * spm) + self.head(h)
