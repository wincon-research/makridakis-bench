import torch
import torch.nn as nn
import torch.nn.functional as F


def exact_rps_loss(probs, y_true, valid_mask):
    F_pred = torch.cumsum(probs, dim=-1)
    Y_true = torch.cumsum(y_true, dim=-1)
    rps_asset = ((F_pred - Y_true) ** 2).mean(dim=-1)
    mask = valid_mask.float()
    return (rps_asset * mask).sum() / mask.sum().clamp_min(1.0)


def sinkhorn_doubly_stochastic(probs, n_iters=4):
    p = probs.clamp_min(1e-6)
    for _ in range(n_iters):
        p = p / p.sum(dim=-1, keepdim=True).clamp_min(1e-8)
        col_mean = p.mean(dim=-2, keepdim=True).clamp_min(1e-8)
        p = p * (0.2 / col_mean)
    p = p / p.sum(dim=-1, keepdim=True).clamp_min(1e-8)
    return p


class CrossSectionalTransformer(nn.Module):
    def __init__(self, in_dim, d_model=64, nhead=4, num_layers=2, dropout=0.25, residual_scale=0.35):
        super().__init__()
        self.residual_scale = residual_scale
        self.in_proj = nn.Sequential(
            nn.Linear(in_dim, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=d_model * 2,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=num_layers)
        self.head_logits = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, 5),
        )
        nn.init.zeros_(self.head_logits[-1].weight)
        nn.init.zeros_(self.head_logits[-1].bias)
        self.head_vol = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, 1),
        )

    def forward(self, x, p_prior):
        h = self.in_proj(x)
        h = self.encoder(h)
        delta_logits = self.head_logits(h) * self.residual_scale
        base_logits = torch.log(p_prior.clamp_min(1e-5))
        probs = F.softmax(base_logits + delta_logits, dim=-1)
        vol_pred = self.head_vol(h).squeeze(-1)
        return probs, vol_pred


class TemporalCrossNet(nn.Module):
    def __init__(self, seq_channels=5, stat_dim=53, d_model=64, dropout=0.25):
        super().__init__()
        self.conv3 = nn.Conv1d(seq_channels, 24, kernel_size=3, padding=1)
        self.conv7 = nn.Conv1d(seq_channels, 24, kernel_size=7, padding=3)
        self.conv15 = nn.Conv1d(seq_channels, 16, kernel_size=15, padding=7)
        self.seq_norm = nn.LayerNorm(64)
        self.stat_proj = nn.Sequential(
            nn.Linear(stat_dim, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.fuse = nn.Sequential(
            nn.Linear(64 * 2 + d_model, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=4,
            dim_feedforward=d_model * 2,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.cross_attn = nn.TransformerEncoder(enc_layer, num_layers=2)
        self.head_sym = nn.Linear(d_model, 3)
        self.head_asym = nn.Linear(d_model, 5)
        nn.init.zeros_(self.head_asym.weight)
        nn.init.zeros_(self.head_asym.bias)
        self.head_vol = nn.Linear(d_model, 1)

    def forward(self, seq, x_stat):
        B, N, T, C = seq.shape
        s = seq.reshape(B * N, T, C).transpose(1, 2)
        h = torch.cat([F.gelu(self.conv3(s)), F.gelu(self.conv7(s)), F.gelu(self.conv15(s))], dim=1)
        h_mean = h.mean(dim=-1)
        h_std = h.std(dim=-1)
        h_seq = torch.cat([self.seq_norm(h_mean), self.seq_norm(h_std)], dim=-1).reshape(B, N, 128)
        h_stat = self.stat_proj(x_stat)
        z = self.fuse(torch.cat([h_seq, h_stat], dim=-1))
        z = self.cross_attn(z)
        sym3 = self.head_sym(z)
        sym5 = torch.stack([sym3[..., 0], sym3[..., 1], sym3[..., 2], sym3[..., 1], sym3[..., 0]], dim=-1)
        asym5 = self.head_asym(z) * 0.25
        probs = F.softmax(sym5 + asym5, dim=-1)
        probs = sinkhorn_doubly_stochastic(probs, n_iters=4)
        vol_pred = self.head_vol(z).squeeze(-1)
        return probs, vol_pred


class CorrGraphBlock(nn.Module):
    def __init__(self, d_model=64, nhead=4, dropout=0.25):
        super().__init__()
        self.nhead = nhead
        self.dh = d_model // nhead
        self.norm1 = nn.LayerNorm(d_model)
        self.qkv = nn.Linear(d_model, d_model * 3)
        self.proj = nn.Linear(d_model, d_model)
        self.drop = nn.Dropout(dropout)
        self.corr_alpha = nn.Parameter(torch.linspace(-1.0, 2.0, nhead).view(1, nhead, 1, 1))
        self.corr_beta = nn.Parameter(torch.zeros(1, nhead, 1, 1))
        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_model * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 2, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, x, corr):
        B, N, D = x.shape
        h = self.norm1(x)
        qkv = self.qkv(h).reshape(B, N, 3, self.nhead, self.dh).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        attn = (q @ k.transpose(-2, -1)) / (self.dh ** 0.5)
        c = corr.unsqueeze(1)
        attn = attn + self.corr_alpha * c + self.corr_beta * c.abs()
        attn = self.drop(F.softmax(attn, dim=-1))
        out = (attn @ v).transpose(1, 2).reshape(B, N, D)
        x = x + self.drop(self.proj(out))
        x = x + self.ffn(self.norm2(x))
        return x


class CorrGraphAttentionNet(nn.Module):
    def __init__(self, in_dim, d_model=64, nhead=4, num_layers=2, dropout=0.25, residual_scale=0.30):
        super().__init__()
        self.residual_scale = residual_scale
        self.in_proj = nn.Sequential(
            nn.Linear(in_dim, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.blocks = nn.ModuleList([CorrGraphBlock(d_model, nhead, dropout) for _ in range(num_layers)])
        self.norm_out = nn.LayerNorm(d_model)
        self.head_sym = nn.Linear(d_model, 3)
        self.head_asym = nn.Linear(d_model, 5)
        nn.init.zeros_(self.head_sym.weight)
        nn.init.zeros_(self.head_sym.bias)
        nn.init.zeros_(self.head_asym.weight)
        nn.init.zeros_(self.head_asym.bias)
        self.head_vol = nn.Linear(d_model, 1)

    def forward(self, x, corr, p_prior):
        h = self.in_proj(x)
        for blk in self.blocks:
            h = blk(h, corr)
        h = self.norm_out(h)
        s3 = self.head_sym(h)
        s5 = torch.stack([s3[..., 0], s3[..., 1], s3[..., 2], s3[..., 1], s3[..., 0]], dim=-1)
        a5 = self.head_asym(h) * 0.5
        base = torch.log(p_prior.clamp_min(1e-5))
        probs = F.softmax(base + (s5 + a5) * self.residual_scale, dim=-1)
        probs = sinkhorn_doubly_stochastic(probs, n_iters=4)
        return probs, self.head_vol(h).squeeze(-1)
