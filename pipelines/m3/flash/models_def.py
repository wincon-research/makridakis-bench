import torch
import torch.nn as nn
import numpy as np

class TSNetM(nn.Module):
    def __init__(self, in_features=36, horizon=18, num_cats=6, d_model=128):
        super().__init__()
        self.cat_emb = nn.Embedding(num_cats, 16)
        self.in_proj = nn.Linear(in_features + 16 + 2, d_model)
        self.block1 = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
        )
        self.block2 = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
        )
        self.out_proj = nn.Linear(d_model, horizon)

    def forward(self, x, cat, meta):
        c = self.cat_emb(cat)
        h = torch.cat([x, c, meta], dim=-1)
        h = nn.functional.gelu(self.in_proj(h))
        h = h + self.block1(h)
        h = h + self.block2(h)
        out = self.out_proj(h)
        return nn.functional.relu(out)

class TSNetQ(nn.Module):
    def __init__(self, in_features=16, horizon=8, num_cats=6, d_model=64):
        super().__init__()
        self.cat_emb = nn.Embedding(num_cats, 8)
        self.in_proj = nn.Linear(in_features + 8 + 2, d_model)
        self.block1 = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
        )
        self.out_proj = nn.Linear(d_model, horizon)

    def forward(self, x, cat, meta):
        c = self.cat_emb(cat)
        h = torch.cat([x, c, meta], dim=-1)
        h = nn.functional.gelu(self.in_proj(h))
        h = h + self.block1(h)
        out = self.out_proj(h)
        return nn.functional.relu(out)

def smape_loss(y_pred, y_true):
    denom = torch.abs(y_true) + torch.abs(y_pred) + 1e-6
    diff = 200.0 * torch.abs(y_true - y_pred)
    return torch.mean(diff / denom)
