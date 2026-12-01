"""Fast GPU Hierarchy-Aware Tabular+Sequence Neural Forecaster (no GRU bottleneck)."""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from features import DIRECT_FEATURE_NAMES, CAT_FEATURES, build_direct_matrix_for_origin


CAT_IDX = [DIRECT_FEATURE_NAMES.index(c) for c in CAT_FEATURES]
NUM_IDX = [i for i in range(len(DIRECT_FEATURE_NAMES)) if i not in CAT_IDX]


class FastHierarchyNet(nn.Module):
    """Multi-scale 1D-Conv sequence encoder + tabular+embedding residual decoder."""

    def __init__(
        self,
        num_dim: int = len(NUM_IDX),
        seq_dim: int = 5,
        hidden_dim: int = 160,
    ):
        super().__init__()
        # Embeddings for CAT_FEATURES: wday, ev1_code, et1_code, dept_id, cat_id, store_id, state_id, store_dept
        self.embs = nn.ModuleList([
            nn.Embedding(10, 4),   # wday
            nn.Embedding(35, 8),   # ev1_code
            nn.Embedding(8, 3),    # et1_code
            nn.Embedding(10, 4),   # dept_id
            nn.Embedding(6, 3),    # cat_id
            nn.Embedding(16, 5),   # store_id
            nn.Embedding(6, 3),    # state_id
            nn.Embedding(80, 8),   # store_dept
        ])
        emb_dim = 4 + 8 + 3 + 4 + 3 + 5 + 3 + 8  # 38

        self.seq_conv = nn.Sequential(
            nn.Conv1d(seq_dim, 48, kernel_size=7, padding=3),
            nn.GELU(),
            nn.Conv1d(48, 48, kernel_size=5, padding=4, dilation=2),
            nn.GELU(),
        )
        self.seq_proj = nn.Sequential(
            nn.Linear(48 * 4, 64),
            nn.LayerNorm(64),
            nn.GELU(),
        )

        self.num_norm = nn.LayerNorm(num_dim)
        in_dim = num_dim + emb_dim + 64
        self.fc1 = nn.Linear(in_dim, hidden_dim)
        self.ln1 = nn.LayerNorm(hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.ln2 = nn.LayerNorm(hidden_dim)
        self.h_conv = nn.Conv1d(hidden_dim, hidden_dim, kernel_size=5, padding=2)
        self.drop = nn.Dropout(0.1)

        self.head_mult = nn.Linear(hidden_dim, 1)
        self.head_add = nn.Linear(hidden_dim, 1)
        nn.init.zeros_(self.head_mult.weight)
        nn.init.constant_(self.head_mult.bias, 0.541)
        nn.init.zeros_(self.head_add.weight)
        nn.init.constant_(self.head_add.bias, -4.5)

    def forward(self, x_seq, x_num, x_cat, anchor):
        """
        x_seq: (B, L, 5)
        x_num: (B, H, num_dim)
        x_cat: (B, H, 8)
        anchor: (B, H)
        """
        B, H, _ = x_num.shape
        sc = self.seq_conv(x_seq.transpose(1, 2))  # (B, 48, L)
        s_feat = torch.cat([
            sc[:, :, -1],
            sc[:, :, -7:].mean(dim=2),
            sc[:, :, -28:].mean(dim=2),
            sc.mean(dim=2),
        ], dim=1)
        s_ctx = self.seq_proj(s_feat).unsqueeze(1).expand(B, H, -1)

        embs = torch.cat([emb(x_cat[:, :, i].clamp(0, emb.num_embeddings - 1)) for i, emb in enumerate(self.embs)], dim=-1)
        x_n = self.num_norm(x_num)
        h = torch.cat([x_n, embs, s_ctx], dim=-1)
        h = F.gelu(self.ln1(self.fc1(h)))
        h = h + self.drop(F.gelu(self.ln2(self.fc2(h))))
        h = h + F.gelu(self.h_conv(h.transpose(1, 2)).transpose(1, 2))

        mult = F.softplus(self.head_mult(h).squeeze(-1))
        add = F.softplus(self.head_add(h).squeeze(-1))
        return mult * anchor + add


def build_fast_nn_inputs(
    y: np.ndarray,
    price_mat: np.ndarray,
    cal_df,
    meta_codes: dict,
    orig_feats: dict,
    t0: int,
    horizon: int = 28,
    seq_len: int = 56,
):
    """Build (x_seq, x_num, x_cat, anchor) for FastHierarchyNet at origin t0."""
    n_s = y.shape[0]
    steps = np.arange(1, horizon + 1, dtype=np.int32)
    X_dir = build_direct_matrix_for_origin(y, price_mat, cal_df, meta_codes, t0, steps, orig_feats=orig_feats)
    # Reshape: build_direct_matrix_for_origin stacks step (outer) x series (inner)
    X_3d = X_dir.reshape(horizon, n_s, len(DIRECT_FEATURE_NAMES)).transpose(1, 0, 2)  # (n_s, H, F)

    x_num_raw = X_3d[:, :, NUM_IDX]
    # Signed log1p compression for heavy-tailed count/price/scale features
    x_num = (np.sign(x_num_raw) * np.log1p(np.abs(x_num_raw))).astype(np.float32)
    x_cat = X_3d[:, :, CAT_IDX].astype(np.int64)

    # Sequence features over last seq_len days
    t_s = max(0, t0 - seq_len)
    act = t0 - t_s
    y_h = np.zeros((n_s, seq_len), dtype=np.float32)
    y_h[:, seq_len - act:] = y[:, t_s:t0]
    p_h = np.full((n_s, seq_len), np.nan, dtype=np.float32)
    p_h[:, seq_len - act:] = price_mat[:, t_s:t0]
    p_rel = np.where(np.isnan(p_h), 0.0, p_h / np.maximum(orig_feats["p_mean"][:, None], 0.01))

    state_codes = meta_codes["state_id"]
    snap_cols = np.column_stack([
        cal_df["snap_CA"].values, cal_df["snap_TX"].values, cal_df["snap_WI"].values,
    ]).astype(np.float32)
    snap_h = np.zeros((n_s, seq_len), dtype=np.float32)
    snap_h[:, seq_len - act:] = snap_cols[t_s:t0, state_codes].T
    ev_h = np.zeros((n_s, seq_len), dtype=np.float32)
    ev_h[:, seq_len - act:] = cal_df["has_ev"].values[t_s:t0][None, :]

    m28 = orig_feats["m28"][:, None]
    x_seq = np.stack([
        np.log1p(y_h),
        np.clip(y_h / (m28 + 0.5), 0.0, 10.0),
        p_rel,
        snap_h,
        ev_h,
    ], axis=-1).astype(np.float32)

    # Anchor: 0.7 * dow_m56 + 0.3 * m28 (indices 51 and 35 in DIRECT_FEATURE_NAMES)
    idx_dow56 = DIRECT_FEATURE_NAMES.index("dow_m56")
    idx_m28 = DIRECT_FEATURE_NAMES.index("m28")
    anchor = np.maximum(0.7 * X_3d[:, :, idx_dow56] + 0.3 * X_3d[:, :, idx_m28], 1e-3).astype(np.float32)

    return x_seq, x_num, x_cat, anchor
