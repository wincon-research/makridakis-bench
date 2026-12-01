import gc
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from features import FEATURE_NAMES, build_origin_features
from nn_seq_model import scipy_csr_to_torch_sparse, precompute_wrmsse_loss_params

STAT_PRIOR_IDX = FEATURE_NAMES.index('stat_prior')
M28_IDX = FEATURE_NAMES.index('mean_28')
M56_IDX = FEATURE_NAMES.index('mean_56')


def transform_features_np(X):
    return (np.sign(X) * np.log1p(np.abs(X))).astype(np.float32)


class GatedResMLPBlock(nn.Module):
    def __init__(self, d_model, dropout=0.12):
        super().__init__()
        self.norm = nn.LayerNorm(d_model)
        self.fc1 = nn.Linear(d_model, d_model * 2)
        self.fc2 = nn.Linear(d_model, d_model)
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        h = self.norm(x)
        u, v = self.fc1(h).chunk(2, dim=-1)
        h = F.silu(u) * v
        h = self.drop(h)
        return x + self.fc2(h)


class HorizonConvBlock(nn.Module):
    def __init__(self, d_model, kernel_size=3, dilation=1, dropout=0.10):
        super().__init__()
        pad = (kernel_size - 1) * dilation // 2
        self.norm = nn.LayerNorm(d_model)
        self.conv = nn.Conv1d(d_model, d_model, kernel_size, padding=pad, dilation=dilation)
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        h = self.norm(x).transpose(1, 2)
        h = F.silu(self.conv(h)).transpose(1, 2)
        return x + self.drop(h)


class M5TabHorizonNet(nn.Module):
    """
    SwiGLU Tabular ResNet + Multi-Scale Horizon 1D-Conv Net trained end-to-end with Exact 12-Level WRMSSE.
    """
    def __init__(self, n_features=len(FEATURE_NAMES), d_model=96, dropout=0.12):
        super().__init__()
        self.in_proj = nn.Sequential(
            nn.Linear(n_features, d_model),
            nn.LayerNorm(d_model),
            nn.SiLU(),
        )
        self.block1 = GatedResMLPBlock(d_model, dropout=dropout)
        self.hconv1 = HorizonConvBlock(d_model, kernel_size=3, dilation=1, dropout=dropout)
        self.block2 = GatedResMLPBlock(d_model, dropout=dropout)
        self.hconv2 = HorizonConvBlock(d_model, kernel_size=3, dilation=2, dropout=dropout)
        self.out_norm = nn.LayerNorm(d_model)
        self.head_mult = nn.Linear(d_model, 1)
        self.head_add = nn.Linear(d_model, 1)
        nn.init.zeros_(self.head_mult.weight)
        nn.init.zeros_(self.head_mult.bias)
        nn.init.zeros_(self.head_add.weight)
        nn.init.constant_(self.head_add.bias, -4.0)

    def forward(self, x, anchor):
        h = self.in_proj(x)
        h = self.block1(h)
        h = self.hconv1(h)
        h = self.block2(h)
        h = self.hconv2(h)
        h = self.out_norm(h)
        log_m = torch.clamp(self.head_mult(h).squeeze(-1), -2.5, 2.5)
        add = F.softplus(self.head_add(h).squeeze(-1)) * 0.20
        return anchor * torch.exp(log_m) + add


def extract_anchor_from_X(X_nhf):
    sp = X_nhf[:, :, STAT_PRIOR_IDX]
    m28 = X_nhf[:, :, M28_IDX]
    m56 = X_nhf[:, :, M56_IDX]
    return np.maximum(sp, np.maximum(0.02, 0.05 * (m28 + m56))).astype(np.float32)


def train_nn_tab_model(
    Y, P, snap_all, cal_arr, hier, S_csr, slices, T_cut, H=28,
    n_epochs=18, lr=2.2e-3, d_model=96, grad_accum=4, tweedie_w=0.04, seed=42, eval_fn=None, save_path=None, offsets_override=None
):
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = torch.device('cuda')
    S_gpu = scipy_csr_to_torch_sparse(S_csr, device)
    N = Y.shape[0]
    n_feat = len(FEATURE_NAMES)

    # 20 diverse origins: recent dense + every 28d/56d + same-season 1yr & 2yr ago!
    offsets = offsets_override if offsets_override is not None else [28, 56, 84, 140, 224, 336, 350, 364, 378, 448, 560, 728]
    offsets = [o for o in offsets if T_cut - o >= 400]

    t_prep = time.time()
    # First compute robust feature mean/std from 3 representative origins (low RAM!)
    stat_samples = []
    for off in [offsets[0], offsets[len(offsets)//2], offsets[-1]]:
        t0 = T_cut - off
        Xr = build_origin_features(Y, P, snap_all, cal_arr, hier, t0=t0, H=H).reshape(N, H, n_feat)
        stat_samples.append(transform_features_np(Xr[::8]).reshape(-1, n_feat))
        del Xr
    s_cat = np.concatenate(stat_samples, axis=0)
    feat_mean = s_cat.mean(axis=0).astype(np.float32)
    feat_std = np.maximum(s_cat.std(axis=0), 1e-3).astype(np.float32)
    del stat_samples, s_cat
    gc.collect()

    # Stream origins directly to fp16 (~3.0 GiB total RAM for 20 origins!)
    dataset = []
    cached_w = None
    for idx, off in enumerate(offsets):
        t0 = T_cut - off
        Xr = build_origin_features(Y, P, snap_all, cal_arr, hier, t0=t0, H=H).reshape(N, H, n_feat)
        anc = extract_anchor_from_X(Xr)
        xn = ((transform_features_np(Xr) - feat_mean) / feat_std).astype(np.float16)
        del Xr
        yt = Y[:, t0:t0 + H].astype(np.float32)
        if idx % 3 == 0 or idx == len(offsets) - 1:
            cached_w, _ = precompute_wrmsse_loss_params(Y, P, S_csr, slices, t0)
        age = off - 28
        mod364 = min(abs(age - 364), abs(age - 728))
        orig_w = float(np.exp(-0.0008 * age)) + (0.35 if mod364 <= 28 else 0.0)
        dataset.append((xn, anc, yt, (cached_w * orig_w).astype(np.float32)))

    # Eval/test origin
    X_va_r = build_origin_features(Y, P, snap_all, cal_arr, hier, t0=T_cut, H=H).reshape(N, H, n_feat)
    anc_va = extract_anchor_from_X(X_va_r)
    X_va = ((transform_features_np(X_va_r) - feat_mean) / feat_std).astype(np.float16)
    del X_va_r
    gc.collect()
    print(f'  Prepared {len(dataset)} origins in {time.time()-t_prep:.1f}s', flush=True)

    net = M5TabHorizonNet(n_features=n_feat, d_model=d_model, dropout=0.12).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=3e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=n_epochs, eta_min=lr * 0.03)

    def predict_np(xn_hp, anc_np):
        net.eval()
        with torch.no_grad():
            x_g = torch.from_numpy(xn_hp).to(device, dtype=torch.bfloat16)
            a_g = torch.from_numpy(anc_np).to(device, dtype=torch.float32)
            with torch.amp.autocast('cuda', dtype=torch.bfloat16):
                p = net(x_g, a_g)
            return np.maximum(p.float().cpu().numpy(), 0.0)

    swa_state = None
    swa_cnt = 0
    rng = np.random.RandomState(seed)

    t_tr = time.time()
    for ep in range(1, n_epochs + 1):
        net.train()
        perm = rng.permutation(len(dataset))
        ep_loss = 0.0
        opt.zero_grad(set_to_none=True)
        for step_i, idx in enumerate(perm):
            xn_hp, anc_np, yt_np, inv_np = dataset[idx]
            x_g = torch.from_numpy(xn_hp).to(device, dtype=torch.bfloat16)
            a_g = torch.from_numpy(anc_np).to(device, dtype=torch.float32)
            yt_g = torch.from_numpy(yt_np).to(device)
            inv_g = torch.from_numpy(inv_np).to(device)

            with torch.amp.autocast('cuda', dtype=torch.bfloat16):
                p_full = net(x_g, a_g)
            p_f32 = p_full.float()
            p_agg = torch.sparse.mm(S_gpu, p_f32)
            y_agg = torch.sparse.mm(S_gpu, yt_g)
            mse = ((p_agg - y_agg) ** 2).mean(dim=1)
            loss_w = (inv_g * torch.sqrt(mse + 1e-8)).sum()
            p_cl = torch.clamp(p_f32, min=1e-4)
            tw = (torch.pow(p_cl, 0.9) / 0.9 - yt_g * torch.pow(p_cl, -0.1) / (-0.1)).mean()
            loss_tot = (loss_w + tweedie_w * tw) / grad_accum
            loss_tot.backward()
            ep_loss += float(loss_w.item())
            if (step_i + 1) % grad_accum == 0 or (step_i + 1) == len(perm):
                torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
                opt.step()
                opt.zero_grad(set_to_none=True)

        sched.step()
        if ep >= max(1, n_epochs - 1):
            with torch.no_grad():
                if swa_state is None:
                    swa_state = {k: v.detach().clone().float() for k, v in net.state_dict().items()}
                    swa_cnt = 1
                else:
                    swa_cnt += 1
                    for k, v in net.state_dict().items():
                        swa_state[k].add_(v.detach().float())

        if ep in (1, n_epochs // 2, n_epochs):
            msg = f'  ep={ep:2d}/{n_epochs} | tr_wrmsse={ep_loss/len(dataset):.4f} | dt={time.time()-t_tr:.1f}s'
            if eval_fn is not None:
                p_va = predict_np(X_va, anc_va)
                sc, lvls = eval_fn(p_va)
                msg += f' | VAL={sc:.5f} | mean={p_va.mean():.4f} | L1:{lvls["L1"]:.3f} L9:{lvls["L9"]:.3f} L12:{lvls["L12"]:.3f}'
            print(msg, flush=True)

    final_state = {k: (v / swa_cnt).to(net.state_dict()[k].dtype) for k, v in swa_state.items()}
    net.load_state_dict(final_state)
    p_final = predict_np(X_va, anc_va).astype(np.float32)

    if save_path is not None:
        torch.save({
            'state_dict': {k: v.cpu() for k, v in final_state.items()},
            'feat_mean': feat_mean,
            'feat_std': feat_std,
            'd_model': d_model,
            'n_features': n_feat,
        }, save_path)

    del dataset, net, opt, S_gpu
    torch.cuda.empty_cache()
    gc.collect()
    return p_final


def predict_nn_tab_from_ckpt(ckpt_path, Y, P, snap_all, cal_arr, hier, t0, H=28, device=None):
    if device is None:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    net = M5TabHorizonNet(n_features=ckpt['n_features'], d_model=ckpt['d_model'], dropout=0.0).to(device)
    net.load_state_dict(ckpt['state_dict'])
    net.eval()

    N = Y.shape[0]
    X_raw = build_origin_features(Y, P, snap_all, cal_arr, hier, t0=t0, H=H).reshape(N, H, ckpt['n_features'])
    anc = extract_anchor_from_X(X_raw)
    xn = ((transform_features_np(X_raw) - ckpt['feat_mean']) / ckpt['feat_std']).astype(np.float32)

    preds = []
    chunk = 8192
    with torch.no_grad():
        for i0 in range(0, N, chunk):
            i1 = min(N, i0 + chunk)
            x_t = torch.from_numpy(xn[i0:i1]).to(device)
            a_t = torch.from_numpy(anc[i0:i1]).to(device)
            if device.type == 'cuda':
                with torch.amp.autocast('cuda', dtype=torch.bfloat16):
                    p = net(x_t.to(torch.bfloat16), a_t)
            else:
                p = net(x_t, a_t)
            preds.append(p.float().cpu().numpy())
    return np.maximum(np.concatenate(preds, axis=0), 0.0).astype(np.float32)
