import gc
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from nn_seq_model import build_seq_tensors_for_origin, scipy_csr_to_torch_sparse, precompute_wrmsse_loss_params

FAST_PAST_LEN = 84  # 12 full weeks -> folds cleanly into (12, 7)


class ResBlock2D(nn.Module):
    def __init__(self, c, dropout=0.10):
        super().__init__()
        self.conv1 = nn.Conv2d(c, c, kernel_size=3, padding=1)
        self.gn1 = nn.GroupNorm(8, c)
        self.conv2 = nn.Conv2d(c, c, kernel_size=3, padding=1)
        self.gn2 = nn.GroupNorm(8, c)
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        h = F.silu(self.gn1(self.conv1(x)))
        h = self.drop(h)
        h = self.gn2(self.conv2(h))
        return F.silu(x + h)


class M5WeeklySeqNet(nn.Module):
    """
    2D Weekly-by-Weekday Sequence CNN + Future Covariate Fusion Network.
    Folds raw 84-day history into (12_weeks, 7_weekdays) so 2D convolutions capture
    both week-to-week trends/stockouts AND cross-weekday rhythms in one sleek single pass.
    """
    def __init__(self, c_past=10, c_fut=36, c_stat=18, d_model=48, n_past_wks=12, dropout=0.12):
        super().__init__()
        self.d_model = d_model
        self.n_past_wks = n_past_wks
        self.past_in = nn.Conv2d(c_past, d_model, kernel_size=1)
        self.past_2d = nn.Sequential(
            ResBlock2D(d_model, dropout=dropout),
            ResBlock2D(d_model, dropout=dropout),
        )
        # Project 12 past weeks -> 4 future weeks per weekday!
        self.week_proj = nn.Linear(n_past_wks, 4)
        self.stat_mlp = nn.Sequential(
            nn.Linear(c_stat, d_model),
            nn.LayerNorm(d_model),
            nn.SiLU(),
            nn.Linear(d_model, d_model),
            nn.SiLU(),
        )
        # Future 2D fusion: (N, c_fut + 3*d_model, 4, 7)
        self.fut_in = nn.Conv2d(c_fut + 3 * d_model, d_model, kernel_size=1)
        self.fut_2d = nn.Sequential(
            ResBlock2D(d_model, dropout=dropout),
            ResBlock2D(d_model, dropout=dropout),
        )
        self.head_mult = nn.Conv2d(d_model, 1, kernel_size=1)
        self.head_add = nn.Conv2d(d_model, 1, kernel_size=1)
        nn.init.zeros_(self.head_mult.weight)
        nn.init.zeros_(self.head_mult.bias)
        nn.init.zeros_(self.head_add.weight)
        nn.init.constant_(self.head_add.bias, -4.0)

    def forward(self, x_past, x_fut, x_stat, anchor):
        N, Cp, L = x_past.shape
        H = x_fut.shape[2]
        W_fut = H // 7  # 4 weeks (for H=28)
        # Fold past (N, Cp, 12*7) -> (N, Cp, 12, 7)
        xp2d = x_past[:, :, -self.n_past_wks * 7:].view(N, Cp, self.n_past_wks, 7)
        hp = self.past_2d(self.past_in(xp2d))  # (N, D, 12, 7)

        # Weekday-aligned temporal projection: (N, D, 7, 12) -> (N, D, 7, 4) -> (N, D, 4, 7)
        hp_fut_wks = self.week_proj(hp.permute(0, 1, 3, 2)).permute(0, 1, 3, 2)
        if W_fut != 4:
            hp_fut_wks = F.interpolate(hp_fut_wks, size=(W_fut, 7), mode='nearest')
        hp_glob = hp.mean(dim=(2, 3), keepdim=True).expand(-1, -1, W_fut, 7)
        hs = self.stat_mlp(x_stat).view(N, self.d_model, 1, 1).expand(-1, -1, W_fut, 7)

        # Pad H to multiple of 7 if arbitrary H in replay
        pad_h = (7 - (H % 7)) % 7
        if pad_h > 0:
            xf_p = F.pad(x_fut, (0, pad_h), mode='replicate')
            W_fut = xf_p.shape[2] // 7
        else:
            xf_p = x_fut
        xf2d = xf_p.view(N, xf_p.shape[1], W_fut, 7)

        hf = self.fut_2d(self.fut_in(torch.cat([xf2d, hp_fut_wks, hp_glob, hs], dim=1)))
        log_m = torch.clamp(self.head_mult(hf).view(N, W_fut * 7)[:, :H], -2.5, 2.5)
        add = F.softplus(self.head_add(hf).view(N, W_fut * 7)[:, :H]) * 0.20
        return anchor * torch.exp(log_m) + add


def train_nn_seq_fast(
    Y, P, snap_all, cal_arr, hier, S_csr, slices, T_cut, H=28,
    n_epochs=32, lr=2.0e-3, d_model=48, grad_accum=4, tweedie_w=0.04,
    seed=123, eval_fn=None, save_path=None, offsets_override=None
):
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = torch.device('cuda')
    S_gpu = scipy_csr_to_torch_sparse(S_csr, device)

    # 32 diverse origins (recent dense + 2.5 yrs + same-season YoY)
    offsets = offsets_override if offsets_override is not None else [28, 56, 84, 140, 224, 336, 350, 364, 378, 448, 560, 728]
    offsets = [o for o in offsets if T_cut - o >= 400]

    t_prep = time.time()
    dataset = []
    cached_w = None
    for idx, off in enumerate(offsets):
        t0 = T_cut - off
        xp, xf, xs, anc = build_seq_tensors_for_origin(Y, P, snap_all, cal_arr, hier, t0, H=H, past_len=FAST_PAST_LEN)
        yt = Y[:, t0:t0 + H].astype(np.float32)
        if idx % 4 == 0 or idx == len(offsets) - 1:
            cached_w, _ = precompute_wrmsse_loss_params(Y, P, S_csr, slices, t0)
        age = off - 28
        mod364 = min(abs(age - 364), abs(age - 728))
        orig_w = float(np.exp(-0.0007 * age)) + (0.35 if mod364 <= 28 else 0.0)
        dataset.append((
            xp.astype(np.float16), xf.astype(np.float16), xs.astype(np.float16),
            anc.astype(np.float32), yt, (cached_w * orig_w).astype(np.float32)
        ))

    xp_va, xf_va, xs_va, anc_va = build_seq_tensors_for_origin(Y, P, snap_all, cal_arr, hier, T_cut, H=H, past_len=FAST_PAST_LEN)
    print(f'  [WeeklySeqNet] Prepared {len(dataset)} origins in {time.time()-t_prep:.1f}s', flush=True)

    net = M5WeeklySeqNet(d_model=d_model, dropout=0.12).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=5e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=n_epochs, eta_min=lr * 0.03)

    def predict_np(xp_np, xf_np, xs_np, anc_np):
        net.eval()
        with torch.no_grad():
            with torch.amp.autocast('cuda', dtype=torch.bfloat16):
                p = net(
                    torch.from_numpy(xp_np).to(device, dtype=torch.bfloat16),
                    torch.from_numpy(xf_np).to(device, dtype=torch.bfloat16),
                    torch.from_numpy(xs_np).to(device, dtype=torch.bfloat16),
                    torch.from_numpy(anc_np).to(device, dtype=torch.float32),
                )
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
            xp_h, xf_h, xs_h, anc_np, yt_np, inv_np = dataset[idx]
            yt_g = torch.from_numpy(yt_np).to(device)
            inv_g = torch.from_numpy(inv_np).to(device)

            with torch.amp.autocast('cuda', dtype=torch.bfloat16):
                p_full = net(
                    torch.from_numpy(xp_h).to(device, dtype=torch.bfloat16),
                    torch.from_numpy(xf_h).to(device, dtype=torch.bfloat16),
                    torch.from_numpy(xs_h).to(device, dtype=torch.bfloat16),
                    torch.from_numpy(anc_np).to(device, dtype=torch.float32),
                )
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
                p_va = predict_np(xp_va, xf_va, xs_va, anc_va)
                sc, lvls = eval_fn(p_va)
                msg += f' | VAL={sc:.5f} | mean={p_va.mean():.4f} | L1:{lvls["L1"]:.3f} L9:{lvls["L9"]:.3f} L12:{lvls["L12"]:.3f}'
            print(msg, flush=True)

    final_state = {k: (v / swa_cnt).to(net.state_dict()[k].dtype) for k, v in swa_state.items()}
    net.load_state_dict(final_state)
    p_final = predict_np(xp_va, xf_va, xs_va, anc_va).astype(np.float32)

    if save_path is not None:
        torch.save({'state_dict': {k: v.cpu() for k, v in final_state.items()}, 'd_model': d_model}, save_path)

    del dataset, net, opt, S_gpu
    torch.cuda.empty_cache()
    gc.collect()
    return p_final


def predict_nn_seq_from_ckpt(ckpt_path, Y, P, snap_all, cal_arr, hier, t0, H=28, device=None):
    if device is None:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    net = M5WeeklySeqNet(d_model=ckpt['d_model'], dropout=0.0).to(device)
    net.load_state_dict(ckpt['state_dict'])
    net.eval()

    xp, xf, xs, anc = build_seq_tensors_for_origin(Y, P, snap_all, cal_arr, hier, t0, H=H, past_len=FAST_PAST_LEN)
    N = Y.shape[0]
    preds = []
    chunk = 8192
    with torch.no_grad():
        for i0 in range(0, N, chunk):
            i1 = min(N, i0 + chunk)
            if device.type == 'cuda':
                with torch.amp.autocast('cuda', dtype=torch.bfloat16):
                    p = net(
                        torch.from_numpy(xp[i0:i1]).to(device, dtype=torch.bfloat16),
                        torch.from_numpy(xf[i0:i1]).to(device, dtype=torch.bfloat16),
                        torch.from_numpy(xs[i0:i1]).to(device, dtype=torch.bfloat16),
                        torch.from_numpy(anc[i0:i1]).to(device, dtype=torch.float32),
                    )
            else:
                p = net(
                    torch.from_numpy(xp[i0:i1]).to(device),
                    torch.from_numpy(xf[i0:i1]).to(device),
                    torch.from_numpy(xs[i0:i1]).to(device),
                    torch.from_numpy(anc[i0:i1]).to(device),
                )
            preds.append(p.float().cpu().numpy())
    return np.maximum(np.concatenate(preds, axis=0), 0.0).astype(np.float32)
