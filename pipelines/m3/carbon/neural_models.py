import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

CATEGORIES = ["DEMOGRAPHIC", "FINANCE", "INDUSTRY", "MACRO", "MICRO", "OTHER"]
CAT_TO_IDX = {c: i for i, c in enumerate(CATEGORIES)}


def get_lookbacks(freq: str, m: int, h: int):
    if freq == "MONTHLY" or (m == 12 and h == 18):
        return [24, 36, 48]
    if freq == "QUARTERLY" or (m == 4 and h == 8):
        return [8, 16, 24]
    if freq == "YEARLY" or (m == 1 and h == 6):
        return [6, 10, 14]
    if freq == "OTHER":
        return [12, 24, 36]
    return [max(6, h), max(10, 2 * h), max(14, 3 * h)]


def _ols_slope_1d(arr: np.ndarray) -> float:
    k = len(arr)
    if k <= 1:
        return 0.0
    # Closed-form sum_{i=0}^{k-1} (i - (k-1)/2) * arr[i] / (k*(k^2-1)/12)
    t = np.arange(k, dtype=np.float64) - 0.5 * (k - 1)
    return float(np.dot(t, arr) / (k * (k * k - 1.0) / 12.0))


def extract_window_tensors(series_records, L: int, m: int, h: int, is_train: bool = True, max_windows_per_series: int = 40):
    anchor_k = m if m > 1 else min(4, L)
    xs, masks, metas, ys, weights, sids = [], [], [], [], [], []
    k_short_base = max(3, m)

    # Precompute centered t vectors by length
    t_cache = {}
    def get_t_norm(k):
        if k not in t_cache:
            if k <= 1:
                t_cache[k] = None
            else:
                t = np.arange(k, dtype=np.float64) - 0.5 * (k - 1)
                t_cache[k] = t / (k * (k * k - 1.0) / 12.0)
        return t_cache[k]

    for s_idx, rec in enumerate(series_records):
        y_raw = np.asarray(rec["y"], dtype=np.float64)
        ly = np.log(np.maximum(y_raw, 1e-8))
        n = len(ly)
        cat_idx = CAT_TO_IDX.get(str(rec.get("category", "OTHER")), 5)
        cat_oh = np.zeros(len(CATEGORIES), dtype=np.float32)
        cat_oh[cat_idx] = 1.0

        if is_train:
            min_hist = max(6, m + 2)
            if n < min_hist + h:
                continue
            ends = list(range(min_hist, n - h + 1))
            if len(ends) > max_windows_per_series:
                recent = ends[-(max_windows_per_series // 2):]
                earlier = ends[:-(max_windows_per_series // 2)]
                step = max(1, len(earlier) // max(1, (max_windows_per_series - len(recent))))
                ends = earlier[::step] + recent
            n_win = len(ends)
        else:
            ends = [n]
            n_win = 1

        for end_t in ends:
            hist = ly[max(0, end_t - L):end_t]
            real_len = len(hist)
            ak = anchor_k if real_len >= anchor_k else real_len
            loc = float(hist[-ak:].mean())
            scale = float(hist.std())
            scale_clamped = scale if scale > 0.02 else 0.02

            norm_hist = ((hist - loc) / scale_clamped).astype(np.float32)
            if real_len < L:
                pad_len = L - real_len
                x_win = np.empty(L, dtype=np.float32)
                x_win[:pad_len] = 0.0
                x_win[pad_len:] = norm_hist
                mask = np.empty(L, dtype=np.float32)
                mask[:pad_len] = 0.0
                mask[pad_len:] = 1.0
            else:
                x_win = norm_hist
                mask = np.ones(L, dtype=np.float32)

            ks = k_short_base if real_len >= k_short_base else real_len
            ts = get_t_norm(ks)
            short_slope = float(np.dot(ts, hist[-ks:])) if ts is not None else 0.0
            tf = get_t_norm(real_len)
            long_slope = float(np.dot(tf, hist)) if tf is not None else 0.0

            last_diff = float(hist[-1] - loc)
            seas_diff = float(hist[-1] - hist[-m]) if (m > 1 and real_len >= m) else 0.0

            meta_vec = np.empty(7 + len(CATEGORIES), dtype=np.float32)
            meta_vec[0] = math.log(scale_clamped)
            meta_vec[1] = max(-5.0, min(5.0, short_slope * 10.0))
            meta_vec[2] = max(-5.0, min(5.0, long_slope * 10.0))
            meta_vec[3] = max(-5.0, min(5.0, last_diff / scale_clamped))
            meta_vec[4] = max(-5.0, min(5.0, seas_diff / scale_clamped))
            meta_vec[5] = math.log(max(real_len, 1) / 16.0)
            meta_vec[6] = math.log(max(end_t, 1) / 24.0)
            meta_vec[7:] = cat_oh

            xs.append(x_win)
            masks.append(mask)
            metas.append(meta_vec)
            sids.append((s_idx, loc, scale_clamped))

            if is_train:
                fut = ly[end_t:end_t + h]
                ys.append((fut - loc).astype(np.float32))
                age = (n - h) - end_t
                weights.append((1.0 / (n_win ** 0.75)) * (0.985 ** age))

    out = {
        "x": np.stack(xs, axis=0) if xs else np.zeros((0, L), dtype=np.float32),
        "mask": np.stack(masks, axis=0) if masks else np.zeros((0, L), dtype=np.float32),
        "meta": np.stack(metas, axis=0) if metas else np.zeros((0, 7 + len(CATEGORIES)), dtype=np.float32),
        "info": sids,
    }
    if is_train:
        out["y"] = np.stack(ys, axis=0)
        w_arr = np.asarray(weights, dtype=np.float32)
        w_arr /= np.mean(w_arr)
        out["w"] = w_arr
    return out


class SwiGLUBlock(nn.Module):
    def __init__(self, in_dim: int, hidden_dim: int, backcast_dim: int, forecast_dim: int, dropout: float = 0.06):
        super().__init__()
        self.fc1 = nn.Linear(in_dim, hidden_dim * 2)
        self.norm1 = nn.LayerNorm(hidden_dim)
        self.drop = nn.Dropout(dropout)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.norm2 = nn.LayerNorm(hidden_dim)
        self.backcast_proj = nn.Linear(hidden_dim, backcast_dim)
        self.forecast_proj = nn.Linear(hidden_dim, forecast_dim)

    def forward(self, z):
        u, v = self.fc1(z).chunk(2, dim=-1)
        h = self.norm1(F.silu(u) * v)
        h = h + self.drop(F.gelu(self.fc2(h)))
        h = self.norm2(h)
        return self.backcast_proj(h), self.forecast_proj(h)


class DampedNBEATS(nn.Module):
    def __init__(self, L: int, H: int, m: int, meta_dim: int, hidden_dim: int = 192, dropout: float = 0.06):
        super().__init__()
        self.L = L
        self.H = H
        self.m = m

        t_b = torch.arange(-L + 1, 1, dtype=torch.float32) / float(max(H, 1))
        t_f = torch.arange(1, H + 1, dtype=torch.float32) / float(max(H, 1))

        def damped_curve(length, phi):
            idx = torch.arange(1, length + 1, dtype=torch.float32)
            return (phi * (1.0 - torch.pow(phi, idx)) / (1.0 - phi)) / float(max(H, 1))

        trend_f = [
            torch.ones(H),
            t_f,
            t_f ** 2,
            damped_curve(H, 0.82),
            damped_curve(H, 0.92),
        ]
        trend_b = [
            torch.ones(L),
            t_b,
            t_b ** 2,
            -damped_curve(L, 0.82).flip(0),
            -damped_curve(L, 0.92).flip(0),
        ]
        self.register_buffer("B_trend_f", torch.stack(trend_f, dim=0))
        self.register_buffer("B_trend_b", torch.stack(trend_b, dim=0))

        if m > 1:
            n_harm = m // 2
            tb_idx = torch.arange(-L + 1, 1, dtype=torch.float32)
            tf_idx = torch.arange(1, H + 1, dtype=torch.float32)
            seas_b, seas_f = [], []
            for k in range(1, n_harm + 1):
                ang_b = 2.0 * math.pi * k * tb_idx / float(m)
                ang_f = 2.0 * math.pi * k * tf_idx / float(m)
                seas_b.extend([torch.cos(ang_b), torch.sin(ang_b)])
                seas_f.extend([torch.cos(ang_f), torch.sin(ang_f)])
            self.register_buffer("B_seas_b", torch.stack(seas_b, dim=0))
            self.register_buffer("B_seas_f", torch.stack(seas_f, dim=0))
            seas_dim = len(seas_f)
        else:
            self.B_seas_b = None
            self.B_seas_f = None
            seas_dim = 0

        in_dim = L * 2 + meta_dim
        self.trend_block = SwiGLUBlock(in_dim, hidden_dim, 5, 5, dropout)
        self.seas_block = SwiGLUBlock(in_dim, hidden_dim, seas_dim, seas_dim, dropout) if seas_dim > 0 else None
        self.gen_block1 = SwiGLUBlock(in_dim, hidden_dim, L, H, dropout)
        self.gen_block2 = SwiGLUBlock(in_dim, hidden_dim, L, H, dropout)

    def forward(self, x, mask, meta):
        res = x * mask
        scale = meta[:, 0:1].exp()

        tb_coef, tf_coef = self.trend_block(torch.cat([res, mask, meta], dim=-1))
        back_t = torch.matmul(tb_coef, self.B_trend_b)
        fore = torch.matmul(tf_coef, self.B_trend_f)
        res = (res - back_t) * mask

        if self.seas_block is not None:
            sb_coef, sf_coef = self.seas_block(torch.cat([res, mask, meta], dim=-1))
            back_s = torch.matmul(sb_coef, self.B_seas_b)
            fore = fore + torch.matmul(sf_coef, self.B_seas_f)
            res = (res - back_s) * mask

        gb1, gf1 = self.gen_block1(torch.cat([res, mask, meta], dim=-1))
        res = (res - gb1) * mask
        _, gf2 = self.gen_block2(torch.cat([res, mask, meta], dim=-1))
        fore = fore + gf1 + gf2
        return fore * scale


class MultiScaleNHiTS(nn.Module):
    def __init__(self, L: int, H: int, m: int, meta_dim: int, hidden_dim: int = 160, dropout: float = 0.06):
        super().__init__()
        self.L = L
        self.H = H
        pools = [max(2, m if m > 1 else 3), 2, 1]
        knots = [max(2, math.ceil(H / 4)), max(3, math.ceil(H / 2)), H]
        self.pools = pools
        self.knots = knots

        self.conv = nn.Sequential(
            nn.Conv1d(2, 24, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv1d(24, 24, kernel_size=3, padding=2, dilation=2),
            nn.GELU(),
        )

        blocks, back_projs, fore_projs = [], [], []
        for p, k in zip(pools, knots):
            lp = math.ceil(L / p)
            in_d = lp * 25 + meta_dim
            blocks.append(nn.Sequential(
                nn.Linear(in_d, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.GELU(),
            ))
            back_projs.append(nn.Linear(hidden_dim, L))
            fore_projs.append(nn.Linear(hidden_dim, k))

        self.blocks = nn.ModuleList(blocks)
        self.back_projs = nn.ModuleList(back_projs)
        self.fore_projs = nn.ModuleList(fore_projs)

    def forward(self, x, mask, meta):
        B = x.shape[0]
        res = x * mask
        scale = meta[:, 0:1].exp()
        fore = torch.zeros((B, self.H), device=x.device, dtype=x.dtype)

        inp_2c = torch.stack([res, mask], dim=1)
        c_feat = self.conv(inp_2c)

        for p, k, blk, bp, fp in zip(self.pools, self.knots, self.blocks, self.back_projs, self.fore_projs):
            stacked = torch.cat([res.unsqueeze(1), c_feat], dim=1)
            pooled = F.avg_pool1d(stacked, kernel_size=p, stride=p, ceil_mode=True) if p > 1 else stacked
            flat = torch.cat([pooled.reshape(B, -1), meta], dim=-1)
            h = blk(flat)
            back = bp(h)
            res = (res - back) * mask

            knot_pred = fp(h)
            if k == self.H:
                step_pred = knot_pred
            else:
                step_pred = F.interpolate(
                    knot_pred.unsqueeze(1), size=self.H, mode="linear", align_corners=True
                ).squeeze(1)
            fore = fore + step_pred

        return fore * scale


def exact_smape_loss(delta_hat: torch.Tensor, delta_true: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
    dh = torch.clamp(delta_hat, -6.0, 6.0)
    r_hat = torch.exp(dh)
    r_true = torch.exp(delta_true)
    smape = 200.0 * torch.abs(r_true - r_hat) / (r_true + r_hat + 1e-8)
    return (smape.mean(dim=-1) * weights).mean()


def train_single_neural_model(
    arch: str,
    data_dict: dict,
    L: int,
    H: int,
    m: int,
    device: torch.device,
    seed: int = 42,
    epochs: int = 35,
    batch_size: int = 1024,
    lr: float = 2.5e-3,
):
    torch.manual_seed(seed)
    np.random.seed(seed)

    x_t = torch.tensor(data_dict["x"], dtype=torch.float32, device=device)
    mask_t = torch.tensor(data_dict["mask"], dtype=torch.float32, device=device)
    meta_t = torch.tensor(data_dict["meta"], dtype=torch.float32, device=device)
    y_t = torch.tensor(data_dict["y"], dtype=torch.float32, device=device)
    w_t = torch.tensor(data_dict["w"], dtype=torch.float32, device=device)

    meta_dim = meta_t.shape[1]
    if arch == "nbeats":
        model = DampedNBEATS(L=L, H=H, m=m, meta_dim=meta_dim).to(device)
    elif arch == "nhits":
        model = MultiScaleNHiTS(L=L, H=H, m=m, meta_dim=meta_dim).to(device)
    else:
        raise ValueError(f"Unknown arch: {arch}")

    n_samples = x_t.shape[0]
    bs = min(batch_size, max(128, n_samples // 4))
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-3)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=lr * 0.05)

    swa_states = []
    swa_start = max(1, epochs - 5)

    model.train()
    for ep in range(epochs):
        perm = torch.randperm(n_samples, device=device)
        for step_i, start in enumerate(range(0, n_samples, bs)):
            idx = perm[start:start + bs]
            xb = x_t[idx]
            mb = mask_t[idx]
            metab = meta_t[idx]
            yb = y_t[idx]
            wb = w_t[idx]

            # Pure deterministic step-based prefix augmentation (zero CPU-GPU sync!)
            if ep < swa_start and L >= 12 and (step_i + ep) % 7 == 0:
                cut = ((step_i * 3 + ep) % (L // 3)) + 1
                mb = mb.clone()
                mb[:, :cut] = 0.0
                xb = xb * mb

            optimizer.zero_grad(set_to_none=True)
            pred = model(xb, mb, metab)
            loss = exact_smape_loss(pred, yb, wb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()

        scheduler.step()
        if ep >= swa_start:
            swa_states.append({k: v.detach().clone() for k, v in model.state_dict().items()})

    if swa_states:
        avg_state = {k: torch.stack([s[k] for s in swa_states], dim=0).mean(dim=0) for k in swa_states[0]}
        model.load_state_dict(avg_state)

    model.eval()
    return model


@torch.no_grad()
def predict_single_neural_model(model: nn.Module, series_records, L: int, m: int, h: int, device: torch.device):
    dd = extract_window_tensors(series_records, L=L, m=m, h=h, is_train=False)
    x_t = torch.tensor(dd["x"], dtype=torch.float32, device=device)
    mask_t = torch.tensor(dd["mask"], dtype=torch.float32, device=device)
    meta_t = torch.tensor(dd["meta"], dtype=torch.float32, device=device)

    model.eval()
    delta_hat = model(x_t, mask_t, meta_t).cpu().numpy()
    preds = [None] * len(series_records)
    for row_i, (s_idx, loc, _scale) in enumerate(dd["info"]):
        y_hist = np.asarray(series_records[s_idx]["y"], dtype=np.float64)
        floor = 1e-4 * float(np.min(y_hist))
        cap = 50.0 * float(np.max(y_hist))
        p = np.exp(np.clip(loc + delta_hat[row_i], math.log(floor), math.log(cap)))
        preds[s_idx] = p.astype(np.float64)
    return preds
