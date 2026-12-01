import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from stat_extra import _ses_best_alpha, _damped_holt_fit_predict, deseason_add_log

CATEGORIES = ["DEMOGRAPHIC", "FINANCE", "INDUSTRY", "MACRO", "MICRO", "OTHER"]
CAT_TO_IDX = {c: i for i, c in enumerate(CATEGORIES)}


def get_gru_lookback(freq: str, m: int, h: int) -> int:
    if freq == "MONTHLY" or (m == 12 and h == 18):
        return 36
    if freq == "QUARTERLY" or (m == 4 and h == 8):
        return 16
    if freq == "YEARLY" or (m == 1 and h == 6):
        return 12
    if freq == "OTHER":
        return 24
    return max(12, 2 * h)


def build_es_gru_tensors(series_records, L: int, m: int, h: int, is_train: bool = True, max_windows: int = 36):
    seq_list, base_cands_list, meta_list, y_list, w_list, info_list = [], [], [], [], [], []
    m_eff = max(1, int(m))

    for s_idx, rec in enumerate(series_records):
        y_raw = np.asarray(rec["y"], dtype=np.float64)
        ly = np.log(np.maximum(y_raw, 1e-8))
        n = len(ly)
        cat_idx = CAT_TO_IDX.get(str(rec.get("category", "OTHER")), 5)
        cat_oh = np.zeros(len(CATEGORIES), dtype=np.float32)
        cat_oh[cat_idx] = 1.0

        if is_train:
            min_hist = max(6, m_eff + 2)
            if n < min_hist + h:
                continue
            ends = list(range(min_hist, n - h + 1))
            if len(ends) > max_windows:
                recent = ends[-(max_windows // 2):]
                earlier = ends[:-(max_windows // 2)]
                step = max(1, len(earlier) // max(1, max_windows - len(recent)))
                ends = earlier[::step] + recent
            n_win = len(ends)
        else:
            ends = [n]
            n_win = 1

        for end_t in ends:
            hist = ly[:end_t]
            z, s_vec = deseason_add_log(hist, m_eff)
            ak = min(len(z), m_eff if m_eff > 1 else 4)
            anchor = float(np.mean(z[-ak:]))
            zn = z - anchor
            scale = max(float(np.std(zn)), 0.02)

            # Candidate 1: Exact log-Theta trajectory
            alpha, ses_lvl = _ses_best_alpha(zn)
            elen = len(zn)
            if elen >= 2:
                t_vec = np.arange(elen, dtype=np.float64) - 0.5 * (elen - 1)
                slope = float(np.dot(t_vec, zn) / (elen * (elen * elen - 1.0) / 12.0))
            else:
                slope = 0.0
            steps = np.arange(1, h + 1, dtype=np.float64)
            offset = (1.0 - ((1.0 - alpha) ** elen)) / alpha if alpha > 1e-6 else float(elen)
            c_theta = ses_lvl + 0.5 * slope * (steps - 1.0 + offset)

            # Candidate 2: Damped Holt trajectory
            c_holt = _damped_holt_fit_predict(zn, h, use_l1=False)

            # Candidate 3: SES flat level
            c_ses = np.full(h, ses_lvl, dtype=np.float64)

            # Candidate 4: Damped RWD trajectory
            drift = (zn[-1] - zn[0]) / float(max(1, elen - 1))
            d_mult = 0.90 * (1.0 - np.power(0.90, steps)) / 0.10
            c_rwd = zn[-1] + drift * d_mult

            fut_phases = (end_t + np.arange(h)) % m_eff
            s_fut = s_vec[fut_phases]

            # Add seasonal component so all 4 candidates are in log-offset space relative to anchor!
            cands = np.stack([
                c_theta + s_fut,
                c_holt + s_fut,
                c_ses + s_fut,
                c_rwd + s_fut,
            ], axis=0).astype(np.float32)  # (4, H)

            # Build sequence input of length L: [zn/scale, diff_zn/scale, s_phase/scale, valid_mask]
            win_z = zn[-min(elen, L):]
            wlen = len(win_z)
            diffs = np.diff(win_z, prepend=win_z[0])
            phases = s_vec[(np.arange(end_t - wlen, end_t)) % m_eff]

            seq_real = np.stack([
                (win_z / scale).astype(np.float32),
                (diffs / scale).astype(np.float32),
                (phases / scale).astype(np.float32),
                np.ones(wlen, dtype=np.float32),
            ], axis=-1)  # (wlen, 4)

            if wlen < L:
                pad = np.zeros((L - wlen, 4), dtype=np.float32)
                seq_arr = np.concatenate([pad, seq_real], axis=0)
            else:
                seq_arr = seq_real

            meta_vec = np.concatenate([
                np.array([
                    math.log(scale),
                    max(-5.0, min(5.0, slope * 10.0)),
                    max(-5.0, min(5.0, drift * 10.0)),
                    float(alpha),
                    math.log(elen / 16.0),
                    float(np.std(s_vec)),
                ], dtype=np.float32),
                cat_oh,
            ])

            seq_list.append(seq_arr)
            base_cands_list.append(cands)
            meta_list.append(meta_vec)
            info_list.append((s_idx, anchor))

            if is_train:
                y_list.append((ly[end_t:end_t + h] - anchor).astype(np.float32))
                age = (n - h) - end_t
                w_list.append((1.0 / (n_win ** 0.75)) * (0.985 ** age))

    out = {
        "seq": np.stack(seq_list, axis=0),
        "cands": np.stack(base_cands_list, axis=0),
        "meta": np.stack(meta_list, axis=0),
        "info": info_list,
    }
    if is_train:
        out["y"] = np.stack(y_list, axis=0)
        w_arr = np.asarray(w_list, dtype=np.float32)
        w_arr /= np.mean(w_arr)
        out["w"] = w_arr
    return out


class ESGRUForecaster(nn.Module):
    def __init__(self, H: int, meta_dim: int, hidden_dim: int = 96):
        super().__init__()
        self.H = H
        self.gru = nn.GRU(input_size=4, hidden_size=hidden_dim, num_layers=2, batch_first=True, dropout=0.1)
        self.attn = nn.Linear(hidden_dim, 1)
        head_in = hidden_dim * 2 + meta_dim + 4 * H
        self.head = nn.Sequential(
            nn.Linear(head_in, 128),
            nn.LayerNorm(128),
            nn.GELU(),
            nn.Dropout(0.08),
            nn.Linear(128, 64),
            nn.GELU(),
        )
        # Gate logits over the 4 statistical skip trajectories per step: (B, 4, H)
        self.gate_proj = nn.Linear(64, 4 * H)
        # Bounded residual adjustment in normalized scale units
        self.res_proj = nn.Linear(64, H)
        nn.init.zeros_(self.res_proj.weight)
        nn.init.zeros_(self.res_proj.bias)

    def forward(self, seq, cands, meta):
        # seq: (B, L, 4), cands: (B, 4, H), meta: (B, M)
        B = seq.shape[0]
        out_seq, h_n = self.gru(seq)
        last_h = h_n[-1]  # (B, hidden)
        # Masked temporal attention over valid steps
        valid_mask = seq[:, :, 3] > 0.5
        scores = self.attn(out_seq).squeeze(-1)
        scores = scores.masked_fill(~valid_mask, -1e9)
        attn_w = torch.softmax(scores, dim=-1).unsqueeze(-1)
        ctx = (out_seq * attn_w).sum(dim=1)

        scale = meta[:, 0:1].exp()
        flat_cands = torch.clamp(cands / scale.unsqueeze(-1), -8.0, 8.0).reshape(B, -1)
        feat = self.head(torch.cat([last_h, ctx, meta, flat_cands], dim=-1))

        gates = torch.softmax(self.gate_proj(feat).reshape(B, 4, self.H), dim=1)
        blended = (gates * cands).sum(dim=1)  # (B, H)
        residual = 0.35 * torch.tanh(self.res_proj(feat)) * scale
        return blended + residual


def train_es_gru_group(data_dict: dict, H: int, device: torch.device, seed: int = 42, epochs: int = 35, batch_size: int = 512, lr: float = 2e-3):
    torch.manual_seed(seed)
    np.random.seed(seed)

    seq_t = torch.tensor(data_dict["seq"], dtype=torch.float32, device=device)
    cands_t = torch.tensor(data_dict["cands"], dtype=torch.float32, device=device)
    meta_t = torch.tensor(data_dict["meta"], dtype=torch.float32, device=device)
    y_t = torch.tensor(data_dict["y"], dtype=torch.float32, device=device)
    w_t = torch.tensor(data_dict["w"], dtype=torch.float32, device=device)

    model = ESGRUForecaster(H=H, meta_dim=meta_t.shape[1]).to(device)
    n_samples = seq_t.shape[0]
    bs = min(batch_size, max(128, n_samples // 4))

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=lr * 0.05)

    swa_states = []
    swa_start = max(1, epochs - 5)

    model.train()
    for ep in range(epochs):
        perm = torch.randperm(n_samples, device=device)
        for start in range(0, n_samples, bs):
            idx = perm[start:start + bs]
            opt.zero_grad(set_to_none=True)
            pred = model(seq_t[idx], cands_t[idx], meta_t[idx])
            r_hat = torch.exp(torch.clamp(pred, -6.0, 6.0))
            r_true = torch.exp(y_t[idx])
            smape = 200.0 * torch.abs(r_true - r_hat) / (r_true + r_hat + 1e-8)
            loss = (smape.mean(dim=-1) * w_t[idx]).mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
        sched.step()
        if ep >= swa_start:
            swa_states.append({k: v.detach().clone() for k, v in model.state_dict().items()})

    if swa_states:
        model.load_state_dict({k: torch.stack([s[k] for s in swa_states], dim=0).mean(dim=0) for k in swa_states[0]})
    model.eval()
    return model


@torch.no_grad()
def predict_es_gru_group(models_list, series_records, L: int, m: int, h: int, device: torch.device):
    dd = build_es_gru_tensors(series_records, L=L, m=m, h=h, is_train=False)
    seq_t = torch.tensor(dd["seq"], dtype=torch.float32, device=device)
    cands_t = torch.tensor(dd["cands"], dtype=torch.float32, device=device)
    meta_t = torch.tensor(dd["meta"], dtype=torch.float32, device=device)

    preds_log = []
    for m_net in models_list:
        m_net.eval()
        preds_log.append(m_net(seq_t, cands_t, meta_t).cpu().numpy())
    mean_delta = np.mean(preds_log, axis=0)

    out = [None] * len(series_records)
    for row_i, (s_idx, anchor) in enumerate(dd["info"]):
        y_hist = np.asarray(series_records[s_idx]["y"], dtype=np.float64)
        floor = 1e-4 * float(np.min(y_hist))
        cap = 50.0 * float(np.max(y_hist))
        out[s_idx] = np.exp(np.clip(anchor + mean_delta[row_i], math.log(floor), math.log(cap)))
    return out
