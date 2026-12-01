import math
import random
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from lgbm_forecaster import infer_groups, causal_group_decompose

MAX_H = 16
HIST_LEN = 36


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def extract_neural_group(raw_dict: dict, s_dict: dict, back_offset: int, target_horizons: dict):
    local, grp_ctx = causal_group_decompose(raw_dict, s_dict, back_offset)
    if not local:
        return {}
    g12, g6, g3 = grp_ctx["yoy_12"], grp_ctx["yoy_6"], grp_ctx["yoy_3"]
    g_seas_map = grp_ctx["seas_map"]
    out = {}

    for sid, info in local.items():
        if sid not in target_horizons:
            continue
        H = target_horizons[sid]
        s = info["s"]
        n = info["n"]
        anc_log = info["anc_log"]

        seq = np.zeros((3, HIST_LEN), dtype=np.float32)
        take = min(n, HIST_LEN)
        seq[0, -take:] = np.clip(info["y_deseas"][-take:] - anc_log, -3.0, 3.0)
        seq[1, -take:] = np.clip(info["y_c"][-take:] - anc_log, -3.0, 3.0)
        seq[2, -take:] = 1.0
        if take < HIST_LEN:
            seq[0, :-take] = seq[0, -take]
            seq[1, :-take] = seq[1, -take]

        g_seas = g_seas_map.get(s, np.zeros(s))
        h_prior = np.zeros((4, MAX_H), dtype=np.float32)
        for step in range(1, MAX_H + 1):
            ph = (step - 1) % s if s > 1 else 0
            own_s = float(info["seas_vec"][ph]) if (s > 1 and info["seas_r2"] >= 0.05) else 0.0
            grp_s = float(g_seas[ph]) if s > 1 else 0.0
            ang = 2.0 * math.pi * ph / max(float(s), 1.0)
            h_prior[0, step - 1] = own_s
            h_prior[1, step - 1] = grp_s
            h_prior[2, step - 1] = math.sin(ang)
            h_prior[3, step - 1] = math.cos(ang)

        ew_fast = float(pd.Series(info["y_deseas"] - anc_log).ewm(span=3).mean().iloc[-1])
        ew_slow = float(pd.Series(info["y_deseas"] - anc_log).ewm(span=max(6, s)).mean().iloc[-1])
        blend_slope = 0.40 * info["yoy_3"] + 0.35 * info["yoy_6"] + 0.25 * info["yoy_12"]
        grp_blend = 0.40 * g3 + 0.35 * g6 + 0.25 * g12

        meta = np.array([
            float(s) / 12.0,
            math.log(float(n)) / 5.0,
            min(info["mad"], 1.5),
            info["tr_r2"],
            info["seas_r2"],
            math.log(info["c_base"]),
            np.clip(blend_slope, -1.5, 1.5),
            np.clip(info["yoy_12"], -1.5, 1.5),
            np.clip(info["yoy_3"] - info["yoy_12"], -1.5, 1.5),
            np.clip(grp_blend, -1.5, 1.5),
            np.clip(blend_slope - grp_blend, -1.5, 1.5),
            np.clip(ew_fast, -1.5, 1.5),
            np.clip(ew_slow, -1.5, 1.5),
            float(H) / 15.0,
        ], dtype=np.float32)
        out[sid] = (info["anc"], seq, h_prior, meta)
    return out


class BasisDecoderHead(nn.Module):
    def __init__(self, in_dim: int):
        super().__init__()
        self.head_basis = nn.Linear(in_dim, 7)
        self.head_res = nn.Linear(in_dim, MAX_H)
        h_idx = torch.arange(1, MAX_H + 1, dtype=torch.float32)
        self.register_buffer("tau_slow", torch.cumsum(0.92 ** h_idx, dim=0) / 12.0)
        self.register_buffer("tau_fast", torch.cumsum(0.72 ** h_idx, dim=0) / 12.0)
        self.register_buffer("res_decay", 0.84 ** (h_idx - 1.0))

    def forward(self, h, h_prior, meta):
        b = self.head_basis(h)
        lvl = meta[:, 11:12] + meta[:, 5:6] + 0.40 * torch.tanh(b[:, 0:1])
        b_slow = (0.55 * meta[:, 6:7] + 0.25 * meta[:, 9:10]) + 0.50 * torch.tanh(b[:, 1:2])
        b_fast = 0.40 * torch.tanh(b[:, 2:3])
        w_own = torch.sigmoid(b[:, 3:4] + 1.6)
        w_grp = 0.35 * torch.sigmoid(b[:, 4:5])
        c_sin = 0.08 * torch.tanh(b[:, 5:6])
        c_cos = 0.08 * torch.tanh(b[:, 6:7])
        seas = w_own * h_prior[:, 0, :] + w_grp * h_prior[:, 1, :] + c_sin * h_prior[:, 2, :] + c_cos * h_prior[:, 3, :]
        res = 0.18 * torch.tanh(self.head_res(h)) * self.res_decay.unsqueeze(0)
        log_r = torch.clamp(lvl + b_slow * self.tau_slow.unsqueeze(0) + b_fast * self.tau_fast.unsqueeze(0) + seas + res, -2.5, 2.5)
        return torch.exp(log_r)


class MultiScaleMLPNetV2(nn.Module):
    def __init__(self, hidden=96, dropout=0.18):
        super().__init__()
        in_dim = 2 * (36 + 12 + 6 + 3) + 14
        self.fc1 = nn.Linear(in_dim, hidden)
        self.ln1 = nn.LayerNorm(hidden)
        self.fc2 = nn.Linear(hidden, hidden)
        self.ln2 = nn.LayerNorm(hidden)
        self.drop = nn.Dropout(dropout)
        self.dec = BasisDecoderHead(hidden)

    def forward(self, seq, h_prior, meta):
        xv = seq[:, :2, :]
        p1 = xv.reshape(xv.size(0), -1)
        p3 = F.avg_pool1d(xv, 3, 3).reshape(xv.size(0), -1)
        p6 = F.avg_pool1d(xv, 6, 6).reshape(xv.size(0), -1)
        p12 = F.avg_pool1d(xv, 12, 12).reshape(xv.size(0), -1)
        x = torch.cat([p1, p3, p6, p12, meta], dim=-1)
        h = F.silu(self.ln1(self.fc1(x)))
        h = h + self.drop(F.silu(self.ln2(self.fc2(h))))
        return self.dec(h, h_prior, meta)


class Conv1DBasisNetV2(nn.Module):
    def __init__(self, channels=48, dropout=0.18):
        super().__init__()
        self.c1 = nn.Conv1d(3, channels, 3, padding=1)
        self.c2 = nn.Conv1d(channels, channels, 3, dilation=2, padding=2)
        self.c3 = nn.Conv1d(channels, channels, 3, dilation=4, padding=4)
        self.drop = nn.Dropout(dropout)
        self.fc = nn.Sequential(nn.Linear(channels * 2 + 14, 80), nn.LayerNorm(80), nn.SiLU(), nn.Dropout(dropout))
        self.dec = BasisDecoderHead(80)

    def forward(self, seq, h_prior, meta):
        z = F.gelu(self.c1(seq))
        z = z + self.drop(F.gelu(self.c2(z)))
        z = z + self.drop(F.gelu(self.c3(z)))
        h = self.fc(torch.cat([z.mean(dim=-1), z[:, :, -1], meta], dim=-1))
        return self.dec(h, h_prior, meta)


class GRUAttnBasisNetV2(nn.Module):
    def __init__(self, hidden=56, dropout=0.18):
        super().__init__()
        self.gru = nn.GRU(input_size=3, hidden_size=hidden, num_layers=2, batch_first=True, dropout=dropout)
        self.attn_q = nn.Linear(hidden, 1)
        self.fc = nn.Sequential(nn.Linear(hidden * 2 + 14, 80), nn.LayerNorm(80), nn.SiLU(), nn.Dropout(dropout))
        self.dec = BasisDecoderHead(80)

    def forward(self, seq, h_prior, meta):
        out, _ = self.gru(seq.transpose(1, 2))
        w_att = torch.softmax(self.attn_q(out).squeeze(-1), dim=-1)
        ctx = torch.sum(out * w_att.unsqueeze(-1), dim=1)
        h = self.fc(torch.cat([ctx, out[:, -1, :], meta], dim=-1))
        return self.dec(h, h_prior, meta)


def make_nn_v2(arch: str, dropout: float = 0.18):
    if arch == "mlp":
        return MultiScaleMLPNetV2(hidden=96, dropout=dropout)
    elif arch == "conv":
        return Conv1DBasisNetV2(channels=48, dropout=dropout)
    else:
        return GRUAttnBasisNetV2(hidden=56, dropout=dropout)


def build_neural_dataset(records: list, context: dict | None = None, max_windows: int = 52):
    sid_to_grp = infer_groups(records, context)
    grp_to_recs = {}
    for r in records:
        grp_to_recs.setdefault(sid_to_grp[str(r["series_id"])], []).append(r)
    samples = []
    counts = {str(r["series_id"]): 0 for r in records}
    for gid, grecs in grp_to_recs.items():
        raw_dict = {str(r["series_id"]): np.asarray([float(v) for v in r["y"] if v is not None], dtype=np.float64) for r in grecs}
        s_dict = {str(r["series_id"]): int(r.get("season_length", 1) or 1) for r in grecs}
        horizons = {str(r["series_id"]): int(r["horizon"]) for r in grecs}
        max_len = max(len(v) for v in raw_dict.values())
        min_h = min(horizons.values())
        offsets = list(range(min_h, min(max_len - 7, min_h + 28), 1)) + list(range(min_h + 28, max_len - 7, 2))
        for off in offsets[:max_windows]:
            active_h = {sid: H for sid, H in horizons.items() if off >= H and len(raw_dict[sid]) - off >= 7}
            if not active_h:
                continue
            wf = extract_neural_group(raw_dict, s_dict, back_offset=off, target_horizons=active_h)
            for sid, (anc, seq, hp, meta) in wf.items():
                H = active_h[sid]
                end_t = len(raw_dict[sid]) - off
                yt = raw_dict[sid][end_t : end_t + H]
                if not (np.all(np.isfinite(yt)) and np.all(yt > 0)):
                    continue
                rt = np.ones(MAX_H, dtype=np.float32)
                hm = np.zeros(MAX_H, dtype=np.float32)
                rt[:H] = np.asarray(yt / max(anc, 1e-8), dtype=np.float32)
                hm[:H] = 1.0
                samples.append((sid, seq, hp, meta, rt, hm, float(0.985 ** (off - H))))
                counts[sid] += 1

    seqs = np.stack([s[1] for s in samples])
    hps = np.stack([s[2] for s in samples])
    metas = np.stack([s[3] for s in samples])
    rts = np.stack([s[4] for s in samples])
    hms = np.stack([s[5] for s in samples])
    ws = np.array([s[6] / max(counts[s[0]], 1) for s in samples], dtype=np.float32)
    ws /= np.mean(ws)
    return seqs, hps, metas, rts, hms, ws


def fit_neural_ensemble(records: list, context: dict | None = None, seeds=(11, 22, 33, 44, 55, 66, 77, 88, 99), epochs: int = 180, device: str | None = None):
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    seqs, hps, metas, rts, hms, ws = build_neural_dataset(records, context)
    t_seq = torch.tensor(seqs, device=device)
    t_hp = torch.tensor(hps, device=device)
    t_meta = torch.tensor(metas, device=device)
    t_rt = torch.tensor(rts, device=device)
    t_hm = torch.tensor(hms, device=device)
    t_w = torch.tensor(ws, device=device)

    n_samples = t_seq.size(0)
    batch_size = min(512, n_samples)
    archs = ["mlp", "conv", "gru"]
    bundle = []

    for i, seed in enumerate(seeds):
        set_seed(seed)
        arch = archs[i % 3]
        model = make_nn_v2(arch, dropout=0.18).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=3.5e-3, weight_decay=2e-3)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-4)
        model.train()
        for _ in range(epochs):
            perm = torch.randperm(n_samples, device=device)
            for st in range(0, n_samples, batch_size):
                bi = perm[st : st + batch_size]
                opt.zero_grad(set_to_none=True)
                pred = model(t_seq[bi], t_hp[bi], t_meta[bi])
                ape = torch.abs(pred - t_rt[bi]) / torch.clamp(t_rt[bi], min=0.06)
                win_mape = (ape * t_hm[bi]).sum(dim=1) / torch.clamp(t_hm[bi].sum(dim=1), min=1.0)
                loss = (win_mape * t_w[bi]).sum() / torch.clamp(t_w[bi].sum(), min=1e-6)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.5)
                opt.step()
            sched.step()
        model.eval()
        bundle.append({"arch": arch, "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()}})
    return bundle


def predict_neural_from_bundle(bundle: list, records: list, context: dict | None = None, device: str | None = None) -> dict:
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    models = []
    for item in bundle:
        m = make_nn_v2(item["arch"], dropout=0.0).to(device)
        m.load_state_dict(item["state_dict"])
        m.eval()
        models.append(m)

    sid_to_grp = infer_groups(records, context)
    grp_to_recs = {}
    for r in records:
        grp_to_recs.setdefault(sid_to_grp[str(r["series_id"])], []).append(r)
    preds = {}
    with torch.no_grad():
        for gid, grecs in grp_to_recs.items():
            raw_dict = {str(r["series_id"]): np.asarray([float(v) for v in r["y"] if v is not None], dtype=np.float64) for r in grecs}
            s_dict = {str(r["series_id"]): int(r.get("season_length", 1) or 1) for r in grecs}
            horizons = {str(r["series_id"]): int(r["horizon"]) for r in grecs}
            wf = extract_neural_group(raw_dict, s_dict, back_offset=0, target_horizons=horizons)
            for r in grecs:
                sid = str(r["series_id"])
                H = int(r["horizon"])
                if sid in wf:
                    anc, seq, hp, meta = wf[sid]
                    ts = torch.tensor(seq[None], device=device)
                    thp = torch.tensor(hp[None], device=device)
                    tm = torch.tensor(meta[None], device=device)
                    lr_list = [torch.log(torch.clamp(m(ts, thp, tm)[0, :H], min=1e-4)).cpu().numpy() for m in models]
                    preds[sid] = anc * np.exp(np.mean(lr_list, axis=0))
                else:
                    y_arr = raw_dict[sid]
                    preds[sid] = np.full(H, float(np.median(y_arr[-min(len(y_arr), 6):])) if len(y_arr) else 0.0)
    return preds
