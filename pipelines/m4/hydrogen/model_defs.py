import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from numba import njit


@njit
def _ses_one(y):
    n = len(y)
    best_sse = 1e30
    best_l = y[-1]
    for a_i in range(1, 20):
        alpha = 0.05 * a_i
        l = y[0]
        sse = 0.0
        for t in range(1, n):
            err = y[t] - l
            sse += err * err
            l = alpha * y[t] + (1.0 - alpha) * l
        if sse < best_sse:
            best_sse = sse
            best_l = l
    return best_l


@njit
def _damped_holt_one(y, h):
    n = len(y)
    if n < 4:
        return np.full(h, y[-1], dtype=np.float64)
    best_sse = 1e30
    best_l = y[-1]
    best_b = 0.0
    best_phi = 0.9
    for alpha in (0.15, 0.35, 0.6, 0.85):
        for beta in (0.03, 0.1, 0.25):
            for phi in (0.8, 0.9, 0.96, 1.0):
                l = y[0]
                b = y[1] - y[0]
                sse = 0.0
                for t in range(1, n):
                    pred = l + phi * b
                    err = y[t] - pred
                    sse += err * err
                    l_new = alpha * y[t] + (1.0 - alpha) * pred
                    b = beta * (l_new - l) + (1.0 - beta) * phi * b
                    l = l_new
                if sse < best_sse:
                    best_sse = sse
                    best_l = l
                    best_b = b
                    best_phi = phi
    out = np.empty(h, dtype=np.float64)
    phi_sum = 0.0
    p = best_phi
    for i in range(h):
        phi_sum += p
        out[i] = max(1e-3, best_l + phi_sum * best_b)
        p *= best_phi
    return out


@njit
def _theta_one(y, h):
    n = len(y)
    if n < 3:
        return np.full(h, y[-1], dtype=np.float64)
    xm = 0.5 * (n - 1.0)
    ym = 0.0
    for i in range(n):
        ym += y[i]
    ym /= n
    num = 0.0
    den = 0.0
    for i in range(n):
        dx = i - xm
        num += dx * (y[i] - ym)
        den += dx * dx
    slope = num / den if den > 0 else 0.0
    best_sse = 1e30
    best_l = y[-1]
    best_a = 0.2
    for a_i in range(1, 20):
        alpha = 0.05 * a_i
        l = y[0]
        sse = 0.0
        for t in range(1, n):
            err = y[t] - l
            sse += err * err
            l = alpha * y[t] + (1.0 - alpha) * l
        if sse < best_sse:
            best_sse = sse
            best_l = l
            best_a = alpha
    out = np.empty(h, dtype=np.float64)
    for k in range(1, h + 1):
        out[k - 1] = max(1e-3, best_l + 0.5 * slope * (k - 1.0 + 1.0 / best_a))
    return out


@njit
def _slope(arr):
    n = len(arr)
    if n < 2:
        return 0.0
    xm = 0.5 * (n - 1.0)
    ym = 0.0
    for i in range(n):
        ym += arr[i]
    ym /= n
    num = 0.0
    den = 0.0
    for i in range(n):
        dx = i - xm
        num += dx * (arr[i] - ym)
        den += dx * dx
    return num / den if den > 0 else 0.0


@njit
def _acf_lag(y, lag):
    n = len(y)
    if n <= lag + 2:
        return 0.0
    ym = 0.0
    for i in range(n):
        ym += y[i]
    ym /= n
    num = 0.0
    den = 0.0
    for i in range(n):
        d = y[i] - ym
        den += d * d
        if i >= lag:
            num += d * (y[i - lag] - ym)
    return num / den if den > 1e-12 else 0.0


@njit
def _classical_sidx(y, m):
    n = len(y)
    if m <= 1 or n < 2 * m:
        return np.ones(max(1, m), dtype=np.float64), False
    r_m = _acf_lag(y, m)
    r_sq = 0.0
    for k in range(1, m):
        rk = _acf_lag(y, k)
        r_sq += rk * rk
    se = np.sqrt((1.0 + 2.0 * r_sq) / n)
    if abs(r_m) <= 1.645 * se:
        return np.ones(m, dtype=np.float64), False
    cs = np.zeros(n + 1, dtype=np.float64)
    for i in range(n):
        cs[i + 1] = cs[i] + y[i]
    half = m // 2
    sums = np.zeros(m, dtype=np.float64)
    cnts = np.zeros(m, dtype=np.float64)
    if m % 2 == 0:
        for i in range(half, n - half):
            ma1 = (cs[i + half] - cs[i - half]) / m
            ma2 = (cs[i + half + 1] - cs[i - half + 1]) / m
            tr = 0.5 * (ma1 + ma2)
            r = y[i] / tr if tr > 0 else 1.0
            k = i % m
            sums[k] += r
            cnts[k] += 1.0
    else:
        for i in range(half, n - half):
            tr = (cs[i + half + 1] - cs[i - half]) / m
            r = y[i] / tr if tr > 0 else 1.0
            k = i % m
            sums[k] += r
            cnts[k] += 1.0
    s_idx = np.ones(m, dtype=np.float64)
    tot = 0.0
    for k in range(m):
        if cnts[k] > 0:
            s_idx[k] = sums[k] / cnts[k]
        tot += s_idx[k]
    mean_s = tot / m
    if mean_s > 0:
        for k in range(m):
            s_idx[k] = max(1e-4, s_idx[k] / mean_s)
    return s_idx, True


@njit
def compute_series_horizon_features(y_full, H, M, cat_id):
    """Returns (H, 38) float32 feature array, anchor float64, and comb_pred (H,) float64."""
    n = len(y_full)
    y = y_full[-min(n, 600):]
    ny = len(y)
    anc_w = M if M > 1 else 1
    anchor = 0.0
    k_anc = min(ny, anc_w)
    for i in range(ny - k_anc, ny):
        anchor += y[i]
    anchor = max(1e-3, anchor / k_anc)
    last_val = max(1e-3, y[-1])

    md = 0.0
    if n > M:
        for i in range(M, n):
            md += abs(y_full[i] - y_full[i - M])
        md /= (n - M)
    if md <= 0:
        md = 1e-3

    s_idx, is_seas = _classical_sidx(y, M)
    if is_seas:
        des = np.empty(ny, dtype=np.float64)
        for i in range(ny):
            des[i] = y[i] / s_idx[i % M]
    else:
        des = y

    ses_l = _ses_one(des)
    dh_f = _damped_holt_one(des, H)
    th_f = _theta_one(des, H)

    log_y = np.log(np.maximum(y, 1e-3) / anchor)
    acf1 = _acf_lag(y, 1)
    acfm = _acf_lag(y, M) if M > 1 else _acf_lag(y, 2)
    sl_6 = _slope(log_y[-min(ny, 6):])
    sl_12 = _slope(log_y[-min(ny, 12):])
    sl_24 = _slope(log_y[-min(ny, 24):])
    sl_all = _slope(log_y[-min(ny, 60):])

    m_3 = np.mean(log_y[-min(ny, 3):])
    m_6 = np.mean(log_y[-min(ny, 6):])
    m_12 = np.mean(log_y[-min(ny, 12):])
    m_24 = np.mean(log_y[-min(ny, 24):])
    std_6 = np.std(log_y[-min(ny, 6):])
    std_12 = np.std(log_y[-min(ny, 12):])
    std_24 = np.std(log_y[-min(ny, 24):])
    mn_12 = np.min(log_y[-min(ny, 12):])
    mx_12 = np.max(log_y[-min(ny, 12):])
    mn_24 = np.min(log_y[-min(ny, 24):])
    mx_24 = np.max(log_y[-min(ny, 24):])

    out = np.empty((H, 38), dtype=np.float32)
    comb_pred = np.empty(H, dtype=np.float64)
    for h_i in range(H):
        h = h_i + 1
        s_f = s_idx[(ny + h_i) % M] if is_seas else 1.0
        p_ses = max(1e-3, ses_l * s_f)
        p_dh = max(1e-3, dh_f[h_i] * s_f)
        p_th = max(1e-3, th_f[h_i] * s_f)
        p_comb = 0.25 * p_ses + 0.45 * p_dh + 0.30 * p_th
        comb_pred[h_i] = p_comb

        if M > 1:
            steps_back = M - (h_i % M)
            idx1 = ny - steps_back
            idx2 = ny - steps_back - M
            ss1 = log_y[idx1] if idx1 >= 0 else 0.0
            ss2 = log_y[idx2] if idx2 >= 0 else ss1
        else:
            ss1 = log_y[-1]
            ss2 = log_y[-2] if ny >= 2 else ss1

        row = out[h_i]
        row[0] = h
        row[1] = h / H
        row[2] = cat_id
        row[3] = np.log1p(n)
        row[4] = np.log1p(anchor)
        row[5] = np.log(last_val / anchor)
        row[6] = np.log1p(md / anchor)
        row[7] = 1.0 if is_seas else 0.0
        row[8] = np.log(s_f)
        row[9] = np.log(p_ses / anchor)
        row[10] = np.log(p_dh / anchor)
        row[11] = np.log(p_th / anchor)
        row[12] = np.log(p_comb / anchor)
        row[13] = ss1
        row[14] = ss2
        row[15] = ss1 - ss2
        row[16] = acf1
        row[17] = acfm
        row[18] = sl_6
        row[19] = sl_12
        row[20] = sl_24
        row[21] = sl_all
        row[22] = m_3
        row[23] = m_6
        row[24] = m_12
        row[25] = m_24
        row[26] = std_6
        row[27] = std_12
        row[28] = std_24
        row[29] = mn_12
        row[30] = mx_12
        row[31] = mn_24
        row[32] = mx_24
        for l_k in range(5):
            idx_l = ny - 1 - l_k
            row[33 + l_k] = log_y[idx_l] if idx_l >= 0 else log_y[0]
    return out, anchor, comb_pred


class NBeatsBlock(nn.Module):
    def __init__(self, in_dim, hidden, L, H, dropout=0.05):
        super().__init__()
        self.fc = nn.Sequential(
            nn.Linear(in_dim, hidden), nn.SiLU(), nn.Dropout(dropout),
            nn.Linear(hidden, hidden), nn.SiLU(), nn.Dropout(dropout),
            nn.Linear(hidden, hidden), nn.SiLU(),
        )
        self.backcast = nn.Linear(hidden, L)
        self.forecast = nn.Linear(hidden, H)

    def forward(self, x, ctx):
        h = self.fc(torch.cat([x, ctx], dim=-1))
        return self.backcast(h), self.forecast(h)


class NBeatsNet(nn.Module):
    def __init__(self, L, H, n_cats, hidden=384, n_blocks=6):
        super().__init__()
        self.cat_emb = nn.Embedding(n_cats, 8)
        ctx_dim = L + 8 + 3
        self.blocks = nn.ModuleList([NBeatsBlock(L + ctx_dim, hidden, L, H) for _ in range(n_blocks)])

    def forward(self, x_raw, mask, anchor, mase_d, cid):
        anc = torch.clamp(anchor.unsqueeze(1), min=1e-3)
        x_log = torch.log(torch.clamp(x_raw, min=1e-3) / anc)
        scale_f = torch.stack([
            torch.log1p(anchor),
            torch.std(x_log, dim=1),
            torch.log1p(mase_d / torch.clamp(anchor, min=1e-3)),
        ], dim=1)
        ctx = torch.cat([mask, self.cat_emb(cid), scale_f], dim=1)
        res = x_log
        f_sum = 0.0
        for blk in self.blocks:
            b, f = blk(res, ctx)
            res = res - b
            f_sum = f_sum + f
        return anc * torch.exp(torch.clamp(f_sum, -3.5, 3.5))


class NHitsStack(nn.Module):
    def __init__(self, L, H, pool_k, hidden, ctx_dim, n_knots):
        super().__init__()
        self.pool_k = pool_k
        L_p = L // pool_k if pool_k > 1 else L
        self.H = H
        in_dim = L_p * 2 + ctx_dim
        self.mlp = nn.Sequential(
            nn.Linear(in_dim, hidden), nn.SiLU(), nn.Dropout(0.08),
            nn.Linear(hidden, hidden), nn.SiLU(), nn.Dropout(0.08),
            nn.Linear(hidden, hidden), nn.SiLU(),
        )
        self.back = nn.Linear(hidden, L)
        self.fore = nn.Linear(hidden, n_knots)
        self.n_knots = n_knots

    def forward(self, x_res, yoy, ctx):
        if self.pool_k > 1:
            xp = F.avg_pool1d(x_res.unsqueeze(1), kernel_size=self.pool_k, stride=self.pool_k).squeeze(1)
            yp = F.avg_pool1d(yoy.unsqueeze(1), kernel_size=self.pool_k, stride=self.pool_k).squeeze(1)
        else:
            xp = x_res
            yp = yoy
        h = self.mlp(torch.cat([xp, yp, ctx], dim=1))
        b = self.back(h)
        f_knots = self.fore(h)
        if self.n_knots == self.H:
            f = f_knots
        else:
            f = F.interpolate(f_knots.unsqueeze(1), size=self.H, mode="linear", align_corners=True).squeeze(1)
        return b, f


class NHitsNet(nn.Module):
    def __init__(self, L, H, M, n_cats, hidden=384):
        super().__init__()
        self.M = M
        self.cat_emb = nn.Embedding(n_cats, 8)
        ctx_dim = L + 8 + 4
        if M >= 12:
            pool_cfg = [(12, max(3, H // 6)), (3, max(6, H // 2)), (1, H), (1, H)]
        elif M >= 4:
            pool_cfg = [(4, max(3, H // 3)), (2, max(4, H // 2)), (1, H), (1, H)]
        else:
            pool_cfg = [(4, max(2, H // 2)), (2, H), (1, H), (1, H)]
        self.stacks = nn.ModuleList([NHitsStack(L, H, pk, hidden, ctx_dim, nk) for pk, nk in pool_cfg])

    def forward(self, x_raw, mask, anchor, mase_d, cid):
        anc = torch.clamp(anchor.unsqueeze(1), min=1e-3)
        x_log = torch.log(torch.clamp(x_raw, min=1e-3) / anc)
        yoy = torch.zeros_like(x_log)
        m_step = max(1, self.M)
        if x_log.shape[1] > m_step:
            yoy[:, m_step:] = x_log[:, m_step:] - x_log[:, :-m_step]
        scale_f = torch.stack([
            torch.log1p(anchor),
            x_log[:, -1],
            torch.std(x_log, dim=1),
            torch.log1p(mase_d / torch.clamp(anchor, min=1e-3)),
        ], dim=1)
        ctx = torch.cat([mask, self.cat_emb(cid), scale_f], dim=1)
        res = x_log
        f_sum = 0.0
        for st in self.stacks:
            b, f = st(res, yoy, ctx)
            res = res - b
            f_sum = f_sum + f
        return anc * torch.exp(torch.clamp(f_sum, -3.5, 3.5))


class StatResNet(nn.Module):
    def __init__(self, L, H, stat_dim, n_cats, hidden=512):
        super().__init__()
        self.H = H
        self.cat_emb = nn.Embedding(n_cats, 8)
        in_dim = L * 2 + stat_dim + 8
        self.in_proj = nn.Sequential(nn.Linear(in_dim, hidden), nn.SiLU())
        self.blocks = nn.ModuleList([
            nn.Sequential(
                nn.LayerNorm(hidden),
                nn.Linear(hidden, hidden),
                nn.SiLU(),
                nn.Dropout(0.1),
                nn.Linear(hidden, hidden),
            ) for _ in range(4)
        ])
        self.head = nn.Sequential(nn.LayerNorm(hidden), nn.SiLU(), nn.Linear(hidden, H))

    def forward(self, x_raw, mask, stat_f, anchor, cid):
        anc = torch.clamp(anchor.unsqueeze(1), min=1e-3)
        x_log = torch.log(torch.clamp(x_raw, min=1e-3) / anc)
        comb_log = stat_f[:, 4 : 5 * self.H : 5]
        h = self.in_proj(torch.cat([x_log, mask, stat_f, self.cat_emb(cid)], dim=1))
        for blk in self.blocks:
            h = h + blk(h)
        delta = self.head(h)
        return anc * torch.exp(torch.clamp(comb_log + delta, -3.5, 3.5))
