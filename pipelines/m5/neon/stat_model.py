import numpy as np
import pandas as pd
from scipy import sparse


def get_snap_matrix(meta, cal, cal_state_keys, n_days):
    """Return (N_series, n_days) binary SNAP indicator dynamically mapped from calendar_state_keys."""
    n_series = len(meta)
    snap_mat = np.zeros((n_series, n_days), dtype=np.float32)
    states = meta['state_id'].values
    unique_states = np.unique(states)
    state_to_col = {}
    for st in unique_states:
        if st in cal_state_keys and cal_state_keys[st] in cal.columns:
            state_to_col[st] = cal_state_keys[st]
        else:
            cand = f'snap_{st}'
            if cand in cal.columns:
                state_to_col[st] = cand
    for st, col in state_to_col.items():
        mask = (states == st)
        snap_mat[mask] = cal[col].iloc[:n_days].values.astype(np.float32)
    return snap_mat


def _sp_group_sum(arr, codes, n_groups):
    N = arr.shape[0]
    G = sparse.csr_matrix(
        (np.ones(N, dtype=np.float32), (codes, np.arange(N, dtype=np.int32))),
        shape=(n_groups, N), dtype=np.float32
    )
    return np.asarray(G @ arr, dtype=np.float64)


def _sp_group_mean_1d(arr, codes, n_groups):
    cnt = np.maximum(np.bincount(codes, minlength=n_groups).astype(np.float64), 1.0)
    return np.bincount(codes, weights=arr, minlength=n_groups).astype(np.float64) / cnt


def fit_predict_statistical(Y_train, meta, cal, cal_state_keys, P_all=None, horizon=28):
    """
    Upgraded Hierarchical Multiplicative Statistical Forecaster v2.
    """
    N, T = Y_train.shape
    H = horizon

    sdc, _ = pd.factorize(meta['store_id'].astype(str).values + '_' + meta['dept_id'].astype(str).values, sort=False)
    nsd = int(sdc.max()) + 1
    ic, _ = pd.factorize(meta['item_id'].values, sort=False)
    ni = int(ic.max()) + 1

    cal_sub = cal.iloc[:T + H]
    dates = pd.to_datetime(cal_sub['date'])
    wday_all = (cal_sub['wday'].values - 1).astype(np.int32)
    dom_all = (dates.dt.day.values - 1).astype(np.int32)
    doy_all = (dates.dt.dayofyear.values - 1).astype(np.int32)
    ev1_str = cal_sub['event_name_1'].fillna('NONE').values
    ev2_str = cal_sub['event_name_2'].fillna('NONE').values
    all_ev = sorted(set(ev1_str) | set(ev2_str))
    ev_map = {e: i for i, e in enumerate(all_ev)}
    ev1_all = np.array([ev_map[e] for e in ev1_str], dtype=np.int32)
    ev2_all = np.array([ev_map[e] for e in ev2_str], dtype=np.int32)
    none_i = ev_map['NONE']
    n_ev = len(all_ev)
    is_xmas_all = ((ev1_str == 'Christmas') | (ev2_str == 'Christmas'))

    snap_all = get_snap_matrix(meta, cal, cal_state_keys, T + H)
    sd_rep = np.array([np.argmax(sdc == g) for g in range(nsd)], dtype=np.int32)
    sd_snap_all = snap_all[sd_rep].astype(np.float64)

    win = min(T, 1095)
    t_s = T - win
    Y_sd_all = _sp_group_sum(Y_train.astype(np.float32), sdc, nsd)
    Y_sd_win = Y_sd_all[:, t_s:]
    sd_snap_w = sd_snap_all[:, t_s:T]
    sd_snap_te = sd_snap_all[:, T:T + H]

    wd_tr, wd_w, wd_te = wday_all[:T], wday_all[t_s:T], wday_all[T:T + H]
    dm_tr, dm_w, dm_te = dom_all[:T], dom_all[t_s:T], dom_all[T:T + H]
    dy_tr, dy_te = doy_all[:T], doy_all[T:T + H]
    ev1_tr, ev1_w, ev1_te = ev1_all[:T], ev1_all[t_s:T], ev1_all[T:T + H]
    ev2_tr, ev2_w, ev2_te = ev2_all[:T], ev2_all[t_s:T], ev2_all[T:T + H]
    not_xmas = ~is_xmas_all[t_s:T]

    w_time = np.exp(np.linspace(-1.0, 0.0, win))
    cs = np.cumsum(np.pad(Y_sd_win, ((0, 0), (14, 14)), mode='edge'), axis=1)
    trend_sd = np.maximum((cs[:, 28:] - cs[:, :-28]) / 28.0, 1e-3)[:, :win]
    ratio = Y_sd_win / trend_sd

    f_wday = np.ones((nsd, 7), dtype=np.float64)
    f_snap = np.ones((nsd, 2), dtype=np.float64)
    f_dom = np.ones((nsd, 31), dtype=np.float64)
    f_ev = np.ones((nsd, n_ev), dtype=np.float64)
    f_ev_n1 = np.ones((nsd, n_ev), dtype=np.float64)

    ev1_next_w = np.full(win, none_i, dtype=np.int32)
    ev1_next_w[:-1] = ev1_w[1:]

    for _ in range(4):
        cur = f_snap[np.arange(nsd)[:, None], sd_snap_w.astype(np.int32)] * f_dom[:, dm_w] * f_ev[:, ev1_w] * f_ev_n1[:, ev1_next_w]
        res = ratio / np.maximum(cur, 1e-3)
        for wd in range(7):
            m = (wd_w == wd) & not_xmas
            if m.any():
                wt = w_time[m]
                f_wday[:, wd] = (res[:, m] * wt[None, :]).sum(axis=1) / wt.sum()
        f_wday /= f_wday.mean(axis=1, keepdims=True)

        cur = f_wday[:, wd_w] * f_dom[:, dm_w] * f_ev[:, ev1_w] * f_ev_n1[:, ev1_next_w]
        res = ratio / np.maximum(cur, 1e-3)
        for s_v in (0, 1):
            for g in range(nsd):
                m = (sd_snap_w[g] == s_v) & not_xmas
                if m.any():
                    wt = w_time[m]
                    f_snap[g, s_v] = (res[g, m] * wt).sum() / wt.sum()
        ms = f_snap[np.arange(nsd)[:, None], sd_snap_w.astype(np.int32)].mean(axis=1, keepdims=True)
        f_snap /= np.maximum(ms, 1e-3)

        cur = f_wday[:, wd_w] * f_snap[np.arange(nsd)[:, None], sd_snap_w.astype(np.int32)] * f_ev[:, ev1_w] * f_ev_n1[:, ev1_next_w]
        res = ratio / np.maximum(cur, 1e-3)
        for dm in range(31):
            m = (dm_w == dm) & not_xmas
            if m.any():
                wt = w_time[m]
                f_dom[:, dm] = ((res[:, m] * wt[None, :]).sum(axis=1) + 5.0) / (wt.sum() + 5.0)
        f_dom /= f_dom.mean(axis=1, keepdims=True)

        cur = f_wday[:, wd_w] * f_snap[np.arange(nsd)[:, None], sd_snap_w.astype(np.int32)] * f_dom[:, dm_w]
        res = ratio / np.maximum(cur, 1e-3)
        f_ev[:] = 1.0
        f_ev_n1[:] = 1.0
        for ei in range(n_ev):
            if ei == none_i:
                continue
            m = (ev1_w == ei) | (ev2_w == ei)
            if m.any():
                wt = w_time[m]
                f_ev[:, ei] = np.clip(((res[:, m] * wt[None, :]).sum(axis=1) + 1.8) / (wt.sum() + 1.8), 0.05, 1.8)
            mn = (ev1_next_w == ei) & not_xmas
            if mn.any():
                wt = w_time[mn]
                f_ev_n1[:, ei] = np.clip(((res[:, mn] * wt[None, :]).sum(axis=1) + 2.5) / (wt.sum() + 2.5), 0.6, 1.5)

    ev1_next_tr = np.full(T, none_i, dtype=np.int32); ev1_next_tr[:-1] = ev1_tr[1:]
    ev1_next_te = np.full(H, none_i, dtype=np.int32)
    ev1_next_te[:-1] = ev1_te[1:]
    if T + H < len(cal):
        nxt_str = cal['event_name_1'].fillna('NONE').iloc[T + H]
        ev1_next_te[-1] = ev_map.get(nxt_str, none_i)

    def cal_mult(wd_a, dm_a, sn_a, e1_a, e2_a, en1_a):
        return np.maximum(
            f_wday[:, wd_a]
            * f_snap[np.arange(nsd)[:, None], sn_a.astype(np.int32)]
            * f_dom[:, dm_a]
            * f_ev[:, e1_a] * f_ev[:, e2_a] * f_ev_n1[:, en1_a],
            0.05
        )

    cm_tr = cal_mult(wd_tr, dm_tr, sd_snap_all[:, :T], ev1_tr, ev2_tr, ev1_next_tr)
    cm_te = cal_mult(wd_te, dm_te, sd_snap_te, ev1_te, ev2_te, ev1_next_te)

    Y_sd_des = Y_sd_all / cm_tr

    if T >= 400:
        r_tr = 2.0 * np.pi * dy_tr / 365.25
        r_te = 2.0 * np.pi * dy_te / 365.25
        Xf_tr = np.column_stack([np.ones(T)] + [fn(k * r_tr) for k in range(1, 5) for fn in (np.sin, np.cos)])
        Xf_te = np.column_stack([np.ones(H)] + [fn(k * r_te) for k in range(1, 5) for fn in (np.sin, np.cos)])
        k365 = np.ones(365) / 365.0
        reg = np.diag([0.0] + [25.0] * 8)
        XtX_inv = np.linalg.inv(Xf_tr.T @ Xf_tr + reg)
        ann_tr = np.ones((nsd, T), dtype=np.float64)
        ann_te = np.ones((nsd, H), dtype=np.float64)
        for g in range(nsd):
            pad = np.pad(Y_sd_des[g], (182, 182), mode='edge')
            lt = np.maximum(np.convolve(pad, k365, mode='valid'), 1e-3)
            ra = np.clip(Y_sd_des[g] / lt, 0.3, 2.5)
            beta = XtX_inv @ (Xf_tr.T @ ra)
            ann_tr[g] = np.clip(Xf_tr @ beta, 0.65, 1.5)
            ann_te[g] = np.clip(Xf_te @ beta, 0.65, 1.5)
    else:
        ann_tr = np.ones((nsd, T), dtype=np.float64)
        ann_te = np.ones((nsd, H), dtype=np.float64)

    fm_tr = cm_tr * ann_tr
    fm_te = cm_te * ann_te

    Y_sd_clean = Y_sd_all / fm_tr
    sd_lvl = np.zeros(nsd, dtype=np.float64)
    for w_l, a in [(14, 0.12), (28, 0.43), (56, 0.28), (112, 0.17)]:
        w = min(T, w_l)
        sd_lvl += a * Y_sd_clean[:, -w:].mean(axis=1)
    sd_fc = sd_lvl[:, None] * fm_te

    Y_f = Y_train.astype(np.float64)
    Y_b_clean = Y_f / np.maximum(fm_tr[sdc], 0.05)

    base_b = np.zeros(N, dtype=np.float64)
    for w_l, wt in [(14, 0.14), (28, 0.34), (56, 0.26), (112, 0.16), (224, 0.10)]:
        w = min(T, w_l)
        base_b += wt * Y_b_clean[:, -w:].mean(axis=1)

    item_m28 = _sp_group_mean_1d(Y_b_clean[:, -min(T, 28):].mean(axis=1), ic, ni)[ic]
    item_m112 = _sp_group_mean_1d(Y_b_clean[:, -min(T, 112):].mean(axis=1), ic, ni)[ic]
    item_mom = np.clip((item_m28 + 0.15) / (item_m112 + 0.15), 0.75, 1.35)
    base_b = base_b * (0.85 + 0.15 * item_mom)

    if P_all is not None:
        P_te = P_all[:, T:T + H]
        P_28 = P_all[:, max(0, T - 28):T]
        p_fallback = np.nan_to_num(P_te[:, :1], nan=1.0)
        p_m28 = np.nan_to_num(np.nanmean(np.where(np.isnan(P_28), p_fallback, P_28), axis=1), nan=1.0)
        p_te_c = np.where(np.isnan(P_te), p_m28[:, None], P_te)
        p_ratio = np.clip(p_te_c / np.maximum(p_m28[:, None], 0.01), 0.5, 2.0)
        price_mult = np.power(p_ratio, -0.7)
    else:
        price_mult = np.ones((N, H), dtype=np.float64)

    rev_nz = (Y_f[:, ::-1] > 0)
    tz = np.where(rev_nz.any(axis=1), rev_nz.argmax(axis=1), T).astype(np.float64)
    exp_z = base_b * tz
    oos_damp = np.clip(np.where(tz >= 6, np.exp(-0.10 * np.maximum(exp_z - 2.5, 0.0)), 1.0), 0.03, 1.0)
    base_b = base_b * oos_damp

    w_ib = min(T, 182)
    Y_rec = Y_b_clean[:, -w_ib:]
    wd_rec = wd_tr[-w_ib:]
    b_wd = np.ones((N, 7), dtype=np.float64)
    im = Y_rec.mean(axis=1) + 1e-6
    for wd in range(7):
        m = (wd_rec == wd)
        if m.any():
            b_wd[:, wd] = (Y_rec[:, m].sum(axis=1) + 35.0 * im) / (m.sum() + 35.0) / im
    b_wd /= b_wd.mean(axis=1, keepdims=True)
    b_wd = np.clip(b_wd, 0.55, 1.7)

    preds = base_b[:, None] * fm_te[sdc] * b_wd[:, wd_te] * price_mult

    pred_sd_sum = _sp_group_sum(preds.astype(np.float32), sdc, nsd)
    sc_fac = sd_fc / np.maximum(pred_sd_sum, 1e-6)
    preds = preds * sc_fac[sdc]
    return np.maximum(np.nan_to_num(preds, nan=0.0), 0.0).astype(np.float32)
