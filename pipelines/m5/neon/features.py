import numpy as np
import pandas as pd
from stat_model import get_snap_matrix


def precompute_static_hierarchy(meta):
    """Factorize hierarchy groups dynamically from meta (no hardcoded IDs)."""
    h = {}
    h['item_codes'], _ = pd.factorize(meta['item_id'].values, sort=False)
    h['dept_codes'], _ = pd.factorize(meta['dept_id'].values, sort=False)
    h['cat_codes'], _ = pd.factorize(meta['cat_id'].values, sort=False)
    h['store_codes'], _ = pd.factorize(meta['store_id'].values, sort=False)
    h['state_codes'], _ = pd.factorize(meta['state_id'].values, sort=False)
    h['sd_codes'], _ = pd.factorize(
        meta['store_id'].astype(str).values + '_' + meta['dept_id'].astype(str).values, sort=False
    )
    h['istate_codes'], _ = pd.factorize(
        meta['item_id'].astype(str).values + '_' + meta['state_id'].astype(str).values, sort=False
    )
    h['sc_codes'], _ = pd.factorize(
        meta['store_id'].astype(str).values + '_' + meta['cat_id'].astype(str).values, sort=False
    )
    h['n_item'] = int(h['item_codes'].max()) + 1
    h['n_dept'] = int(h['dept_codes'].max()) + 1
    h['n_cat'] = int(h['cat_codes'].max()) + 1
    h['n_store'] = int(h['store_codes'].max()) + 1
    h['n_state'] = int(h['state_codes'].max()) + 1
    h['n_sd'] = int(h['sd_codes'].max()) + 1
    h['n_istate'] = int(h['istate_codes'].max()) + 1
    h['n_sc'] = int(h['sc_codes'].max()) + 1
    return h


def precompute_calendar_arrays(cal, n_days):
    """Extract numeric calendar arrays up to n_days."""
    sub = cal.iloc[:n_days]
    dates = pd.to_datetime(sub['date'])
    wday = (sub['wday'].values - 1).astype(np.int32)  # 0..6
    dom = (dates.dt.day.values - 1).astype(np.int32)  # 0..30
    doy = (dates.dt.dayofyear.values - 1).astype(np.int32)  # 0..365
    month = (dates.dt.month.values - 1).astype(np.int32)  # 0..11

    ev1 = sub['event_name_1'].fillna('NONE').values
    ev2 = sub['event_name_2'].fillna('NONE').values
    et1 = sub['event_type_1'].fillna('NONE').values
    et2 = sub['event_type_2'].fillna('NONE').values

    ev_type_map = {'NONE': 0, 'Cultural': 1, 'National': 2, 'Religious': 3, 'Sporting': 4}
    et1_code = np.array([ev_type_map.get(x, 0) for x in et1], dtype=np.int32)
    et2_code = np.array([ev_type_map.get(x, 0) for x in et2], dtype=np.int32)
    has_ev = ((ev1 != 'NONE') | (ev2 != 'NONE')).astype(np.float32)
    is_xmas = ((ev1 == 'Christmas') | (ev2 == 'Christmas')).astype(np.float32)

    # Event lead/lag indicators (pre-holiday shopping is huge in retail)
    ev_next1 = np.zeros(n_days, dtype=np.float32)
    ev_next1[:-1] = has_ev[1:]
    ev_next2 = np.zeros(n_days, dtype=np.float32)
    ev_next2[:-2] = has_ev[2:]
    ev_prev1 = np.zeros(n_days, dtype=np.float32)
    ev_prev1[1:] = has_ev[:-1]

    # Map unique event names to integer IDs
    all_ev_names = sorted(set(ev1) | set(ev2))
    ev_to_idx = {e: i for i, e in enumerate(all_ev_names)}
    ev1_idx = np.array([ev_to_idx[e] for e in ev1], dtype=np.int32)
    ev2_idx = np.array([ev_to_idx[e] for e in ev2], dtype=np.int32)

    return {
        'wday': wday,
        'dom': dom,
        'doy': doy,
        'month': month,
        'ev1_idx': ev1_idx,
        'ev2_idx': ev2_idx,
        'none_ev_idx': ev_to_idx['NONE'],
        'n_ev': len(all_ev_names),
        'et1_code': et1_code,
        'et2_code': et2_code,
        'has_ev': has_ev,
        'is_xmas': is_xmas,
        'ev_next1': ev_next1,
        'ev_next2': ev_next2,
        'ev_prev1': ev_prev1,
    }


from scipy import sparse

def _group_sum(arr, codes, n_groups):
    """Fast group sum along axis 0 for 1D or 2D array."""
    if arr.ndim == 1:
        return np.bincount(codes, weights=arr, minlength=n_groups).astype(np.float32)
    N = arr.shape[0]
    G = sparse.csr_matrix(
        (np.ones(N, dtype=np.float32), (codes, np.arange(N, dtype=np.int32))),
        shape=(n_groups, N), dtype=np.float32
    )
    return np.asarray(G @ arr, dtype=np.float32)


def _group_mean(arr, codes, n_groups):
    cnt = np.bincount(codes, minlength=n_groups).astype(np.float32)
    cnt = np.maximum(cnt, 1.0)
    s = _group_sum(arr, codes, n_groups)
    return s / (cnt if arr.ndim == 1 else cnt[:, None])


def _ewma_last(Y_win, alpha):
    """Compute final EWMA value along axis 1 for (N, W) matrix using weighted sum."""
    W = Y_win.shape[1]
    powers = np.arange(W - 1, -1, -1, dtype=np.float32)
    w = (1.0 - alpha) ** powers
    w /= w.sum()
    return (Y_win @ w).astype(np.float32)


FEATURE_NAMES = [
    # Target calendar (16)
    'h', 'wday', 'is_weekend', 'is_friday', 'dom', 'dom_sin', 'dom_cos',
    'is_payday_start', 'is_payday_mid', 'doy_sin1', 'doy_cos1', 'doy_sin2', 'doy_cos2',
    'month', 'has_ev', 'et1_code',
    'ev_next1', 'ev_next2', 'ev_prev1', 'is_xmas',
    # SNAP (4)
    'snap', 'snap_prev1', 'snap_next1', 'snap_roll7',
    # Price (9)
    'price', 'price_log', 'price_rel_28', 'price_rel_all', 'price_rel_max',
    'price_rel_dept', 'price_diff_1', 'price_cents', 'price_nunique_180',
    # Bottom snapshot means/stds/zeros/ewma/oos (23)
    'mean_7', 'mean_14', 'mean_28', 'mean_56', 'mean_112', 'mean_180', 'mean_365',
    'std_7', 'std_28', 'std_56', 'max_28',
    'zrate_7', 'zrate_28', 'zrate_56', 'zrate_180',
    'trailing_zeros', 'oos_ratio', 'mean_nz_28', 'mean_nz_112',
    'ewma_015', 'ewma_005', 'ewma_002',
    'release_age',
    # Bottom momentum ratios (3)
    'ratio_7_28', 'ratio_28_112', 'ratio_28_365',
    # Bottom target-weekday aligned lags (8)
    'lag_w1', 'lag_w2', 'lag_w3', 'lag_w4',
    'wday_mean_4', 'wday_mean_8', 'wday_mean_16', 'wday_ratio',
    # Bottom SNAP & YoY (6)
    'item_snap_ratio', 'yoy_same_day', 'yoy_win7', 'yoy_win28', 'yoy_ratio', 'stat_prior',
    # Cross-series item (L10) & item x state (L11) (9)
    'item_mean_7', 'item_mean_28', 'item_mean_112', 'item_ratio_7_28', 'item_ratio_28_112',
    'item_wday_mean_8', 'item_yoy_win7', 'item_yoy_ratio', 'store_share_in_item',
    'istate_mean_28', 'istate_wday_mean_8',
    # Store x dept (L9) & Dept (L5) dynamic causal context (13)
    'sd_mean_7', 'sd_mean_28', 'sd_mean_112', 'sd_ratio_28_112',
    'sd_wday_mult', 'sd_snap_mult', 'sd_dom_mult', 'sd_yoy_ratio',
    'sd_ev_lift', 'sd_ev_next1_lift', 'dept_snap_mult', 'dept_zero_rate', 'store_vol_share',
]


def build_origin_features(Y, P, snap_all, cal_arr, hier, t0, H=28):
    """
    Build (N * H, n_features) float32 feature matrix for forecast origin t0 (predicting t0..t0+H-1).
    Strictly causal: uses ONLY Y[:, :t0], P[:, :t0+H], snap_all[:, :t0+H], cal_arr[:t0+H].
    """
    N = Y.shape[0]
    Y_tr = Y[:, :t0]  # (N, t0)
    n_feat = len(FEATURE_NAMES)
    X = np.empty((N, H, n_feat), dtype=np.float32)

    # --- 1. Calendar features for target window t0..t0+H-1 ---
    wd_te = cal_arr['wday'][t0:t0 + H]
    dm_te = cal_arr['dom'][t0:t0 + H]
    dy_te = cal_arr['doy'][t0:t0 + H]
    mo_te = cal_arr['month'][t0:t0 + H]
    he_te = cal_arr['has_ev'][t0:t0 + H]
    et1_te = cal_arr['et1_code'][t0:t0 + H]
    en1_te = cal_arr['ev_next1'][t0:t0 + H]
    en2_te = cal_arr['ev_next2'][t0:t0 + H]
    ep1_te = cal_arr['ev_prev1'][t0:t0 + H]
    xm_te = cal_arr['is_xmas'][t0:t0 + H]

    h_arr = np.arange(1, H + 1, dtype=np.float32)
    is_wknd = ((wd_te == 0) | (wd_te == 1)).astype(np.float32)
    is_fri = (wd_te == 6).astype(np.float32)
    dom_rad = 2.0 * np.pi * dm_te / 31.0
    doy_rad = 2.0 * np.pi * dy_te / 365.25
    is_pay_start = (dm_te <= 2).astype(np.float32)
    is_pay_mid = ((dm_te >= 13) & (dm_te <= 15)).astype(np.float32)

    c = 0
    for arr_1d in [
        h_arr, wd_te.astype(np.float32), is_wknd, is_fri, dm_te.astype(np.float32),
        np.sin(dom_rad).astype(np.float32), np.cos(dom_rad).astype(np.float32),
        is_pay_start, is_pay_mid,
        np.sin(doy_rad).astype(np.float32), np.cos(doy_rad).astype(np.float32),
        np.sin(2.0 * doy_rad).astype(np.float32), np.cos(2.0 * doy_rad).astype(np.float32),
        mo_te.astype(np.float32), he_te, et1_te.astype(np.float32),
        en1_te, en2_te, ep1_te, xm_te,
    ]:
        X[:, :, c] = arr_1d[None, :]
        c += 1

    # --- 2. SNAP features (N, H) ---
    snap_te = snap_all[:, t0:t0 + H]
    snap_p1 = snap_all[:, t0 - 1:t0 + H - 1]
    snap_n1 = np.empty_like(snap_te)
    if t0 + H < snap_all.shape[1]:
        snap_n1[:, :] = snap_all[:, t0 + 1:t0 + H + 1]
    else:
        snap_n1[:, :-1] = snap_te[:, 1:]
        snap_n1[:, -1] = snap_te[:, -1]
    # Rolling 7-day snap centered on target day
    s_lo = max(0, t0 - 3)
    s_hi = min(snap_all.shape[1], t0 + H + 3)
    # Pad edges if needed
    pad_l = max(0, 3 - t0)
    pad_r = max(0, (t0 + H + 3) - snap_all.shape[1])
    sn_pad = np.pad(snap_all[:, s_lo:s_hi], ((0, 0), (pad_l, pad_r)), mode='edge')
    # Moving sum of width 7
    cs = np.cumsum(np.pad(sn_pad, ((0, 0), (1, 0))), axis=1)
    snap_roll7 = (cs[:, 7:7 + H] - cs[:, :H]) / 7.0

    X[:, :, c] = snap_te; c += 1
    X[:, :, c] = snap_p1; c += 1
    X[:, :, c] = snap_n1; c += 1
    X[:, :, c] = snap_roll7; c += 1

    # --- 3. Price features ---
    P_te = P[:, t0:t0 + H].copy()
    P_last = P[:, t0 - 1]
    # Fill any NaN in P_te with P_last or 0
    nan_te = np.isnan(P_te)
    if nan_te.any():
        fill_v = np.nan_to_num(P_last, nan=0.0)
        P_te = np.where(nan_te, fill_v[:, None], P_te)
    P_tr_28 = P[:, max(0, t0 - 28):t0]
    p_mean_28 = np.nanmean(np.where(np.isnan(P_tr_28), P_te[:, :1], P_tr_28), axis=1)
    P_tr_180 = P[:, max(0, t0 - 180):t0]
    p_mean_all = np.nanmean(np.where(np.isnan(P_tr_180), P_te[:, :1], P_tr_180), axis=1)
    p_max_all = np.nanmax(np.where(np.isnan(P_tr_180), P_te[:, :1], P_tr_180), axis=1)
    p_last_clean = np.where(np.isnan(P_last), P_te[:, 0], P_last)

    dept_p_mean = _group_mean(p_mean_28, hier['dept_codes'], hier['n_dept'])[hier['dept_codes']]
    # Price nunique in last 180d (approximate by counting weekly price changes)
    p_180_fill = np.where(np.isnan(P_tr_180), -1.0, P_tr_180)
    p_changes = (np.diff(p_180_fill, axis=1) != 0).sum(axis=1).astype(np.float32)

    X[:, :, c] = P_te; c += 1
    X[:, :, c] = np.log1p(np.maximum(P_te, 0.0)); c += 1
    X[:, :, c] = P_te / np.maximum(p_mean_28[:, None], 0.01); c += 1
    X[:, :, c] = P_te / np.maximum(p_mean_all[:, None], 0.01); c += 1
    X[:, :, c] = P_te / np.maximum(p_max_all[:, None], 0.01); c += 1
    X[:, :, c] = P_te / np.maximum(dept_p_mean[:, None], 0.01); c += 1
    X[:, :, c] = P_te - p_last_clean[:, None]; c += 1
    X[:, :, c] = np.round((P_te % 1.0) * 100.0); c += 1
    X[:, :, c] = p_changes[:, None]; c += 1

    # --- 4. Bottom snapshot rolling stats ---
    def _win(w):
        return Y_tr[:, max(0, t0 - w):t0]

    w7 = _win(7); w14 = _win(14); w28 = _win(28); w56 = _win(56)
    w112 = _win(112); w180 = _win(180); w365 = _win(365)

    m7 = w7.mean(axis=1)
    m14 = w14.mean(axis=1)
    m28 = w28.mean(axis=1)
    m56 = w56.mean(axis=1)
    m112 = w112.mean(axis=1)
    m180 = w180.mean(axis=1)
    m365 = w365.mean(axis=1)

    s7 = w7.std(axis=1)
    s28 = w28.std(axis=1)
    s56 = w56.std(axis=1)
    mx28 = w28.max(axis=1)

    z7 = (w7 == 0).mean(axis=1, dtype=np.float32)
    z28 = (w28 == 0).mean(axis=1, dtype=np.float32)
    z56 = (w56 == 0).mean(axis=1, dtype=np.float32)
    z180 = (w180 == 0).mean(axis=1, dtype=np.float32)

    # Trailing zeros (look back up to 180 days)
    rev_nz = (w180[:, ::-1] > 0)
    has_nz = rev_nz.any(axis=1)
    tz = np.where(has_nz, rev_nz.argmax(axis=1), w180.shape[1]).astype(np.float32)
    oos_ratio = tz * m56

    # Mean given non-zero (Croston demand size)
    nz28_cnt = np.maximum((w28 > 0).sum(axis=1), 1.0)
    mnz28 = w28.sum(axis=1) / nz28_cnt
    nz112_cnt = np.maximum((w112 > 0).sum(axis=1), 1.0)
    mnz112 = w112.sum(axis=1) / nz112_cnt

    ew15 = _ewma_last(w56, 0.15)
    ew05 = _ewma_last(w112, 0.05)
    ew02 = _ewma_last(w180, 0.02)

    # Release age: fraction of t0 since first non-zero sale
    nz_all = (Y_tr > 0)
    has_any_tr = nz_all.any(axis=1)
    first_nz = np.where(has_any_tr, nz_all.argmax(axis=1), t0)
    rel_age = ((t0 - first_nz) / max(float(t0), 1.0)).astype(np.float32)

    r_7_28 = (m7 + 0.05) / (m28 + 0.05)
    r_28_112 = (m28 + 0.05) / (m112 + 0.05)
    r_28_365 = (m28 + 0.05) / (m365 + 0.05)

    for arr_1d in [
        m7, m14, m28, m56, m112, m180, m365,
        s7, s28, s56, mx28,
        z7, z28, z56, z180,
        tz, oos_ratio, mnz28, mnz112,
        ew15, ew05, ew02, rel_age,
        r_7_28, r_28_112, r_28_365,
    ]:
        X[:, :, c] = arr_1d[:, None]
        c += 1

    # --- 5. Target-weekday aligned lags ---
    # For each h in 0..H-1, target day is t = t0 + h.
    # Most recent same weekday strictly before t0 is t0 - 7 + (h % 7)
    # Wait: verify! t - (t0 - 7 + (h % 7)) = h - (h % 7) + 7 = multiple of 7 >= 7!
    # And t0 - 7 + (h % 7) is in [t0 - 7, t0 - 1], strictly < t0!
    last_wd_idx = np.array([t0 - 7 + (h % 7) for h in range(H)], dtype=np.int32)
    lag_w1 = Y_tr[:, np.maximum(last_wd_idx, 0)]
    lag_w2 = Y_tr[:, np.maximum(last_wd_idx - 7, 0)]
    lag_w3 = Y_tr[:, np.maximum(last_wd_idx - 14, 0)]
    lag_w4 = Y_tr[:, np.maximum(last_wd_idx - 21, 0)]

    # Average over last 4, 8, 16 occurrences of each weekday (computed per 7 weekdays, indexed by h%7)
    wday_m4_7 = np.zeros((N, 7), dtype=np.float32)
    wday_m8_7 = np.zeros((N, 7), dtype=np.float32)
    wday_m16_7 = np.zeros((N, 7), dtype=np.float32)
    for d_off in range(7):
        idx_last = t0 - 7 + d_off
        idx4 = np.maximum(idx_last - 7 * np.arange(4), 0)
        idx8 = np.maximum(idx_last - 7 * np.arange(8), 0)
        idx16 = np.maximum(idx_last - 7 * np.arange(16), 0)
        wday_m4_7[:, d_off] = Y_tr[:, idx4].mean(axis=1)
        wday_m8_7[:, d_off] = Y_tr[:, idx8].mean(axis=1)
        wday_m16_7[:, d_off] = Y_tr[:, idx16].mean(axis=1)

    h_mod7 = np.arange(H) % 7
    wm4 = wday_m4_7[:, h_mod7]
    wm8 = wday_m8_7[:, h_mod7]
    wm16 = wday_m16_7[:, h_mod7]
    wd_ratio = (wm8 + 0.05) / (m56[:, None] + 0.05)

    X[:, :, c] = lag_w1; c += 1
    X[:, :, c] = lag_w2; c += 1
    X[:, :, c] = lag_w3; c += 1
    X[:, :, c] = lag_w4; c += 1
    X[:, :, c] = wm4; c += 1
    X[:, :, c] = wm8; c += 1
    X[:, :, c] = wm16; c += 1
    X[:, :, c] = wd_ratio; c += 1

    # --- 6. Bottom SNAP ratio & YoY features ---
    sn_180 = snap_all[:, max(0, t0 - 180):t0]
    sn1_sum = (w180 * sn_180).sum(axis=1)
    sn1_cnt = np.maximum(sn_180.sum(axis=1), 1.0)
    sn0_sum = (w180 * (1.0 - sn_180)).sum(axis=1)
    sn0_cnt = np.maximum((1.0 - sn_180).sum(axis=1), 1.0)
    item_snap_ratio = ((sn1_sum / sn1_cnt) + 0.05) / ((sn0_sum / sn0_cnt) + 0.05)

    # YoY features (364 days ago = exact same weekday 1 year ago!)
    if t0 >= 392:
        yoy_idx = np.arange(t0 - 364, t0 - 364 + H)
        yoy_same = Y_tr[:, yoy_idx]
        # 7-day window centered on yoy_idx
        yoy_w7 = np.empty((N, H), dtype=np.float32)
        for h_i in range(H):
            ti = t0 - 364 + h_i
            yoy_w7[:, h_i] = Y_tr[:, max(0, ti - 3):min(t0, ti + 4)].mean(axis=1)
        yoy_w28 = Y_tr[:, t0 - 364:t0 - 364 + H].mean(axis=1)
        yoy_prev28 = Y_tr[:, t0 - 364 - 28:t0 - 364].mean(axis=1)
        yoy_ratio = (yoy_w28 + 0.05) / (yoy_prev28 + 0.05)
    else:
        yoy_same = wm4
        yoy_w7 = m28[:, None] * np.ones((1, H), dtype=np.float32)
        yoy_w28 = m28
        yoy_ratio = np.ones(N, dtype=np.float32)

    # --- 7. Cross-series & Hierarchy Dynamic Context (needed also for stat_prior) ---
    ic = hier['item_codes']; ni = hier['n_item']
    isc = hier['istate_codes']; nis = hier['n_istate']
    sdc = hier['sd_codes']; nsd = hier['n_sd']
    dc = hier['dept_codes']; nd = hier['n_dept']
    sc = hier['store_codes']; nst = hier['n_store']

    # Item (L10) features
    item_m7 = _group_mean(m7, ic, ni)[ic]
    item_m28 = _group_mean(m28, ic, ni)[ic]
    item_m112 = _group_mean(m112, ic, ni)[ic]
    item_r_7_28 = (item_m7 + 0.05) / (item_m28 + 0.05)
    item_r_28_112 = (item_m28 + 0.05) / (item_m112 + 0.05)
    item_wm8_7 = _group_mean(wday_m8_7, ic, ni)[ic]
    item_wm8 = item_wm8_7[:, h_mod7]
    item_yoy_w7 = _group_mean(yoy_w7, ic, ni)[ic]
    item_yoy_w28 = _group_mean(yoy_w28, ic, ni)
    if t0 >= 392:
        item_yoy_p28 = _group_mean(yoy_prev28, ic, ni)
        item_yoy_ratio = ((item_yoy_w28 + 0.05) / (item_yoy_p28 + 0.05))[ic]
    else:
        item_yoy_ratio = np.ones(N, dtype=np.float32)
    store_share = (m28 + 1e-4) / (item_m28 * 10.0 + 1e-3)

    # Item x State (L11)
    istate_m28 = _group_mean(m28, isc, nis)[isc]
    istate_wm8 = _group_mean(wday_m8_7, isc, nis)[isc][:, h_mod7]

    # Store x Dept (L9) causal aggregate series
    win_sd = min(t0, 1095)
    Y_sd = _group_sum(Y_tr[:, t0 - win_sd:t0], sdc, nsd)  # (70, win_sd)
    sd_m7 = Y_sd[:, -min(win_sd, 7):].mean(axis=1)
    sd_m28 = Y_sd[:, -min(win_sd, 28):].mean(axis=1)
    sd_m112 = Y_sd[:, -min(win_sd, 112):].mean(axis=1)
    sd_r_28_112 = (sd_m28 + 1.0) / (sd_m112 + 1.0)

    # Store x Dept weekday multiplier (last 182 days)
    w_sd_cal = min(win_sd, 182)
    Y_sd_c = Y_sd[:, -w_sd_cal:]
    wd_c = cal_arr['wday'][t0 - w_sd_cal:t0]
    xm_c = cal_arr['is_xmas'][t0 - w_sd_cal:t0] == 0
    sd_wd_mult = np.ones((nsd, 7), dtype=np.float32)
    sd_c_mean = np.maximum(Y_sd_c[:, xm_c].mean(axis=1), 1e-3)
    for wd_i in range(7):
        m = (wd_c == wd_i) & xm_c
        if m.any():
            sd_wd_mult[:, wd_i] = Y_sd_c[:, m].mean(axis=1) / sd_c_mean
    sd_wd_mult /= np.maximum(sd_wd_mult.mean(axis=1, keepdims=True), 1e-3)
    sd_wd_te = sd_wd_mult[sdc][:, wd_te]

    # Store x Dept SNAP multiplier (last 365 days, deseasonalized by weekday)
    w_sd_sn = win_sd
    Y_sd_sn = Y_sd[:, -w_sd_sn:]
    wd_sn = cal_arr['wday'][t0 - w_sd_sn:t0]
    xm_sn = cal_arr['is_xmas'][t0 - w_sd_sn:t0] == 0
    Y_sd_des = Y_sd_sn / np.maximum(sd_wd_mult[:, wd_sn], 0.1)
    # Get one representative snap vector per sd group
    sd_rep_idx = np.zeros(nsd, dtype=np.int32)
    for g in range(nsd):
        sd_rep_idx[g] = np.argmax(sdc == g)
    sd_snap_tr = snap_all[sd_rep_idx, t0 - w_sd_sn:t0]
    sd_snap_m = np.ones((nsd, 2), dtype=np.float32)
    for g in range(nsd):
        m1 = (sd_snap_tr[g] > 0.5) & xm_sn
        m0 = (sd_snap_tr[g] <= 0.5) & xm_sn
        if m1.any() and m0.any():
            v1 = Y_sd_des[g, m1].mean()
            v0 = Y_sd_des[g, m0].mean()
            avg = (v1 * m1.sum() + v0 * m0.sum()) / (m1.sum() + m0.sum())
            sd_snap_m[g, 1] = v1 / max(avg, 1e-3)
            sd_snap_m[g, 0] = v0 / max(avg, 1e-3)
    sd_snap_te = sd_snap_m[sdc[:, None], snap_te.astype(np.int32)]

    # Store x Dept DOM multiplier (last 365 days, deseasonalized by weekday & snap)
    dm_sn = cal_arr['dom'][t0 - w_sd_sn:t0]
    Y_sd_des2 = Y_sd_des / np.maximum(sd_snap_m[np.arange(nsd)[:, None], sd_snap_tr.astype(np.int32)], 0.1)
    sd_dm_m = np.ones((nsd, 31), dtype=np.float32)
    sd_des2_mean = np.maximum(Y_sd_des2[:, xm_sn].mean(axis=1), 1e-3)
    for dm_i in range(31):
        m = (dm_sn == dm_i) & xm_sn
        if m.any():
            cnt = float(m.sum())
            sd_dm_m[:, dm_i] = (Y_sd_des2[:, m].sum(axis=1) / sd_des2_mean + 3.0) / (cnt + 3.0)
    sd_dm_m /= np.maximum(sd_dm_m.mean(axis=1, keepdims=True), 1e-3)
    sd_dm_te = sd_dm_m[sdc][:, dm_te]

    # Store x Dept YoY seasonal transition ratio (same 28-day window 1 year ago vs preceding 28d!)
    if win_sd >= 392:
        sd_yoy_curr = Y_sd[:, win_sd - 364:win_sd - 364 + H].mean(axis=1)
        sd_yoy_prev = Y_sd[:, win_sd - 364 - 28:win_sd - 364].mean(axis=1)
        sd_yoy_ratio = np.clip((sd_yoy_curr + 1.0) / (sd_yoy_prev + 1.0), 0.7, 1.4)[sdc]
    else:
        sd_yoy_ratio = np.ones(N, dtype=np.float32)

    # Store x Dept historical event lift (for target day event AND target+1 event!)
    # Detrend Y_sd_des2 by 28d moving average
    ev1_tr = cal_arr['ev1_idx'][t0 - w_sd_sn:t0]
    ev2_tr = cal_arr['ev2_idx'][t0 - w_sd_sn:t0]
    ev1_te_idx = cal_arr['ev1_idx'][t0:t0 + H]
    ev2_te_idx = cal_arr['ev2_idx'][t0:t0 + H]
    none_i = cal_arr['none_ev_idx']
    # Compute smooth local mean per sd using 28d rolling box
    cs_sd = np.cumsum(np.pad(Y_sd_des2, ((0, 0), (14, 14)), mode='edge'), axis=1)
    local_sd = np.maximum((cs_sd[:, 28:] - cs_sd[:, :-28]) / 28.0, 1e-3)
    ev_res = Y_sd_des2 / local_sd[:, :w_sd_sn]

    sd_ev_lift_te = np.ones((nsd, H), dtype=np.float32)
    sd_ev_next1_lift_te = np.ones((nsd, H), dtype=np.float32)
    for h_i in range(H):
        # Event on day t0 + h_i
        lift = np.ones(nsd, dtype=np.float32)
        for ei in (ev1_te_idx[h_i], ev2_te_idx[h_i]):
            if ei != none_i:
                m = (ev1_tr == ei) | (ev2_tr == ei)
                if m.any():
                    cnt = float(m.sum())
                    lift *= np.clip((ev_res[:, m].sum(axis=1) + 1.5) / (cnt + 1.5), 0.1, 1.8)
        sd_ev_lift_te[:, h_i] = lift
        # Event on day t0 + h_i + 1 (pre-holiday shopping lift!)
        if t0 + h_i + 1 < len(cal_arr['ev1_idx']):
            ei_n = cal_arr['ev1_idx'][t0 + h_i + 1]
            if ei_n != none_i:
                m_n = (ev1_tr[1:] == ei_n) | (ev2_tr[1:] == ei_n)
                if m_n.any():
                    cnt = float(m_n.sum())
                    sd_ev_next1_lift_te[:, h_i] = np.clip(
                        (ev_res[:, :-1][:, m_n].sum(axis=1) + 1.5) / (cnt + 1.5), 0.5, 1.6
                    )

    sd_ev_te = sd_ev_lift_te[sdc]
    sd_ev_n1_te = sd_ev_next1_lift_te[sdc]

    # Fast multiplicative statistical prior feature (gives trees & neural nets a rock-solid anchor!)
    base_prior = (0.40 * m28 + 0.30 * m56 + 0.20 * m112 + 0.10 * ew15)
    stat_prior = base_prior[:, None] * sd_wd_te * sd_snap_te * sd_dm_te * sd_ev_te * sd_ev_n1_te

    # Write group 6
    X[:, :, c] = item_snap_ratio[:, None]; c += 1
    X[:, :, c] = yoy_same; c += 1
    X[:, :, c] = yoy_w7; c += 1
    X[:, :, c] = yoy_w28[:, None]; c += 1
    X[:, :, c] = yoy_ratio[:, None]; c += 1
    X[:, :, c] = stat_prior; c += 1

    # Write group 7: item & istate
    X[:, :, c] = item_m7[:, None]; c += 1
    X[:, :, c] = item_m28[:, None]; c += 1
    X[:, :, c] = item_m112[:, None]; c += 1
    X[:, :, c] = item_r_7_28[:, None]; c += 1
    X[:, :, c] = item_r_28_112[:, None]; c += 1
    X[:, :, c] = item_wm8; c += 1
    X[:, :, c] = item_yoy_w7; c += 1
    X[:, :, c] = item_yoy_ratio[:, None]; c += 1
    X[:, :, c] = store_share[:, None]; c += 1
    X[:, :, c] = istate_m28[:, None]; c += 1
    X[:, :, c] = istate_wm8; c += 1

    # Dept & store aggregate context
    dept_snap_m = _group_mean(sd_snap_m[sdc, 1], dc, nd)[dc]
    dept_zrate = _group_mean(z28, dc, nd)[dc]
    store_vol = _group_sum(m28, sc, nst)
    store_vol_share = (store_vol / max(store_vol.sum(), 1.0))[sc]

    X[:, :, c] = sd_m7[sdc][:, None]; c += 1
    X[:, :, c] = sd_m28[sdc][:, None]; c += 1
    X[:, :, c] = sd_m112[sdc][:, None]; c += 1
    X[:, :, c] = sd_r_28_112[sdc][:, None]; c += 1
    X[:, :, c] = sd_wd_te; c += 1
    X[:, :, c] = sd_snap_te; c += 1
    X[:, :, c] = sd_dm_te; c += 1
    X[:, :, c] = sd_yoy_ratio[:, None]; c += 1
    X[:, :, c] = sd_ev_te; c += 1
    X[:, :, c] = sd_ev_n1_te; c += 1
    X[:, :, c] = dept_snap_m[:, None]; c += 1
    X[:, :, c] = dept_zrate[:, None]; c += 1
    X[:, :, c] = store_vol_share[:, None]; c += 1

    assert c == n_feat, f'Feature count mismatch: {c} vs {n_feat}'
    return X.reshape(N * H, n_feat)


if __name__ == '__main__':
    import pickle, time
    with open('/tmp/m5_exp/cache.pkl', 'rb') as f:
        cache = pickle.load(f)
    t0 = time.time()
    hier = precompute_static_hierarchy(cache['meta'])
    cal_arr = precompute_calendar_arrays(cache['cal'], cache['P'].shape[1])
    snap_all = get_snap_matrix(cache['meta'], cache['cal'], cache['cal_state_keys'], cache['P'].shape[1])
    t1 = time.time()
    X = build_origin_features(cache['Y'], cache['P'], snap_all, cal_arr, hier, t0=1913, H=28)
    t2 = time.time()
    print(f'Precomp={t1-t0:.2f}s | build_origin_features={t2-t1:.2f}s | X={X.shape} | NaN={np.isnan(X).sum()} | Inf={np.isinf(X).sum()}')
