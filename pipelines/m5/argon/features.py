import time
import numpy as np
import pandas as pd


def compute_stat_components(y_tr, p_all, cal_sub, meta_df, state_keys, h=28):
    t_tr = y_tr.shape[1]
    t_tot = t_tr + h

    cal_sub = cal_sub.iloc[:t_tot].copy()
    if "dom" not in cal_sub.columns:
        dt = pd.to_datetime(cal_sub["date"])
        cal_sub["dom"] = dt.dt.day.values - 1
        cal_sub["dow"] = np.arange(len(cal_sub)) % 7

    sd_codes = meta_df["sd_code"].values if "sd_code" in meta_df.columns else pd.factorize(meta_df[["store_id", "dept_id"]].apply(tuple, axis=1))[0]
    n_sd = int(sd_codes.max()) + 1
    item_codes = meta_df["item_id_code"].values if "item_id_code" in meta_df.columns else pd.factorize(meta_df["item_id"])[0]
    n_items = int(item_codes.max()) + 1

    sd_snap_col = [""] * n_sd
    state_vals = meta_df["state_id"].values
    for idx in range(len(meta_df)):
        g = sd_codes[idx]
        if sd_snap_col[g] == "":
            sd_snap_col[g] = state_keys[state_vals[idx]]

    G = np.zeros((n_sd, t_tr), dtype=np.float64)
    np.add.at(G, sd_codes, y_tr)

    kernel28 = np.ones(28, dtype=np.float64) / 28.0
    start_hist = max(0, t_tr - 364 * 4)

    dow_all = cal_sub["dow"].values[:t_tot]
    dom_all = cal_sub["dom"].values[:t_tot]
    ev1_all = cal_sub["event_name_1"].fillna("").values[:t_tot]
    ev2_all = cal_sub["event_name_2"].fillna("").values[:t_tot]

    F_sd = np.ones((n_sd, t_tot), dtype=np.float64)
    EV_sd = np.ones((n_sd, t_tot), dtype=np.float64)
    DOM_sd = np.ones((n_sd, t_tot), dtype=np.float64)
    DS_sd = np.ones((n_sd, t_tot), dtype=np.float64)
    SNAP_sd = np.zeros((n_sd, t_tot), dtype=np.float32)

    for g in range(n_sd):
        g_series = G[g]
        snap_vals = cal_sub[sd_snap_col[g]].values[:t_tot].astype(int)
        SNAP_sd[g] = snap_vals

        ma28 = np.convolve(g_series, kernel28, mode="same")
        idx_v = np.arange(start_hist + 14, t_tr - 14)
        idx_v = idx_v[ma28[idx_v] > 1.0]
        if len(idx_v) == 0:
            continue

        ratio = g_series[idx_v] / ma28[idx_v]
        time_w = np.exp(-0.4 * (t_tr - idx_v) / 364.0)

        dow_v = dow_all[idx_v]
        snap_v = snap_vals[idx_v]

        dow_marg = np.ones(7, dtype=np.float64)
        for d in range(7):
            m = (dow_v == d)
            if np.any(m):
                dow_marg[d] = np.average(ratio[m], weights=time_w[m])
        dow_marg /= np.mean(dow_marg)
        res_d = ratio / dow_marg[dow_v]

        snap_marg = np.ones(2, dtype=np.float64)
        for s_val in [0, 1]:
            m = (snap_v == s_val)
            if np.any(m):
                snap_marg[s_val] = np.average(res_d[m], weights=time_w[m])

        joint_mult = np.ones((7, 2), dtype=np.float64)
        for d in range(7):
            for s_val in [0, 1]:
                m = (dow_v == d) & (snap_v == s_val)
                prior = dow_marg[d] * snap_marg[s_val]
                if np.any(m):
                    w_sum = np.sum(time_w[m])
                    joint_mult[d, s_val] = (np.sum(ratio[m] * time_w[m]) + 10.0 * prior) / (w_sum + 10.0)
                else:
                    joint_mult[d, s_val] = prior
        ds_factor = joint_mult[dow_all, snap_vals]
        DS_sd[g] = ds_factor

        res2 = ratio / ds_factor[idx_v]

        dom_raw = np.ones(31, dtype=np.float64)
        dom_v = dom_all[idx_v]
        for dm in range(31):
            m = (dom_v == dm)
            if np.any(m):
                dom_raw[dm] = (np.sum(res2[m] * time_w[m]) + 8.0) / (np.sum(time_w[m]) + 8.0)
        dom_smooth = 0.25 * np.roll(dom_raw, 1) + 0.50 * dom_raw + 0.25 * np.roll(dom_raw, -1)
        dom_smooth /= np.mean(dom_smooth)
        DOM_sd[g] = dom_smooth[dom_all]

        f_g = ds_factor * dom_smooth[dom_all]

        ev_mult = np.ones(t_tot, dtype=np.float64)
        for offset, shrink in [(0, 4.0), (-1, 5.0), (-2, 6.0), (1, 6.0)]:
            target_days = np.arange(max(0, t_tr - 84), t_tot)
            for td in target_days:
                ev_pos = td - offset
                if 0 <= ev_pos < t_tot:
                    ev_name = ev1_all[ev_pos] or ev2_all[ev_pos]
                    if ev_name != "":
                        hist_ev_days = np.where((ev1_all[:t_tr] == ev_name) | (ev2_all[:t_tr] == ev_name))[0] + offset
                        hist_ev_days = hist_ev_days[(hist_ev_days >= start_hist + 14) & (hist_ev_days < t_tr - 14)]
                        if len(hist_ev_days) > 0:
                            r_ev = g_series[hist_ev_days] / (ma28[hist_ev_days] * f_g[hist_ev_days])
                            r_ev = np.clip(r_ev, 0.3, 2.0)
                            mult = (np.sum(r_ev) + shrink * 1.0) / (len(r_ev) + shrink)
                            ev_mult[td] *= mult
        EV_sd[g] = ev_mult
        F_sd[g] = f_g * ev_mult

    F_bottom_tr = F_sd[sd_codes, :t_tr]
    F_bottom_fut = F_sd[sd_codes, t_tr:t_tot]

    active_tr = (~np.isnan(p_all[:, :t_tr])).astype(np.float64)
    F_bottom_tr_masked = F_bottom_tr * active_tr

    deseas_dict = {}
    for w in [7, 14, 21, 28, 42, 56, 84, 112, 168, 336]:
        if t_tr >= w:
            y_sum = np.sum(y_tr[:, t_tr - w:t_tr], axis=1)
            f_sum = np.sum(F_bottom_tr_masked[:, t_tr - w:t_tr], axis=1)
            deseas_dict[w] = np.where(f_sum > 1.0, y_sum / np.maximum(f_sum, 1e-6), 0.0).astype(np.float32)
            deseas_dict[f"valid_{w}"] = (f_sum > 1.5).astype(np.float32)

    b_windows = (7, 14, 28, 56, 112, 168)
    b_weights = (0.07, 0.14, 0.28, 0.22, 0.17, 0.12)
    level_bottom = np.zeros(len(y_tr), dtype=np.float64)
    w_sum_b = np.zeros(len(y_tr), dtype=np.float64)
    for w, ww in zip(b_windows, b_weights):
        valid = deseas_dict[f"valid_{w}"] > 0.5
        level_bottom[valid] += ww * deseas_dict[w][valid]
        w_sum_b[valid] += ww
    level_bottom = np.where(w_sum_b > 0, level_bottom / np.maximum(w_sum_b, 1e-8), 0.0)

    sum_14 = np.sum(y_tr[:, t_tr - 14:t_tr], axis=1)
    sum_21 = np.sum(y_tr[:, t_tr - 21:t_tr], axis=1)
    exp_14 = level_bottom * np.sum(F_bottom_tr_masked[:, t_tr - 14:t_tr], axis=1)
    exp_21 = level_bottom * np.sum(F_bottom_tr_masked[:, t_tr - 21:t_tr], axis=1)
    oos_14 = (sum_14 == 0) & (exp_14 > 4.0)
    oos_21 = (sum_21 == 0) & (exp_21 > 3.5)
    level_bottom_damped = np.where(oos_21, level_bottom * 0.25, np.where(oos_14, level_bottom * 0.50, level_bottom))

    s_windows = (7, 14, 28, 56)
    s_weights = (0.15, 0.25, 0.35, 0.25)
    level_short = np.zeros(len(y_tr), dtype=np.float64)
    w_sum_s = np.zeros(len(y_tr), dtype=np.float64)
    for w, ww in zip(s_windows, s_weights):
        valid = deseas_dict[f"valid_{w}"] > 0.5
        level_short[valid] += ww * deseas_dict[w][valid]
        w_sum_s[valid] += ww
    level_short = np.where(w_sum_s > 0, level_short / np.maximum(w_sum_s, 1e-8), 0.0)

    item_tot_short = np.zeros(n_items, dtype=np.float64)
    np.add.at(item_tot_short, item_codes, level_short)
    item_tot_bottom = np.zeros(n_items, dtype=np.float64)
    np.add.at(item_tot_bottom, item_codes, level_bottom_damped)

    denom_item = np.maximum(item_tot_bottom[item_codes], 1e-8)
    scale_item = np.where(item_tot_bottom[item_codes] > 1e-5, item_tot_short[item_codes] / denom_item, 1.0)
    scale_item = np.clip(scale_item, 0.70, 1.35)
    level_est = level_bottom_damped * (0.35 + 0.65 * scale_item)

    g_windows = (7, 14, 21, 28, 42, 56)
    g_weights = (0.12, 0.22, 0.20, 0.22, 0.14, 0.10)
    group_level_short = np.zeros(n_sd, dtype=np.float64)
    sd_deseas = {}
    for w in [7, 14, 21, 28, 42, 56, 84, 112]:
        g_y_sum = np.sum(G[:, t_tr - w:t_tr], axis=1)
        g_f_sum = np.sum(F_sd[:, t_tr - w:t_tr], axis=1)
        sd_deseas[w] = (g_y_sum / np.maximum(g_f_sum, 1.0)).astype(np.float32)
    for w, ww in zip(g_windows, g_weights):
        group_level_short += ww * sd_deseas[w]

    # Store x Dept YoY deseasonalized ratio
    sd_yoy_1yr = np.ones(n_sd, dtype=np.float32)
    if t_tr >= 364 + 42:
        fut_1 = np.sum(G[:, t_tr - 364:t_tr - 364 + h], axis=1) / np.maximum(np.sum(F_sd[:, t_tr - 364:t_tr - 364 + h], axis=1), 1.0)
        pre_1 = np.sum(G[:, t_tr - 364 - 42:t_tr - 364], axis=1) / np.maximum(np.sum(F_sd[:, t_tr - 364 - 42:t_tr - 364], axis=1), 1.0)
        sd_yoy_1yr = np.clip(fut_1 / np.maximum(pre_1, 1.0), 0.75, 1.30).astype(np.float32)

    curr_group_sum = np.zeros(n_sd, dtype=np.float64)
    np.add.at(curr_group_sum, sd_codes, level_est)
    sd_scale = np.where(curr_group_sum > 1e-5, group_level_short / np.maximum(curr_group_sum, 1e-8), 1.0)
    sd_scale = np.clip(sd_scale, 0.80, 1.25)
    level_final = level_est * (0.10 + 0.90 * sd_scale[sd_codes])

    last56_y = y_tr[:, t_tr - 56:t_tr].reshape(len(y_tr), 8, 7)
    last56_f = F_bottom_tr_masked[:, t_tr - 56:t_tr].reshape(len(y_tr), 8, 7)
    wk_decay = np.exp(-0.15 * np.arange(7, -1, -1))[None, :, None]
    y_dow = np.sum(last56_y * wk_decay, axis=1)
    f_dow = np.sum(last56_f * wk_decay, axis=1)

    exp_dow = level_final[:, None] * f_dow
    M = 12.0
    series_dow_mult = (y_dow + M) / (exp_dow + M)
    series_dow_mult /= np.mean(series_dow_mult, axis=1, keepdims=True)

    fut_dow_idx = np.arange(h) % 7
    stat_preds = level_final[:, None] * F_bottom_fut * series_dow_mult[:, fut_dow_idx]
    stat_preds = np.maximum(0.0, stat_preds).astype(np.float32)

    w84_windows = (7, 14, 28, 42, 56, 84)
    w84_weights = (0.10, 0.20, 0.28, 0.17, 0.15, 0.10)
    level_w84 = np.zeros(len(y_tr), dtype=np.float64)
    for w, ww in zip(w84_windows, w84_weights):
        y_sum = np.sum(y_tr[:, t_tr - w:t_tr], axis=1)
        f_sum = np.sum(F_bottom_tr[:, t_tr - w:t_tr], axis=1)
        level_w84 += ww * (y_sum / np.maximum(f_sum, 1.0))
    exp_dow_84 = level_w84[:, None] * np.sum(F_bottom_tr[:, t_tr - 56:t_tr].reshape(len(y_tr), 8, 7) * wk_decay, axis=1)
    dow_mult_84 = (y_dow + 10.0) / (exp_dow_84 + 10.0)
    dow_mult_84 /= np.mean(dow_mult_84, axis=1, keepdims=True)
    stat_preds_w84 = np.maximum(0.0, level_w84[:, None] * F_bottom_fut * dow_mult_84[:, fut_dow_idx]).astype(np.float32)

    return {
        "stat_preds": stat_preds,
        "stat_preds_w84": stat_preds_w84,
        "level_bottom": level_bottom.astype(np.float32),
        "level_bottom_damped": level_bottom_damped.astype(np.float32),
        "level_short": level_short.astype(np.float32),
        "level_final": level_final.astype(np.float32),
        "level_w84": level_w84.astype(np.float32),
        "scale_item": scale_item.astype(np.float32),
        "sd_scale": sd_scale[sd_codes].astype(np.float32),
        "sd_ratio_7_28": (sd_deseas[7] / np.maximum(sd_deseas[28], 1.0))[sd_codes].astype(np.float32),
        "sd_ratio_14_56": (sd_deseas[14] / np.maximum(sd_deseas[56], 1.0))[sd_codes].astype(np.float32),
        "sd_yoy_1yr": sd_yoy_1yr[sd_codes],
        "F_bottom_fut": F_bottom_fut.astype(np.float32),
        "DS_fut": DS_sd[sd_codes, t_tr:t_tot].astype(np.float32),
        "DOM_fut": DOM_sd[sd_codes, t_tr:t_tot].astype(np.float32),
        "EV_fut": EV_sd[sd_codes, t_tr:t_tot].astype(np.float32),
        "SNAP_fut": SNAP_sd[sd_codes, t_tr:t_tot].astype(np.float32),
        "series_dow_mult_fut": series_dow_mult[:, fut_dow_idx].astype(np.float32),
        "deseas_dict": deseas_dict,
        "G_sd": G,
        "F_sd": F_sd,
    }


def extract_origin_and_step_features(y_tr, p_all, cal_sub, meta_df, state_keys, h=28):
    t_tr = y_tr.shape[1]
    t_tot = t_tr + h

    comp = compute_stat_components(y_tr, p_all, cal_sub, meta_df, state_keys, h=h)
    dd = comp["deseas_dict"]

    item_codes = meta_df["item_id_code"].values if "item_id_code" in meta_df.columns else pd.factorize(meta_df["item_id"])[0]
    n_items = int(item_codes.max()) + 1

    raw_3 = np.mean(y_tr[:, t_tr - 3:t_tr], axis=1).astype(np.float32)
    raw_7 = np.mean(y_tr[:, t_tr - 7:t_tr], axis=1).astype(np.float32)
    raw_14 = np.mean(y_tr[:, t_tr - 14:t_tr], axis=1).astype(np.float32)
    raw_28 = np.mean(y_tr[:, t_tr - 28:t_tr], axis=1).astype(np.float32)
    raw_56 = np.mean(y_tr[:, t_tr - 56:t_tr], axis=1).astype(np.float32)
    raw_112 = np.mean(y_tr[:, t_tr - 112:t_tr], axis=1).astype(np.float32)

    wk2_mean = np.mean(y_tr[:, t_tr - 14:t_tr - 7], axis=1).astype(np.float32)
    wk3_mean = np.mean(y_tr[:, t_tr - 21:t_tr - 14], axis=1).astype(np.float32)
    wk4_mean = np.mean(y_tr[:, t_tr - 28:t_tr - 21], axis=1).astype(np.float32)

    std_14 = np.std(y_tr[:, t_tr - 14:t_tr], axis=1).astype(np.float32)
    std_28 = np.std(y_tr[:, t_tr - 28:t_tr], axis=1).astype(np.float32)
    std_56 = np.std(y_tr[:, t_tr - 56:t_tr], axis=1).astype(np.float32)

    # Cross-store item means
    item_sum_7 = np.zeros(n_items, dtype=np.float32)
    item_sum_28 = np.zeros(n_items, dtype=np.float32)
    item_sum_112 = np.zeros(n_items, dtype=np.float32)
    np.add.at(item_sum_7, item_codes, raw_7)
    np.add.at(item_sum_28, item_codes, raw_28)
    np.add.at(item_sum_112, item_codes, raw_112)
    item_mean_7 = item_sum_7[item_codes] / 10.0
    item_mean_28 = item_sum_28[item_codes] / 10.0
    item_mean_112 = item_sum_112[item_codes] / 10.0
    store_share_28 = (raw_28 + 0.05) / (item_mean_28 * 10.0 + 0.5)
    store_share_112 = (raw_112 + 0.05) / (item_mean_112 * 10.0 + 0.5)

    nz_14 = np.mean(y_tr[:, t_tr - 14:t_tr] > 0, axis=1).astype(np.float32)
    nz_28 = np.mean(y_tr[:, t_tr - 28:t_tr] > 0, axis=1).astype(np.float32)
    nz_56 = np.mean(y_tr[:, t_tr - 56:t_tr] > 0, axis=1).astype(np.float32)
    nz_112 = np.mean(y_tr[:, t_tr - 112:t_tr] > 0, axis=1).astype(np.float32)

    last56_pos = (y_tr[:, t_tr - 56:t_tr] > 0)[:, ::-1]
    has_pos = np.any(last56_pos, axis=1)
    zero_streak = np.where(has_pos, np.argmax(last56_pos, axis=1), 56.0).astype(np.float32)
    expected_gap = 1.0 / np.maximum(nz_112, 0.01)
    oos_anomaly = (zero_streak / expected_gap).astype(np.float32)

    if t_tr >= 364 + 28:
        yoy_fut_28 = np.mean(y_tr[:, t_tr - 364:t_tr - 364 + 28], axis=1).astype(np.float32)
        yoy_pre_28 = np.mean(y_tr[:, t_tr - 364 - 28:t_tr - 364], axis=1).astype(np.float32)
    else:
        yoy_fut_28 = raw_28
        yoy_pre_28 = raw_28
    yoy_ratio_item = ((yoy_fut_28 + 0.5) / (yoy_pre_28 + 0.5)).astype(np.float32)

    p_rec_28 = np.nanmean(p_all[:, t_tr - 28:t_tr], axis=1).astype(np.float32)
    p_rec_168 = np.nanmean(p_all[:, max(0, t_tr - 168):t_tr], axis=1).astype(np.float32)
    p_min_all = np.nanmin(p_all[:, :t_tot], axis=1).astype(np.float32)
    p_max_all = np.nanmax(p_all[:, :t_tot], axis=1).astype(np.float32)
    p_fut = p_all[:, t_tr:t_tot].astype(np.float32)
    p_fut = np.where(np.isnan(p_fut), p_rec_28[:, None], p_fut)
    p_rec_28_safe = np.where(np.isnan(p_rec_28) | (p_rec_28 <= 0), 1.0, p_rec_28)
    p_rec_168_safe = np.where(np.isnan(p_rec_168) | (p_rec_168 <= 0), p_rec_28_safe, p_rec_168)

    p_fut_vs_rec28 = (p_fut / p_rec_28_safe[:, None]).astype(np.float32)
    p_fut_vs_rec168 = (p_fut / p_rec_168_safe[:, None]).astype(np.float32)
    p_fut_vs_min = (p_fut / np.maximum(p_min_all[:, None], 0.01)).astype(np.float32)
    p_fut_vs_max = (p_fut / np.maximum(p_max_all[:, None], 0.01)).astype(np.float32)

    fut_dow_offset = np.arange(h) % 7
    lag_dow_1 = y_tr[:, t_tr - 7 + fut_dow_offset].astype(np.float32)
    lag_dow_2 = y_tr[:, t_tr - 14 + fut_dow_offset].astype(np.float32)
    lag_dow_3 = y_tr[:, t_tr - 21 + fut_dow_offset].astype(np.float32)
    lag_dow_4 = y_tr[:, t_tr - 28 + fut_dow_offset].astype(np.float32)
    mean_dow_4wk = (0.40 * lag_dow_1 + 0.25 * lag_dow_2 + 0.20 * lag_dow_3 + 0.15 * lag_dow_4).astype(np.float32)

    origin_feats = {
        "level_bottom": comp["level_bottom"],
        "level_bottom_damped": comp["level_bottom_damped"],
        "level_short": comp["level_short"],
        "level_final": comp["level_final"],
        "level_w84": comp["level_w84"],
        "scale_item": comp["scale_item"],
        "sd_scale": comp["sd_scale"],
        "sd_ratio_7_28": comp["sd_ratio_7_28"],
        "sd_ratio_14_56": comp["sd_ratio_14_56"],
        "sd_yoy_1yr": comp["sd_yoy_1yr"],
        "deseas_7": dd[7],
        "deseas_14": dd[14],
        "deseas_21": dd[21],
        "deseas_28": dd[28],
        "deseas_42": dd[42],
        "deseas_56": dd[56],
        "deseas_84": dd[84],
        "deseas_112": dd[112],
        "deseas_168": dd[168],
        "deseas_336": dd[336],
        "raw_3": raw_3,
        "raw_7": raw_7,
        "raw_14": raw_14,
        "raw_28": raw_28,
        "raw_56": raw_56,
        "raw_112": raw_112,
        "wk2_mean": wk2_mean,
        "wk3_mean": wk3_mean,
        "wk4_mean": wk4_mean,
        "std_14": std_14,
        "std_28": std_28,
        "std_56": std_56,
        "item_mean_7": item_mean_7,
        "item_mean_28": item_mean_28,
        "item_mean_112": item_mean_112,
        "store_share_28": store_share_28,
        "store_share_112": store_share_112,
        "nz_14": nz_14,
        "nz_28": nz_28,
        "nz_56": nz_56,
        "nz_112": nz_112,
        "zero_streak": zero_streak,
        "oos_anomaly": oos_anomaly,
        "yoy_fut_28": yoy_fut_28,
        "yoy_ratio_item": yoy_ratio_item,
        "p_rec_28": p_rec_28_safe,
    }

    step_feats = {
        "stat_preds": comp["stat_preds"],
        "stat_preds_w84": comp["stat_preds_w84"],
        "F_bottom_fut": comp["F_bottom_fut"],
        "DS_fut": comp["DS_fut"],
        "DOM_fut": comp["DOM_fut"],
        "EV_fut": comp["EV_fut"],
        "SNAP_fut": comp["SNAP_fut"],
        "series_dow_mult_fut": comp["series_dow_mult_fut"],
        "p_fut_vs_rec28": p_fut_vs_rec28,
        "p_fut_vs_rec168": p_fut_vs_rec168,
        "p_fut_vs_min": p_fut_vs_min,
        "p_fut_vs_max": p_fut_vs_max,
        "lag_dow_1": lag_dow_1,
        "lag_dow_2": lag_dow_2,
        "lag_dow_3": lag_dow_3,
        "lag_dow_4": lag_dow_4,
        "mean_dow_4wk": mean_dow_4wk,
    }

    return origin_feats, step_feats, comp
