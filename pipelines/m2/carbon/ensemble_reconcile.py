import numpy as np
from stat_forecaster import despike_and_profile, weighted_median
from lgbm_forecaster import infer_groups


def combine_and_reconcile(
    records: list,
    context: dict | None,
    p_stat: dict,
    p_lin: dict,
    p_nn: dict,
    p_lgbm: dict,
    base_weights: tuple = (0.35, 0.40, 0.15, 0.10),
    short_peer_w: float = 0.40,
) -> dict:
    """
    4-Family Regime-Adaptive Geometric Ensemble (StatSuite v3 + LinearIRLS + PyTorch GPU v2 + LightGBM v3),
    with short-series correlated group peer transfer and strict historical hierarchy enforcement.
    """
    w_st_b, w_lin_b, w_nn_b, w_lgb_b = base_weights
    rec_map = {str(r["series_id"]): r for r in records}
    sid_to_grp = infer_groups(records, context)
    grp_members = {}
    for sid, gid in sid_to_grp.items():
        grp_members.setdefault(gid, []).append(sid)

    blended = {}
    profiles = {}

    for sid, r in rec_map.items():
        y_raw = np.asarray([float(v) for v in r["y"] if v is not None], dtype=np.float64)
        n = len(y_raw)
        s = int(r.get("season_length", 1) or 1)
        h = int(r["horizon"])

        if n < 4 or not np.all(y_raw > 0):
            blended[sid] = np.asarray(p_stat[sid], dtype=np.float64)
            profiles[sid] = (y_raw, np.log(np.maximum(y_raw, 1e-8)), n, s, h, 0.0, 0.0, 0.05)
            continue

        y_clean, tr_r2, seas_r2, sigma, _ = despike_and_profile(y_raw, s, k_mad=2.5)
        profiles[sid] = (y_raw, y_clean, n, s, h, tr_r2, seas_r2, sigma)

        sv = np.maximum(np.asarray(p_stat[sid], dtype=np.float64), 1e-8)
        iv = np.maximum(np.asarray(p_lin[sid], dtype=np.float64), 1e-8)
        nv = np.maximum(np.asarray(p_nn[sid], dtype=np.float64), 1e-8)
        lv = np.maximum(np.asarray(p_lgbm[sid], dtype=np.float64), 1e-8)

        if n < s + 4:
            ws, wi, wn, wl = 0.80, 0.10, 0.05, 0.05
        elif sigma > 0.35 and tr_r2 < 0.15:
            ws, wi, wn, wl = 0.65, 0.20, 0.10, 0.05
        else:
            ws, wi, wn, wl = w_st_b, w_lin_b, w_nn_b, w_lgb_b

        blended[sid] = (sv ** ws) * (iv ** wi) * (nv ** wn) * (lv ** wl)

    if short_peer_w > 0:
        for gid, sids in grp_members.items():
            if len(sids) < 2:
                continue
            max_n = max(profiles[s][2] for s in sids)
            long_peers = [s for s in sids if profiles[s][2] >= max(24, int(0.85 * max_n))]
            short_sids = [s for s in sids if profiles[s][2] < int(0.65 * max_n)]
            for sh_sid in short_sids:
                y_sh, yc_sh, n_sh, s_sh, h_sh, _, _, _ = profiles[sh_sid]
                if n_sh < 7 or not np.all(y_sh > 0):
                    continue
                good_peers = [
                    lp for lp in long_peers
                    if profiles[lp][4] == h_sh and np.all(profiles[lp][0] > 0)
                    and np.std(profiles[lp][1][-n_sh:]) > 1e-6 and np.std(yc_sh) > 1e-6
                    and np.corrcoef(yc_sh, profiles[lp][1][-n_sh:])[0, 1] > 0.82
                ]
                if good_peers:
                    peer_hist_log = np.mean([profiles[lp][1][-n_sh:] for lp in good_peers], axis=0)
                    peer_fut_log = np.mean([np.log(np.maximum(blended[lp], 1e-8)) for lp in good_peers], axis=0)
                    w_ov = 0.95 ** (n_sh - 1 - np.arange(n_sh))
                    w_ov /= np.sum(w_ov)
                    mx, my = float(np.sum(w_ov * peer_hist_log)), float(np.sum(w_ov * yc_sh))
                    b_peer = float(np.clip(np.sum(w_ov * (peer_hist_log - mx) * (yc_sh - my)) / max(np.sum(w_ov * (peer_hist_log - mx) ** 2), 1e-6), 0.3, 2.0))
                    a_peer = my - b_peer * mx
                    r_ov = y_sh / np.exp(a_peer + b_peer * peer_hist_log)
                    c_ov = float(np.clip(weighted_median(r_ov, w_ov / np.maximum(r_ov, 1e-6)), 0.5, 1.05))
                    p_peer = np.exp(a_peer + b_peer * peer_fut_log) * c_ov
                    eff_pw = short_peer_w * max(0.25, 1.0 - max(0, n_sh - 18) / 36.0)
                    blended[sh_sid] = (blended[sh_sid] ** (1.0 - eff_pw)) * (p_peer ** eff_pw)

    for gid, sids in grp_members.items():
        if len(sids) < 2:
            continue
        sids_sorted = sorted(sids, key=lambda x: float(np.mean(profiles[x][0])) if len(profiles[x][0]) > 0 else 0.0)
        for i in range(len(sids_sorted)):
            for j in range(i + 1, len(sids_sorted)):
                s_lo, s_hi = sids_sorted[i], sids_sorted[j]
                if profiles[s_lo][4] != profiles[s_hi][4]:
                    continue
                y_lo, y_hi = profiles[s_lo][0], profiles[s_hi][0]
                ov = min(len(y_lo), len(y_hi))
                if ov < 15 or not (np.all(y_lo > 0) and np.all(y_hi > 0)):
                    continue
                ratios_lh = y_lo[-ov:] / np.maximum(y_hi[-ov:], 1e-8)
                if np.all(ratios_lh <= 1.000001):
                    cap_r = min(1.0, float(np.max(ratios_lh[-min(24, ov):])) * 1.03)
                    viol = blended[s_lo] > blended[s_hi] * cap_r
                    if np.any(viol):
                        mid = np.sqrt(blended[s_lo][viol] * (blended[s_hi][viol] * cap_r))
                        blended[s_lo] = blended[s_lo].copy()
                        blended[s_hi] = blended[s_hi].copy()
                        blended[s_lo][viol] = np.minimum(blended[s_lo][viol], mid)
                        blended[s_hi][viol] = np.maximum(blended[s_hi][viol], mid / max(cap_r, 1e-6))

        by_lh = {}
        for sid in sids_sorted:
            by_lh.setdefault((profiles[sid][2], profiles[sid][4]), []).append(sid)
        for (n_g, h_g), g_sids in by_lh.items():
            if n_g < 20 or len(g_sids) < 4:
                continue
            for p_idx in range(3, len(g_sids)):
                parent = g_sids[p_idx]
                children = g_sids[:p_idx]
                if np.all(np.sum([profiles[c][0] for c in children], axis=0) <= profiles[parent][0] * 1.000001):
                    sum_pred = np.sum([blended[c] for c in children], axis=0)
                    viol = sum_pred > blended[parent]
                    if np.any(viol):
                        target_tot = np.sqrt(sum_pred[viol] * blended[parent][viol])
                        scale_ch = target_tot / np.maximum(sum_pred[viol], 1e-8)
                        for c in children:
                            blended[c] = blended[c].copy()
                            blended[c][viol] *= scale_ch
                        blended[parent] = blended[parent].copy()
                        blended[parent][viol] = np.maximum(blended[parent][viol], target_tot)

    return blended
