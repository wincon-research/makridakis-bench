import warnings
warnings.filterwarnings("ignore")

import math
import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.linear_model import Ridge
from stat_forecaster import weighted_median, centered_seasonal_ma


def infer_groups(records: list, context: dict | None = None) -> dict:
    sid_to_grp = {}
    if context and isinstance(context.get("groups"), list):
        for g in context["groups"]:
            gid = str(g.get("group_id", "G"))
            for sid in g.get("series", {}).keys():
                sid_to_grp[str(sid)] = gid
    for r in records:
        sid = str(r["series_id"])
        if sid not in sid_to_grp:
            sid_to_grp[sid] = f"F_{r.get('frequency', 'U')}_{r.get('season_length', 1)}"
    return sid_to_grp


def causal_group_decompose(raw_dict: dict, s_dict: dict, back_offset: int):
    """
    Causal 2-pass exact 2xS seasonal-MA + median deseasonalized decomposition
    at synchronous group `back_offset` from end. Zero future leakage.
    """
    local = {}
    grp_yoy12, grp_yoy6, grp_yoy3 = [], [], []
    grp_seas_profiles = {}

    for sid, y_raw in raw_dict.items():
        s = s_dict[sid]
        end_t = len(y_raw) - back_offset
        if end_t < 6:
            continue

        y_sub_raw = y_raw[:end_t]
        y_log = np.log(np.maximum(y_sub_raw, 1e-8))
        n = len(y_log)

        tr1 = centered_seasonal_ma(y_log, s)
        det1 = y_log - tr1
        seas_vec = np.zeros(s, dtype=np.float64)
        if s > 1 and n >= 2 * s:
            for ph in range(s):
                idxs = [idx for idx in range(n) if (idx - end_t) % s == ph]
                if idxs:
                    seas_vec[ph] = np.median(det1[idxs])
            seas_vec -= np.mean(seas_vec)
            seas_hist = np.array([seas_vec[(idx - end_t) % s] for idx in range(n)], dtype=np.float64)
        else:
            seas_hist = np.zeros(n, dtype=np.float64)

        y_des0 = y_log - seas_hist
        win_m = min(n, max(9, s + 1))
        tr_rob = pd.Series(y_des0).rolling(win_m, center=True, min_periods=max(4, win_m // 2)).median().bfill().ffill().values

        if s > 1 and n >= 2 * s:
            det2 = y_log - tr_rob
            for ph in range(s):
                idxs = [idx for idx in range(n) if (idx - end_t) % s == ph]
                if idxs:
                    seas_vec[ph] = np.median(det2[idxs])
            seas_vec -= np.mean(seas_vec)
            seas_hist = np.array([seas_vec[(idx - end_t) % s] for idx in range(n)], dtype=np.float64)

        base_log = tr_rob + seas_hist
        res = y_log - base_log
        mad = float(max(1.4826 * np.median(np.abs(res - np.median(res))), 1e-4))
        y_c = (base_log + np.clip(res, -2.5 * mad, 2.5 * mad)) if mad > 0.02 else y_log.copy()
        y_deseas = y_c - seas_hist

        anc_win = min(max(s, 6), n)
        anc_log = float(0.5 * np.median(y_deseas[-anc_win:]) + 0.5 * np.mean(y_deseas[-anc_win:]))
        anc = math.exp(anc_log)

        if s > 1 and n >= 2 * s:
            yoy_12 = float(np.mean(y_deseas[-s:]) - np.mean(y_deseas[-2 * s : -s]))
            k6 = max(2, s // 2)
            yoy_6 = float(np.mean(y_deseas[-k6:]) - np.mean(y_deseas[-s - k6 : -s])) if n >= s + k6 else yoy_12
            k3 = max(1, s // 4)
            yoy_3 = float(np.mean(y_deseas[-k3:]) - np.mean(y_deseas[-s - k3 : -s])) if n >= s + k3 else yoy_6
        elif n >= 8:
            half = n // 2
            yoy_12 = float(np.mean(y_deseas[-half:]) - np.mean(y_deseas[-2 * half : -half])) * (max(s, 4) / half)
            yoy_6 = yoy_12
            yoy_3 = float(y_deseas[-1] - y_deseas[-max(2, half // 2)]) * (max(s, 4) / max(2, half // 2))
        else:
            yoy_12 = yoy_6 = yoy_3 = float(y_deseas[-1] - y_deseas[0])

        ratios_sub = np.maximum(y_sub_raw, 1e-8) / np.exp(base_log)
        rw = 0.985 ** (n - 1 - np.arange(n))
        c_base = float(np.clip(weighted_median(ratios_sub, rw / np.maximum(ratios_sub, 1e-6)), 0.35, 1.05))

        t_arr = np.arange(n, dtype=np.float64)
        Xt = np.column_stack([np.ones(n), t_arr])
        rt = y_c - Xt @ np.linalg.lstsq(Xt, y_c, rcond=None)[0]
        tr_r2 = float(max(0.0, 1.0 - np.var(rt) / max(np.var(y_c), 1e-12)))
        Sr2 = float(max(0.0, 1.0 - np.var(res) / max(np.var(rt), 1e-12))) if (s > 1 and n >= 2 * s) else 0.0

        local[sid] = {
            "y_c": y_c,
            "y_deseas": y_deseas,
            "n": n,
            "s": s,
            "anc": anc,
            "anc_log": anc_log,
            "seas_vec": seas_vec,
            "mad": mad,
            "yoy_12": yoy_12,
            "yoy_6": yoy_6,
            "yoy_3": yoy_3,
            "c_base": c_base,
            "tr_r2": tr_r2,
            "seas_r2": Sr2,
        }
        grp_yoy12.append(yoy_12)
        grp_yoy6.append(yoy_6)
        grp_yoy3.append(yoy_3)
        if s > 1 and n >= 2 * s:
            grp_seas_profiles.setdefault(s, []).append(seas_vec)

    if not local:
        return {}, {}

    grp_ctx = {
        "yoy_12": float(np.median(grp_yoy12)),
        "yoy_6": float(np.median(grp_yoy6)),
        "yoy_3": float(np.median(grp_yoy3)),
        "seas_map": {sk: np.median(np.vstack(vs), axis=0) for sk, vs in grp_seas_profiles.items()},
    }
    return local, grp_ctx


def extract_tabular_group(raw_dict: dict, s_dict: dict, back_offset: int, target_horizons: dict):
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
        y_c = info["y_c"]
        y_des = info["y_deseas"]
        anc_log = info["anc_log"]
        seas_vec = info["seas_vec"]
        g_seas = g_seas_map.get(s, np.zeros(s))

        ew_fast = float(pd.Series(y_des).ewm(span=3).mean().iloc[-1] - anc_log)
        ew_med = float(pd.Series(y_des).ewm(span=max(4, s // 2)).mean().iloc[-1] - anc_log)
        ew_slow = float(pd.Series(y_des).ewm(span=max(8, 2 * s)).mean().iloc[-1] - anc_log)
        last_d = float(y_des[-1] - anc_log)
        prev1_d = float(y_des[-2] - anc_log) if n >= 2 else last_d

        blend_slope = 0.40 * info["yoy_3"] + 0.35 * info["yoy_6"] + 0.25 * info["yoy_12"]
        grp_blend_slope = 0.40 * g3 + 0.35 * g6 + 0.25 * g12

        rows_sid = []
        for step in range(1, H + 1):
            ph = (step - 1) % s if s > 1 else 0
            own_s = float(seas_vec[ph]) if (s > 1 and info["seas_r2"] >= 0.06) else 0.0
            grp_s = float(g_seas[ph]) if s > 1 else 0.0
            w_gs = 0.45 if n < 2 * s else (0.20 if n < 3 * s else 0.08)
            eff_s_val = (1.0 - w_gs) * own_s + w_gs * grp_s

            lag1_idx = n + step - 1 - s
            while lag1_idx >= n and s > 0:
                lag1_idx -= s
            slag1 = float(y_c[lag1_idx] - anc_log) if (s > 1 and lag1_idx >= 0) else last_d
            slag2 = float(y_c[lag1_idx - s] - anc_log) if (s > 1 and lag1_idx - s >= 0) else slag1

            h_frac = step / max(float(s), 4.0)
            damp_f = sum(0.91 ** k for k in range(1, step + 1)) / max(float(s), 4.0)
            damp_fast = sum(0.80 ** k for k in range(1, step + 1)) / max(float(s), 4.0)

            proj_adapt = math.exp(np.clip(ew_fast + blend_slope * damp_f + own_s, -2.5, 2.5))
            proj_yoy12 = math.exp(np.clip(ew_fast + info["yoy_12"] * damp_f + own_s, -2.5, 2.5))
            proj_fast = math.exp(np.clip(last_d + info["yoy_3"] * damp_fast + own_s, -2.5, 2.5))
            proj_grp = math.exp(np.clip(ew_med + (0.55 * blend_slope + 0.45 * grp_blend_slope) * damp_f + eff_s_val, -2.5, 2.5))
            proj_flat = math.exp(np.clip(ew_med + eff_s_val, -2.5, 2.5))

            ang = 2.0 * math.pi * ph / max(float(s), 1.0)
            rows_sid.append([
                float(step), h_frac, math.sin(ang), math.cos(ang),
                float(s), math.log(float(n)), info["mad"], info["tr_r2"], info["seas_r2"], info["c_base"],
                math.exp(last_d), math.exp(prev1_d), math.exp(ew_fast), math.exp(ew_med), math.exp(ew_slow),
                math.exp(slag1), math.exp(slag2), math.exp(own_s), math.exp(grp_s),
                info["yoy_12"], info["yoy_6"], info["yoy_3"],
                info["yoy_3"] - info["yoy_12"],
                g12, g6, g3, blend_slope - grp_blend_slope,
                proj_adapt, proj_yoy12, proj_fast, proj_grp, proj_flat,
                proj_adapt * info["c_base"], proj_grp * info["c_base"], proj_flat * info["c_base"],
            ])
        out[sid] = (info["anc"], np.asarray(rows_sid, dtype=np.float64))
    return out


def build_training_dataset(records: list, context: dict | None = None, max_windows: int = 50):
    sid_to_grp = infer_groups(records, context)
    grp_to_recs = {}
    for r in records:
        grp_to_recs.setdefault(sid_to_grp[str(r["series_id"])], []).append(r)

    raw_samples = []
    counts = {str(r["series_id"]): 0 for r in records}

    for gid, grecs in grp_to_recs.items():
        raw_dict = {str(r["series_id"]): np.asarray([float(v) for v in r["y"] if v is not None], dtype=np.float64) for r in grecs}
        s_dict = {str(r["series_id"]): int(r.get("season_length", 1) or 1) for r in grecs}
        horizons = {str(r["series_id"]): int(r["horizon"]) for r in grecs}
        max_len = max(len(v) for v in raw_dict.values())
        min_h = min(horizons.values())

        offsets = list(range(min_h, min(max_len - 7, min_h + 26), 1)) + list(range(min_h + 26, max_len - 7, 2))
        for off in offsets[:max_windows]:
            active_h = {sid: H for sid, H in horizons.items() if off >= H and len(raw_dict[sid]) - off >= 7}
            if not active_h:
                continue
            fmap = extract_tabular_group(raw_dict, s_dict, back_offset=off, target_horizons=active_h)
            for sid, (anc, X_sid) in fmap.items():
                H = active_h[sid]
                end_t = len(raw_dict[sid]) - off
                y_fut = raw_dict[sid][end_t : end_t + H]
                r_t = y_fut / max(anc, 1e-8)
                win_decay = 0.985 ** (off - H)
                for st_i in range(H):
                    if np.isfinite(r_t[st_i]) and r_t[st_i] > 0:
                        raw_samples.append((sid, X_sid[st_i], float(r_t[st_i]), win_decay))
                        counts[sid] += 1

    X = np.vstack([s[1] for s in raw_samples])
    y = np.array([s[2] for s in raw_samples], dtype=np.float64)
    w_equal = np.array([s[3] / max(counts[s[0]], 1) for s in raw_samples], dtype=np.float64)
    w_mape = w_equal / np.maximum(y, 0.08)
    w_mape /= np.mean(w_mape)
    return X, y, w_mape


def fit_lgbm_ensemble(records: list, context: dict | None = None, seeds=(42, 102, 202, 303)):
    X, y, w_mape = build_training_dataset(records, context)
    models = []
    configs = [
        {"num_leaves": 15, "min_child_samples": 25, "learning_rate": 0.035, "n_estimators": 260, "subsample": 0.8, "colsample_bytree": 0.75, "reg_alpha": 1.0, "reg_lambda": 3.0},
        {"num_leaves": 23, "min_child_samples": 35, "learning_rate": 0.03, "n_estimators": 300, "subsample": 0.75, "colsample_bytree": 0.7, "reg_alpha": 2.0, "reg_lambda": 5.0},
        {"num_leaves": 11, "min_child_samples": 20, "learning_rate": 0.04, "n_estimators": 220, "subsample": 0.85, "colsample_bytree": 0.8, "reg_alpha": 0.5, "reg_lambda": 2.0},
        {"num_leaves": 19, "min_child_samples": 30, "learning_rate": 0.03, "n_estimators": 280, "subsample": 0.8, "colsample_bytree": 0.7, "reg_alpha": 1.5, "reg_lambda": 4.0},
    ]
    for seed, cfg in zip(seeds, configs):
        m = lgb.LGBMRegressor(objective="regression_l1", random_state=seed, subsample_freq=1, n_jobs=2, verbose=-1, **cfg)
        m.fit(X, y, sample_weight=w_mape)
        models.append(m)
    return models


def predict_lgbm_from_models(models: list, records: list, context: dict | None = None) -> dict:
    sid_to_grp = infer_groups(records, context)
    grp_to_recs = {}
    for r in records:
        grp_to_recs.setdefault(sid_to_grp[str(r["series_id"])], []).append(r)
    preds = {}
    for gid, grecs in grp_to_recs.items():
        raw_dict = {str(r["series_id"]): np.asarray([float(v) for v in r["y"] if v is not None], dtype=np.float64) for r in grecs}
        s_dict = {str(r["series_id"]): int(r.get("season_length", 1) or 1) for r in grecs}
        horizons = {str(r["series_id"]): int(r["horizon"]) for r in grecs}
        fmap = extract_tabular_group(raw_dict, s_dict, back_offset=0, target_horizons=horizons)
        for r in grecs:
            sid = str(r["series_id"])
            H = int(r["horizon"])
            if sid in fmap:
                anc, Xs = fmap[sid]
                rp = np.clip(np.mean([m.predict(Xs) for m in models], axis=0), 0.05, 8.0)
                preds[sid] = anc * rp
            else:
                y_arr = raw_dict[sid]
                preds[sid] = np.full(H, float(np.median(y_arr[-min(len(y_arr), 6):])) if len(y_arr) else 0.0)
    return preds


def fit_linear_mape_ensemble(records: list, context: dict | None = None):
    X_raw, y, w_mape = build_training_dataset(records, context)
    mu = np.mean(X_raw, axis=0)
    sd = np.maximum(np.std(X_raw, axis=0), 1e-6)
    Xz = np.clip((X_raw - mu) / sd, -6.0, 6.0)

    models = []
    for alpha in [15.0, 60.0, 200.0]:
        w_cur = w_mape.copy()
        reg = None
        for _ in range(7):
            reg = Ridge(alpha=alpha)
            reg.fit(Xz, y, sample_weight=w_cur)
            err = np.maximum(np.abs(y - reg.predict(Xz)), 0.025)
            w_cur = w_mape / err
            w_cur /= np.mean(w_cur)
        models.append(reg)
    ll_bundle = fit_loglinear_exact_mape(records, context)
    return {"mu": mu, "sd": sd, "models": models, "loglin": ll_bundle}


def predict_linear_from_bundle(lin_bundle: dict, records: list, context: dict | None = None) -> dict:
    mu, sd, models = lin_bundle["mu"], lin_bundle["sd"], lin_bundle["models"]
    sid_to_grp = infer_groups(records, context)
    grp_to_recs = {}
    for r in records:
        grp_to_recs.setdefault(sid_to_grp[str(r["series_id"])], []).append(r)
    preds = {}
    for gid, grecs in grp_to_recs.items():
        raw_dict = {str(r["series_id"]): np.asarray([float(v) for v in r["y"] if v is not None], dtype=np.float64) for r in grecs}
        s_dict = {str(r["series_id"]): int(r.get("season_length", 1) or 1) for r in grecs}
        horizons = {str(r["series_id"]): int(r["horizon"]) for r in grecs}
        fmap = extract_tabular_group(raw_dict, s_dict, back_offset=0, target_horizons=horizons)
        for r in grecs:
            sid = str(r["series_id"])
            H = int(r["horizon"])
            if sid in fmap:
                anc, Xs = fmap[sid]
                Xz = np.clip((Xs - mu) / sd, -6.0, 6.0)
                rp_irls = np.clip(np.median([m.predict(Xz) for m in models], axis=0), 0.08, 6.0)
                if "loglin" in lin_bundle:
                    llb = lin_bundle["loglin"]
                    Xf = _transform_loglin_feats(Xs)
                    Xll = np.clip((Xf - llb["mu"]) / llb["sd"], -6.0, 6.0)
                    rp_ll = np.exp(np.mean([np.clip(th[0] + Xll @ th[1:], -2.5, 2.5) for th in llb["thetas"]], axis=0))
                    rp = (rp_irls ** 0.70) * (rp_ll ** 0.30)
                else:
                    rp = rp_irls
                preds[sid] = anc * rp
            else:
                y_arr = raw_dict[sid]
                preds[sid] = np.full(H, float(np.median(y_arr[-min(len(y_arr), 6):])) if len(y_arr) else 0.0)
    return preds


def _transform_loglin_feats(X: np.ndarray) -> np.ndarray:
    pos_cols = [9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 27, 28, 29, 30, 31, 32, 33, 34]
    return np.hstack([X, np.log(np.clip(X[:, pos_cols], 1e-3, 50.0))])


def fit_loglinear_exact_mape(records: list, context: dict | None = None):
    from scipy.optimize import minimize
    X_raw, y_r, w_mape = build_training_dataset(records, context)
    w_eq = w_mape * np.maximum(y_r, 0.08)
    w_eq /= np.sum(w_eq)

    Xf = _transform_loglin_feats(X_raw)
    mu = np.mean(Xf, axis=0)
    sd = np.maximum(np.std(Xf, axis=0), 1e-6)
    Xz = np.clip((Xf - mu) / sd, -6.0, 6.0)
    log_y = np.log(np.maximum(y_r, 0.04))

    d = Xz.shape[1]
    thetas = []
    delta = 0.015
    for l2_pen in [0.002, 0.008, 0.025]:
        th0 = np.zeros(d + 1, dtype=np.float64)
        th0[0] = float(np.sum(w_eq * log_y) - 0.05)

        def obj_and_grad(th):
            b0, w = th[0], th[1:]
            pred_log = np.clip(b0 + Xz @ w, -3.5, 3.5)
            u = np.clip(pred_log - log_y, -4.0, 4.0)
            exp_u = np.exp(u)
            e = exp_u - 1.0
            abs_e = np.abs(e)
            loss_vec = np.where(abs_e <= delta, 0.5 * (e ** 2) / delta, abs_e - 0.5 * delta)
            dloss_de = np.where(abs_e <= delta, e / delta, np.sign(e))
            g_pred = w_eq * dloss_de * exp_u
            loss = float(np.sum(w_eq * loss_vec) + 0.5 * l2_pen * np.sum(w ** 2))
            grad = np.empty_like(th)
            grad[0] = np.sum(g_pred)
            grad[1:] = Xz.T @ g_pred + l2_pen * w
            return loss, grad

        res = minimize(obj_and_grad, th0, method="L-BFGS-B", jac=True, options={"maxiter": 120})
        thetas.append(res.x)
    return {"mu": mu, "sd": sd, "thetas": thetas}
