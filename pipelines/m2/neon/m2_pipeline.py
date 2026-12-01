#!/usr/bin/env python3
"""
Production M2 5-Family Forecasting Pipeline (v2):
  1. Statistical & State-Space Family (Box-Cox DOTM, Box-Cox AutoARIMA, Box-Cox Damped HW,
     Robust Regularized AR, Non-Parametric RobustMedian with Bayes-optimal MAPE shrinkage)
  2. Dynamic Cross-Series Group Feature Engine (from context.json or frequency, zero hardcoded IDs)
  3. Global Tabular GBDT Family (LightGBM Standalone + Calibrated-Residual with 1/ratio L1W objective)
  4. PyTorch CUDA (L4) Deep Neural Family trained directly with Exact Differentiable MAPE Loss:
       - TabResMLP: Gated Residual Tabular MLP with linear skip on 42 engineered horizon/group features
       - TightResTCNGRU: Dilated Causal 1D-CNN + GRU residual sequence corrector
  5. Global Bagged Harmonic-Weighted Huber Linear Family
  6. Harmonic Cross-Family Blending + Aleatoric & Epistemic Disagreement Bayes-Optimal MAPE Calibration
"""
import warnings
warnings.filterwarnings("ignore")

import os
import json
import pickle
import numpy as np
from scipy.stats import boxcox
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from statsforecast.models import AutoETS, DynamicOptimizedTheta, AutoARIMA, AutoTheta
from sklearn.linear_model import HuberRegressor
from sklearn.preprocessing import StandardScaler
import lightgbm as lgb
import torch
import torch.nn as nn
import torch.nn.functional as F

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
MAX_H = 15
SEQ_LEN = 36


# ============================================================
# Shared Causal Signal Processing & Statistical Utilities
# ============================================================
def seasonality_strength(z: np.ndarray, s: int) -> float:
    if s <= 1 or len(z) < 2 * s:
        return 0.0
    t = np.arange(len(z), dtype=float)
    slope, intercept = np.polyfit(t, z, 1)
    detr = z - (slope * t + intercept)
    seas_means = np.array([np.mean(detr[i::s]) for i in range(s)])
    return float(np.var(seas_means) / (np.var(detr) + 1e-12))


def safe_exp(z_pred: np.ndarray, z_hist: np.ndarray) -> np.ndarray:
    z_min, z_max = float(np.min(z_hist)), float(np.max(z_hist))
    span = max(z_max - z_min, 0.5)
    z_pred = np.clip(np.asarray(z_pred, dtype=float), z_min - 1.5 * span, z_max + 1.5 * span)
    return np.exp(z_pred)


def winsorize_log(z: np.ndarray, s: int, thresh: float = 2.8) -> np.ndarray:
    z = np.asarray(z, dtype=float).copy()
    if len(z) < max(8, s):
        return z
    use_seas = (s > 1) and (len(z) >= 2 * s)
    if use_seas:
        seas = np.array([np.median(z[i::s]) for i in range(s)])
        seas -= np.median(seas)
        zs = z - np.array([seas[i % s] for i in range(len(z))])
    else:
        seas = np.zeros(max(s, 1))
        zs = z.copy()
    med = np.array([np.median(zs[max(0, i - 2):min(len(zs), i + 3)]) for i in range(len(zs))])
    res = zs - med
    mad = 1.4826 * np.median(np.abs(res - np.median(res))) + 1e-6
    clipped = med + np.clip(res, -thresh * mad, thresh * mad)
    if use_seas:
        return clipped + np.array([seas[i % s] for i in range(len(z))])
    return clipped


def robust_clean_log(z: np.ndarray, s: int, thresh: float = 2.4) -> np.ndarray:
    z = np.asarray(z, dtype=float).copy()
    n = len(z)
    if n < 8:
        return z
    use_seas = (s > 1) and (n >= 2 * s) and (seasonality_strength(z, s) >= 0.08)
    if use_seas:
        t = np.arange(n, dtype=float)
        sl0, ic0 = np.polyfit(t, z, 1)
        detr = z - (sl0 * t + ic0)
        seas = np.array([np.median(detr[i::s]) for i in range(s)])
        seas -= np.mean(seas)
        zs = z - np.array([seas[i % s] for i in range(n)])
    else:
        seas = np.zeros(max(s, 1))
        zs = z.copy()
    med = np.empty(n)
    for i in range(n):
        lo = max(0, i - 4)
        hi = min(n, i + 4)
        if hi - lo < 5:
            lo = max(0, hi - 5)
        med[i] = np.median(zs[lo:hi])
    res = zs - med
    mad = 1.4826 * np.median(np.abs(res - np.median(res))) + 1e-4
    cap = min(thresh * mad, 0.85)
    zs_clean = med + np.clip(res, -cap, cap)
    if use_seas:
        return zs_clean + np.array([seas[i % s] for i in range(n)])
    return zs_clean


def trend_safe_clean_log(z: np.ndarray, s: int, thresh: float = 2.6) -> np.ndarray:
    z = np.asarray(z, dtype=float).copy()
    n = len(z)
    if n < 10:
        return z
    t = np.arange(n, dtype=float)
    half = max(3, n // 2)
    sl = float(np.median((z[half:] - z[:n - half]) / float(half)))
    ic = float(np.median(z - sl * t))
    detr = z - (sl * t + ic)
    use_seas = (s > 1) and (n >= 2 * s) and (seasonality_strength(z, s) >= 0.08)
    if use_seas:
        seas = np.array([np.median(detr[i::s]) for i in range(s)])
        seas -= np.mean(seas)
        res_base = detr - np.array([seas[i % s] for i in range(n)])
    else:
        seas = np.zeros(max(s, 1))
        res_base = detr.copy()
    med = np.empty(n)
    for i in range(n):
        lo = max(0, i - 4)
        hi = min(n, i + 4)
        if hi - lo < 5:
            lo = max(0, hi - 5)
        med[i] = np.median(res_base[lo:hi])
    dev = res_base - med
    mad = 1.4826 * np.median(np.abs(dev - np.median(dev))) + 1e-4
    cap = min(thresh * mad, 0.90)
    res_clean = med + np.clip(dev, -cap, cap)
    out = res_clean + (sl * t + ic)
    if use_seas:
        out = out + np.array([seas[i % s] for i in range(n)])
    return out


def estimate_sigma_h2(y: np.ndarray, s: int, h: int) -> np.ndarray:
    z = np.log(np.maximum(np.asarray(y, dtype=float), 1e-6))
    n = len(z)
    use_seas = (s > 1) and (n >= 2 * s) and (seasonality_strength(z, s) >= 0.08)
    if use_seas:
        t = np.arange(n, dtype=float)
        sl0, ic0 = np.polyfit(t, z, 1)
        detr = z - (sl0 * t + ic0)
        seas = np.array([np.median(detr[i::s]) for i in range(s)])
        seas -= np.mean(seas)
        sa = z - np.array([seas[i % s] for i in range(n)])
    else:
        sa = z.copy()
    dsa = np.diff(sa) if n > 1 else np.array([0.0])
    sig1_mad = float(1.4826 * np.median(np.abs(dsa - np.median(dsa))))
    sig1_std = float(np.std(dsa))
    sig1 = 0.5 * sig1_mad + 0.5 * min(sig1_std, 2.0 * max(sig1_mad, 0.05))
    ac1 = float(np.corrcoef(dsa[:-1], dsa[1:])[0, 1]) if len(dsa) > 3 and np.std(dsa[:-1]) > 1e-8 and np.std(dsa[1:]) > 1e-8 else 0.0
    eff_f = float(np.clip(1.0 + 1.8 * ac1, 0.25, 1.8))
    ks = np.arange(1, h + 1, dtype=float)
    return (sig1 ** 2) * (1.0 + eff_f * (ks - 1.0) * 0.22)


def apply_mape_shrink(y_pred: np.ndarray, y_hist: np.ndarray, s: int, c: float = 0.55, max_shift: float = 0.55) -> np.ndarray:
    h = len(y_pred)
    sig_h2 = estimate_sigma_h2(y_hist, s, h)
    shift = -np.minimum(c * sig_h2, max_shift)
    return np.asarray(y_pred, dtype=float) * np.exp(shift)


def infer_dynamic_groups(records, context=None):
    sid_to_rec = {r["series_id"]: r for r in records}
    groups = {}
    if context is not None and "groups" in context:
        for g in context["groups"]:
            members = [s for s in g["series"].keys() if s in sid_to_rec]
            if members:
                groups[g["group_id"]] = members
    assigned = {s for ms in groups.values() for s in ms}
    for r in records:
        if r["series_id"] not in assigned:
            key = f"auto_{r.get('season_length', 1)}"
            groups.setdefault(key, []).append(r["series_id"])
    return groups


# ============================================================
# Family 1: Statistical & State-Space Forecasters
# ============================================================
def fit_boxcox_model(y: np.ndarray, h: int, s: int, model_kind: str, clean: bool = True, lam_bounds=(-0.25, 0.65)):
    y = np.asarray(y, dtype=float)
    z_raw = np.log(np.maximum(y, 1e-6))
    z_clean = robust_clean_log(z_raw, s, thresh=2.4) if clean else z_raw
    y_clean = np.exp(z_clean)

    try:
        _, lam = boxcox(np.maximum(y_clean, 1e-6))
        lam = float(np.clip(lam, lam_bounds[0], lam_bounds[1]))
    except Exception:
        lam = 0.0

    def fwd(arr):
        arr = np.maximum(arr, 1e-6)
        return np.log(arr) if abs(lam) < 1e-3 else (arr ** lam - 1.0) / lam

    def inv(arr):
        if abs(lam) < 1e-3:
            return safe_exp(arr, z_raw)
        val = lam * arr + 1.0
        y_min, y_max = float(np.min(y)), float(np.max(y))
        out = np.where(val > 1e-4, np.maximum(val, 1e-4) ** (1.0 / lam), y_min * 0.25)
        return np.clip(out, y_min * 0.15, y_max * 5.0)

    yt = fwd(y_clean)
    s_eff = s if (len(yt) >= 2 * s and seasonality_strength(z_clean, s) >= 0.08) else 1

    try:
        if model_kind == "dotm":
            p = np.asarray(DynamicOptimizedTheta(season_length=s_eff).fit(yt).predict(h=h)["mean"], dtype=float)
        elif model_kind == "ets":
            p = np.asarray(AutoETS(season_length=s_eff).fit(yt).predict(h=h)["mean"], dtype=float)
        elif model_kind == "theta":
            p = np.asarray(AutoTheta(season_length=s_eff).fit(yt).predict(h=h)["mean"], dtype=float)
        elif model_kind == "arima":
            p = np.asarray(AutoARIMA(season_length=s_eff).fit(yt).predict(h=h)["mean"], dtype=float)
        elif model_kind == "hw_damped":
            if s_eff > 1:
                hw = ExponentialSmoothing(yt, trend="add", damped_trend=True, seasonal="add", seasonal_periods=s_eff).fit(optimized=True)
            else:
                hw = ExponentialSmoothing(yt, trend="add", damped_trend=True, seasonal=None).fit(optimized=True)
            p = np.asarray(hw.forecast(h), dtype=float)
        else:
            raise ValueError(model_kind)
        if not np.all(np.isfinite(p)):
            raise ValueError("non-finite")
        return inv(p)
    except Exception:
        return np.full(h, float(np.median(y[-min(len(y), max(4, s)):])), dtype=float)


def predict_bc_stat(records, kind: str, mape_c: float = 0.55):
    out = {}
    for rec in records:
        y = np.asarray(rec["y"], dtype=float)
        h, s = int(rec["horizon"]), int(rec.get("season_length", 1))
        yp = fit_boxcox_model(y, h, s, kind, clean=True, lam_bounds=(-0.25, 0.65))
        if mape_c > 0:
            yp = apply_mape_shrink(yp, y, s, c=mape_c)
        out[rec["series_id"]] = yp
    return out


def predict_robust_ar_mape(records, mape_c: float = 0.55):
    out = {}
    for rec in records:
        y = np.asarray(rec["y"], dtype=float)
        h, s = int(rec["horizon"]), int(rec.get("season_length", 1))
        z = np.log(np.maximum(y, 1e-6))
        zf = trend_safe_clean_log(z, s, thresh=2.6)
        n = len(zf)
        use_seas = (s > 1) and (n >= 2 * s) and (seasonality_strength(zf, s) >= 0.08)
        if use_seas:
            t = np.arange(n, dtype=float)
            sl, ic = np.polyfit(t, zf, 1)
            detr = zf - (sl * t + ic)
            seas = np.array([np.median(detr[i::s]) for i in range(s)])
            seas -= np.mean(seas)
            sa = zf - np.array([seas[i % s] for i in range(n)])
            seas_fc = np.array([seas[(n + i) % s] for i in range(h)])
        else:
            sa = zf.copy()
            seas_fc = np.zeros(h)
        p_lags = min(3, max(1, n // 6))
        X = np.column_stack([sa[p_lags - k - 1:n - k - 1] for k in range(p_lags)] + [np.ones(n - p_lags)])
        target = sa[p_lags:]
        w = np.exp(np.linspace(-1.0, 0.0, len(target)))
        W = np.diag(w)
        reg = 0.5 * np.eye(X.shape[1])
        reg[-1, -1] = 1e-6
        coef = np.linalg.solve(X.T @ W @ X + reg, X.T @ W @ target)
        buf = list(sa)
        fc_sa = []
        for _ in range(h):
            feat = np.array([buf[-k - 1] for k in range(p_lags)] + [1.0])
            nxt = float(feat @ coef)
            buf.append(nxt)
            fc_sa.append(nxt)
        yp = safe_exp(np.array(fc_sa) + seas_fc, z)
        if mape_c > 0:
            yp = apply_mape_shrink(yp, y, s, c=mape_c)
        out[rec["series_id"]] = yp
    return out


def predict_robust_median_mape(records):
    out = {}
    for rec in records:
        y = np.asarray(rec["y"], dtype=float)
        h, s = int(rec["horizon"]), int(rec.get("season_length", 1))
        n = len(y)
        z = np.log(np.maximum(y, 1e-6))
        use_seas = (s > 1) and (n >= 2 * s) and (seasonality_strength(z, s) >= 0.08)
        if use_seas:
            t = np.arange(n, dtype=float)
            sl0, ic0 = np.polyfit(t, z, 1)
            detr = z - (sl0 * t + ic0)
            seas = np.array([np.median(detr[i::s]) for i in range(s)], dtype=float)
            seas -= np.mean(seas)
            sa = z - np.array([seas[i % s] for i in range(n)])
            seas_fc = np.array([seas[(n + k) % s] for k in range(h)], dtype=float)
        else:
            sa = z.copy()
            seas_fc = np.zeros(h, dtype=float)

        dsa = np.diff(sa) if n > 1 else np.array([0.0])
        sigma_1 = float(1.4826 * np.median(np.abs(dsa - np.median(dsa))))
        alpha = float(np.clip(0.55 / (1.0 + 3.0 * sigma_1), 0.12, 0.55))
        lvl = float(sa[0])
        for t_i in range(1, n):
            err = np.clip(sa[t_i] - lvl, -2.5 * max(sigma_1, 0.02), 2.5 * max(sigma_1, 0.02))
            lvl = lvl + alpha * err

        slopes = []
        for k_lag in ([s, 2 * s] if s >= 4 else [4, 8]):
            if n > k_lag + 2:
                yoy = (sa[k_lag:] - sa[:-k_lag]) / float(k_lag)
                rec_yoy = yoy[-min(len(yoy), max(6, s)):]
                slopes.append(float(np.median(rec_yoy)))
        if not slopes:
            slopes = [float(np.median(dsa))]
        raw_slope = float(np.mean(slopes))
        snr = abs(raw_slope) / (sigma_1 / np.sqrt(max(1.0, min(n, 2 * s))) + 1e-6)
        slope = raw_slope * (snr ** 2 / (snr ** 2 + 2.0))
        phi = 0.88 if s >= 12 else 0.82
        phi_pows = np.cumsum([phi ** k for k in range(1, h + 1)])

        ks = np.arange(1, h + 1, dtype=float)
        ac1 = float(np.corrcoef(dsa[:-1], dsa[1:])[0, 1]) if len(dsa) > 3 and np.std(dsa[:-1]) > 1e-8 and np.std(dsa[1:]) > 1e-8 else 0.0
        eff_var_factor = float(np.clip(1.0 + 2.0 * ac1, 0.25, 1.8))
        sigma_h2 = (sigma_1 ** 2) * (1.0 + eff_var_factor * (ks - 1.0) * 0.25)
        mape_shift = -np.minimum(0.55 * sigma_h2, 0.45)

        out[rec["series_id"]] = safe_exp(lvl + slope * phi_pows + seas_fc + mape_shift, z)
    return out


# ============================================================
# Shared Feature Extraction for Global LightGBM, Huber & PyTorch
# ============================================================
def compute_series_prefix_state(y_hist: np.ndarray, s: int):
    y_hist = np.asarray(y_hist, dtype=float)
    n = len(y_hist)
    z = np.log(np.maximum(y_hist, 1e-6))
    z_w = winsorize_log(z, s, thresh=2.8)
    sstr = seasonality_strength(z_w, s)
    use_seas = (s > 1) and (n >= 2 * s) and (sstr >= 0.08)

    if s > 1 and n >= s:
        t = np.arange(n, dtype=float)
        sl0, ic0 = np.polyfit(t, z_w, 1)
        detr = z_w - (sl0 * t + ic0)
        prof = np.zeros(s, dtype=float)
        for p in range(s):
            vals = [detr[idx] for idx in range(n) if (idx - n) % s == p]
            prof[p] = float(np.median(vals)) if vals else 0.0
        prof -= np.mean(prof)
    else:
        prof = np.zeros(max(s, 1), dtype=float)

    if use_seas:
        sa = np.array([z_w[idx] - prof[(idx - n) % s] for idx in range(n)], dtype=float)
    else:
        sa = z_w.copy()
        prof = np.zeros(max(s, 1), dtype=float)

    win = min(n, max(4, s))
    sa_med_1y = float(np.median(sa[-win:]))
    dsa = np.diff(sa) if n > 1 else np.array([0.0])
    vol = float(1.4826 * np.median(np.abs(dsa - np.median(dsa)))) + 1e-4
    std_d = float(np.std(dsa)) + 1e-4
    ac1 = float(np.corrcoef(dsa[:-1], dsa[1:])[0, 1]) if len(dsa) > 3 and np.std(dsa[:-1]) > 1e-8 and np.std(dsa[1:]) > 1e-8 else 0.0

    alpha = float(np.clip(0.50 / (1.0 + 2.5 * vol), 0.15, 0.50))
    ewma = float(sa[0])
    for i in range(1, n):
        err = np.clip(sa[i] - ewma, -2.5 * max(vol, 0.02), 2.5 * max(vol, 0.02))
        ewma += alpha * err

    ewma_fast, ewma_slow = float(sa[0]), float(sa[0])
    for i in range(1, n):
        ewma_fast = 0.5 * sa[i] + 0.5 * ewma_fast
        ewma_slow = 0.15 * sa[i] + 0.85 * ewma_slow

    def slope_over(k):
        if n <= k:
            return float((sa[-1] - sa[0]) / max(1, n - 1))
        return float((np.median(sa[-min(3, k):]) - np.median(sa[-k - min(3, k):-k])) / float(k))

    sl_short = slope_over(max(2, s // 4))
    sl_half = slope_over(max(3, s // 2))
    sl_1y = slope_over(s)
    sl_2y = slope_over(2 * s)
    if n > s + 2:
        yoy = (sa[s:] - sa[:-s]) / float(s)
        sl_yoy_med = float(np.median(yoy[-min(len(yoy), s):]))
        sl_yoy_all = float(np.median(yoy))
    else:
        sl_yoy_med = sl_1y
        sl_yoy_all = sl_1y

    y_sa = np.exp(sa)
    if n > s:
        lin_slope_norm = float((np.median(y_sa[-min(3, s):]) - np.median(y_sa[-s - min(3, s):-s])) / (float(s) * max(np.exp(ewma), 1e-6)))
    else:
        lin_slope_norm = sl_1y

    z_mean_all = float(np.mean(sa))
    z_std_all = float(np.std(sa)) + 1e-4
    return {
        "n": n, "s": s, "z": z, "sa": sa, "prof": prof, "use_seas": float(use_seas),
        "sstr": sstr, "ewma": ewma, "sa_med_1y": sa_med_1y,
        "ewma_fast_diff": ewma_fast - ewma, "ewma_slow_diff": ewma_slow - ewma,
        "vol": vol, "std_d": std_d, "ac1": ac1,
        "sl_short": sl_short, "sl_half": sl_half, "sl_1y": sl_1y, "sl_2y": sl_2y,
        "sl_yoy_med": sl_yoy_med, "sl_yoy_all": sl_yoy_all, "lin_slope_norm": lin_slope_norm,
        "z_pos_all": (ewma - z_mean_all) / z_std_all,
        "last_vs_ewma": float(sa[-1] - ewma), "last_raw_vs_win": float(z[-1] - z_w[-1]),
        "lag1": float(sa[-1] - ewma),
        "lag2": float(sa[-2] - ewma) if n >= 2 else 0.0,
        "lag3": float(sa[-3] - ewma) if n >= 3 else 0.0,
        "lags": float(sa[-s] - ewma) if n >= s else 0.0,
    }


def make_standalone_lgb_row(st, step: int, grp_trend: float, grp_seas_step: float, grp_vol: float):
    s, n = st["s"], st["n"]
    h_frac = float(step) / float(max(s, 1))
    phi = 0.88 if s >= 12 else 0.82
    damp_mult = float(np.sum([phi ** k for k in range(1, step + 1)]))
    seas_val = float(st["prof"][(step - 1) % s]) if s > 1 else 0.0
    z = st["z"]
    idx_1y = n + step - 1 - s
    idx_2y = n + step - 1 - 2 * s
    s_lag1y = float(z[idx_1y] - st["ewma"]) if 0 <= idx_1y < n else seas_val
    s_lag2y = float(z[idx_2y] - st["ewma"]) if 0 <= idx_2y < n else s_lag1y
    eff_f = float(np.clip(1.0 + 2.0 * st["ac1"], 0.25, 1.8))
    sig_h = st["vol"] * np.sqrt(1.0 + eff_f * (step - 1.0) * 0.25)
    extrap_lin = float(np.log(np.clip(1.0 + st["lin_slope_norm"] * damp_mult, 0.2, 5.0)))
    return [
        float(step), np.log1p(step), h_frac, float(s == 4), float(n), np.log(float(n)),
        st["use_seas"], st["sstr"], seas_val, s_lag1y - seas_val, s_lag2y - seas_val, s_lag1y - s_lag2y,
        st["sa_med_1y"] - st["ewma"], st["ewma_fast_diff"], st["ewma_slow_diff"],
        st["vol"], st["std_d"], sig_h, sig_h ** 2, st["ac1"],
        st["sl_short"], st["sl_half"], st["sl_1y"], st["sl_2y"], st["sl_yoy_med"], st["sl_yoy_all"],
        st["sl_1y"] - st["sl_2y"], st["sl_yoy_med"] * damp_mult, st["sl_1y"] * damp_mult,
        st["sl_2y"] * damp_mult, extrap_lin, grp_trend * damp_mult,
        st["z_pos_all"], st["last_vs_ewma"], st["last_raw_vs_win"],
        st["lag1"], st["lag2"], st["lag3"], st["lags"],
        grp_trend, grp_seas_step, grp_vol,
    ]


def build_standalone_lgb_features(records, context=None, train=True):
    groups = infer_dynamic_groups(records, context)
    sid_to_group = {m: gid for gid, ms in groups.items() for m in ms}
    sid_to_rec = {r["series_id"]: r for r in records}
    st_cache = {}

    def get_st(sid, back):
        k = (sid, back)
        if k not in st_cache:
            r = sid_to_rec[sid]
            yf = np.asarray(r["y"], float)
            s = int(r["season_length"])
            cut = len(yf) - back
            st_cache[k] = None if (back > 0 and cut < max(8, s if s >= 12 else 6)) else compute_series_prefix_state(yf[:cut], s)
        return st_cache[k]

    def get_g(sid, back, step):
        gid = sid_to_group.get(sid)
        s = int(sid_to_rec[sid]["season_length"])
        trs, svs, vols = [], [], []
        for pid in groups.get(gid, []):
            if pid == sid or int(sid_to_rec[pid]["season_length"]) != s:
                continue
            pst = get_st(pid, back)
            if pst is not None:
                trs.append(pst["sl_yoy_med"])
                svs.append(float(pst["prof"][(step - 1) % s]) if s > 1 else 0.0)
                vols.append(pst["vol"])
        if trs:
            return float(np.median(trs)), float(np.median(svs)), float(np.median(vols))
        st = get_st(sid, back)
        return st["sl_yoy_med"], (float(st["prof"][(step - 1) % s]) if s > 1 else 0.0), st["vol"]

    X_tr, y_r, y_l, w_tr = [], [], [], []
    X_te, te_meta = [], []
    for rec in records:
        sid = rec["series_id"]
        yf = np.asarray(rec["y"], float)
        nf, h, s = len(yf), int(rec["horizon"]), int(rec["season_length"])
        if train:
            min_h = max(12, s) if s >= 12 else max(8, 2 * s)
            mb = nf - min_h
            backs = list(range(1, min(mb, 64) + 1)) if mb > 0 else []
            s_rows = []
            for back in backs:
                st = get_st(sid, back)
                if st is None:
                    continue
                cut = nf - back
                ah = min(h, back)
                rw = float(np.exp(-0.025 * back))
                for step in range(1, ah + 1):
                    yt = yf[cut + step - 1]
                    if yt <= 0:
                        continue
                    gt, gs, gv = get_g(sid, back, step)
                    sv = float(st["prof"][(step - 1) % s]) if s > 1 else 0.0
                    la = st["ewma"] + sv
                    rc = float(np.clip(yt / max(np.exp(la), 1e-6), 0.1, 10.0))
                    s_rows.append((make_standalone_lgb_row(st, step, gt, gs, gv), rc, float(np.log(rc)), rw))
            if s_rows:
                tw = sum(r[3] for r in s_rows)
                for f_row, rc, lc, rw in s_rows:
                    X_tr.append(f_row); y_r.append(rc); y_l.append(lc); w_tr.append(rw / max(tw, 1e-9))

        st0 = get_st(sid, 0)
        for step in range(1, h + 1):
            gt, gs, gv = get_g(sid, 0, step)
            sv = float(st0["prof"][(step - 1) % s]) if s > 1 else 0.0
            X_te.append(make_standalone_lgb_row(st0, step, gt, gs, gv))
            te_meta.append((sid, step, st0["ewma"] + sv, float(np.min(st0["z"])), float(np.max(st0["z"]))))

    if not train:
        return np.asarray(X_te, np.float32), te_meta
    return (np.asarray(X_tr, np.float32), np.asarray(y_r, np.float32), np.asarray(y_l, np.float32),
            np.asarray(w_tr, np.float32), np.asarray(X_te, np.float32), te_meta)


def compute_calibrated_anchor(y_hist: np.ndarray, h: int, s: int) -> np.ndarray:
    yp = fit_boxcox_model(y_hist, h, s, "dotm", clean=True, lam_bounds=(-0.25, 0.65))
    yp = apply_mape_shrink(yp, y_hist, s, c=0.55)
    return np.log(np.maximum(yp, 1e-6))


def build_calres_features(records, context=None, train=True, stride=2, max_back_cap=52):
    groups = infer_dynamic_groups(records, context)
    sid_to_group = {m: gid for gid, ms in groups.items() for m in ms}
    sid_to_rec = {r["series_id"]: r for r in records}
    st_cache, anc_cache = {}, {}

    def get_st(sid, back):
        k = (sid, back)
        if k not in st_cache:
            r = sid_to_rec[sid]
            yf = np.asarray(r["y"], float)
            s = int(r["season_length"])
            cut = len(yf) - back
            st_cache[k] = None if (back > 0 and cut < max(12, s if s >= 12 else 8)) else compute_series_prefix_state(yf[:cut], s)
        return st_cache[k]

    def get_anc(sid, back):
        k = (sid, back)
        if k not in anc_cache:
            r = sid_to_rec[sid]
            yf = np.asarray(r["y"], float)
            cut = len(yf) - back
            anc_cache[k] = compute_calibrated_anchor(yf[:cut], int(r["horizon"]), int(r["season_length"]))
        return anc_cache[k]

    def get_grp(sid, back):
        gid = sid_to_group.get(sid)
        s = int(sid_to_rec[sid]["season_length"])
        trs, vols, profs = [], [], []
        for pid in groups.get(gid, []):
            if pid == sid or int(sid_to_rec[pid]["season_length"]) != s:
                continue
            pst = get_st(pid, back)
            if pst is not None:
                trs.append(pst["sl_yoy_med"]); vols.append(pst["vol"]); profs.append(pst["prof"])
        st = get_st(sid, back)
        g_tr = float(np.median(trs)) if trs else st["sl_yoy_med"]
        g_vol = float(np.median(vols)) if vols else st["vol"]
        if profs:
            gp = np.median(np.vstack(profs), axis=0)
            gp -= np.mean(gp)
        else:
            gp = st["prof"].copy()
        return g_tr, g_vol, gp

    def mk_origin(st, log_anc, g_tr, g_vol, g_prof, h):
        s, n, ewma, sa, z = st["s"], st["n"], st["ewma"], st["sa"], st["z"]
        seq = np.zeros((4, SEQ_LEN), dtype=np.float32)
        L = min(n, SEQ_LEN)
        seq[0, SEQ_LEN - L:] = np.clip(sa[-L:] - ewma, -3.0, 3.0)
        seq[1, SEQ_LEN - L:] = np.clip(z[-L:] - ewma, -3.0, 3.0)
        if L > 1:
            seq[2, SEQ_LEN - L + 1:] = np.clip(np.diff(sa[-L:]), -2.0, 2.0)
        seq[3, SEQ_LEN - L:] = 1.0

        anc_f = np.zeros((4, MAX_H), dtype=np.float32)
        sig_h2 = estimate_sigma_h2(np.exp(z), s, MAX_H)
        for k in range(MAX_H):
            ak = log_anc[k] if k < len(log_anc) else log_anc[-1]
            sv = float(st["prof"][k % s]) if s > 1 else 0.0
            gv = float(g_prof[k % s]) if s > 1 else 0.0
            anc_f[0, k] = float(np.clip(ak - ewma - sv, -2.0, 2.0))
            anc_f[1, k] = sv
            anc_f[2, k] = gv - sv
            anc_f[3, k] = float(np.clip(sig_h2[k], 0.0, 2.0))

        anc_sl = float((log_anc[-1] - ewma) / max(1, len(log_anc)))
        ctx = np.array([
            float(s == 4), float(h) / 15.0, np.log(float(n)) / 5.5,
            st["use_seas"], st["sstr"],
            np.clip(st["vol"], 0.0, 2.0), np.clip(st["std_d"], 0.0, 2.0),
            np.clip(st["ac1"], -1.0, 1.0),
            np.clip(st["sl_short"], -0.5, 0.5), np.clip(st["sl_half"], -0.5, 0.5),
            np.clip(st["sl_1y"], -0.5, 0.5), np.clip(st["sl_2y"], -0.5, 0.5),
            np.clip(st["sl_yoy_med"], -0.5, 0.5), np.clip(st["lin_slope_norm"], -0.5, 0.5),
            np.clip(g_tr, -0.5, 0.5), np.clip(g_vol, 0.0, 2.0),
            np.clip(anc_sl, -0.5, 0.5), np.clip(anc_sl - g_tr, -0.5, 0.5),
            np.clip(anc_sl - st["sl_yoy_med"], -0.5, 0.5),
            np.clip(st["z_pos_all"], -3.0, 3.0), np.clip(st["sa_med_1y"] - ewma, -1.5, 1.5),
            np.clip(st["ewma_fast_diff"], -1.5, 1.5), np.clip(st["last_vs_ewma"], -1.5, 1.5),
            np.clip(st["last_raw_vs_win"], -2.0, 2.0), float(n < 3 * s),
        ], dtype=np.float32)
        return seq, ctx, anc_f

    lgb_X_tr, lgb_y_r, lgb_y_l, lgb_w = [], [], [], []
    lgb_X_te, lgb_meta = [], []
    nn_seq, nn_ctx, nn_anc, nn_y, nn_m, nn_w = [], [], [], [], [], []
    te_seq, te_ctx, te_anc, te_meta = [], [], [], []

    for rec in records:
        sid = rec["series_id"]
        yf = np.asarray(rec["y"], float)
        nf, h, s = len(yf), int(rec["horizon"]), int(rec["season_length"])
        if train:
            min_h = max(14, s + 2) if s >= 12 else max(10, 2 * s)
            mb = nf - min_h
            backs = [] if mb <= 0 else sorted(set(list(range(1, min(mb, 6) + 1)) + list(range(1, min(mb, max_back_cap) + 1, stride))))
            n_it, l_it = [], []
            for back in backs:
                st = get_st(sid, back)
                if st is None:
                    continue
                cut = nf - back
                ah = min(h, back)
                if ah < 1:
                    continue
                la = get_anc(sid, back)
                gtr, gvol, gprof = get_grp(sid, back)
                seq, ctx, af = mk_origin(st, la, gtr, gvol, gprof, h)
                yt = np.zeros(MAX_H, np.float32); mt = np.zeros(MAX_H, np.float32)
                rw = float(np.exp(-0.025 * back))
                for k in range(ah):
                    yv = yf[cut + k]
                    if yv > 0:
                        dl = float(np.clip(np.log(yv) - la[k], -2.0, 2.0))
                        yt[k] = dl; mt[k] = 1.0
                        step = k + 1
                        rf = list(ctx) + [float(step), np.log1p(step), float(step) / float(max(s, 1)),
                                          float(af[0, k]), float(af[1, k]), float(af[2, k]), float(af[3, k]), float(np.sqrt(af[3, k]))]
                        l_it.append((rf, float(np.exp(dl)), dl, rw))
                if np.sum(mt) > 0:
                    n_it.append((seq, ctx, af, yt, mt, rw))
            if n_it:
                tw = sum(it[5] for it in n_it)
                for seq, ctx, af, yt, mt, rw in n_it:
                    nn_seq.append(seq); nn_ctx.append(ctx); nn_anc.append(af)
                    nn_y.append(yt); nn_m.append(mt); nn_w.append(rw / max(tw, 1e-9))
            if l_it:
                tw = sum(it[3] for it in l_it)
                for rf, rc, dl, rw in l_it:
                    lgb_X_tr.append(rf); lgb_y_r.append(rc); lgb_y_l.append(dl); lgb_w.append(rw / max(tw, 1e-9))

        st0 = get_st(sid, 0)
        la0 = get_anc(sid, 0)
        gtr0, gvol0, gprof0 = get_grp(sid, 0)
        seq0, ctx0, af0 = mk_origin(st0, la0, gtr0, gvol0, gprof0, h)
        te_seq.append(seq0); te_ctx.append(ctx0); te_anc.append(af0)
        te_meta.append((sid, h, la0, float(np.min(st0["z"])), float(np.max(st0["z"]))))
        for k in range(h):
            step = k + 1
            rf = list(ctx0) + [float(step), np.log1p(step), float(step) / float(max(s, 1)),
                               float(af0[0, k]), float(af0[1, k]), float(af0[2, k]), float(af0[3, k]), float(np.sqrt(af0[3, k]))]
            lgb_X_te.append(rf)
            lgb_meta.append((sid, step, float(la0[k]), float(np.min(st0["z"])), float(np.max(st0["z"]))))

    out = {
        "lgb_te": (np.asarray(lgb_X_te, np.float32), lgb_meta),
        "nn_te": {
            "seq": np.asarray(te_seq, np.float32),
            "ctx_raw": np.asarray(te_ctx, np.float32),
            "anc": np.asarray(te_anc, np.float32),
            "meta": te_meta,
        },
    }
    if train:
        out["lgb_tr"] = (np.asarray(lgb_X_tr, np.float32), np.asarray(lgb_y_r, np.float32),
                         np.asarray(lgb_y_l, np.float32), np.asarray(lgb_w, np.float32))
        out["nn_tr"] = {
            "seq": np.asarray(nn_seq, np.float32),
            "ctx_raw": np.asarray(nn_ctx, np.float32),
            "anc": np.asarray(nn_anc, np.float32),
            "y": np.asarray(nn_y, np.float32),
            "mask": np.asarray(nn_m, np.float32),
            "w": np.asarray(nn_w, np.float32),
        }
    return out


# ============================================================
# Family 4: PyTorch CUDA Neural Architectures (Exact MAPE Loss)
# ============================================================
def exact_mape_loss(pred_delta, true_delta, mask, sample_w):
    diff = torch.clamp(pred_delta - true_delta, -3.5, 3.5)
    mape_elem = torch.sqrt((1.0 - torch.exp(diff)) ** 2 + 1e-6) - 1e-3
    per_sample = (mape_elem * mask).sum(dim=1) / torch.clamp(mask.sum(dim=1), min=1.0)
    return (per_sample * sample_w).sum() / torch.clamp(sample_w.sum(), min=1e-9)


def exact_step_mape_loss(pred_log, true_log, sample_w):
    diff = torch.clamp(pred_log - true_log, -3.5, 3.5)
    elem = torch.sqrt((1.0 - torch.exp(diff)) ** 2 + 1e-6) - 1e-3
    return (elem * sample_w).sum() / torch.clamp(sample_w.sum(), min=1e-9)


class TabResMLP(nn.Module):
    def __init__(self, in_dim=42, hidden=96, dropout=0.25):
        super().__init__()
        self.in_proj = nn.Sequential(nn.Linear(in_dim, hidden), nn.LayerNorm(hidden), nn.SiLU(), nn.Dropout(dropout))
        self.b1 = nn.Sequential(nn.Linear(hidden, hidden), nn.LayerNorm(hidden), nn.SiLU(), nn.Dropout(dropout), nn.Linear(hidden, hidden))
        self.b2 = nn.Sequential(nn.Linear(hidden, hidden), nn.LayerNorm(hidden), nn.SiLU(), nn.Dropout(dropout), nn.Linear(hidden, hidden))
        self.head = nn.Linear(hidden, 1)
        self.lin_skip = nn.Linear(in_dim, 1)

    def forward(self, x):
        h = self.in_proj(x)
        h = h + 0.5 * self.b1(h)
        h = h + 0.5 * self.b2(h)
        return (self.lin_skip(x) + self.head(h)).squeeze(-1)


class TightResTCNGRU(nn.Module):
    def __init__(self, ctx_dim=25, hidden=40, dropout=0.35):
        super().__init__()
        self.conv1 = nn.Conv1d(4, 20, kernel_size=3, padding=2, dilation=1)
        self.conv2 = nn.Conv1d(20, 20, kernel_size=3, padding=4, dilation=2)
        self.norm1 = nn.GroupNorm(4, 20)
        self.norm2 = nn.GroupNorm(4, 20)
        self.gru = nn.GRU(20, hidden, num_layers=1, batch_first=True)
        self.ctx_enc = nn.Sequential(nn.Linear(ctx_dim, 20), nn.LayerNorm(20), nn.GELU(), nn.Dropout(dropout))
        self.h_emb = nn.Embedding(MAX_H, 8)
        self.head = nn.Sequential(
            nn.Linear(hidden + 20 + 8 + 4, 32), nn.LayerNorm(32), nn.GELU(), nn.Dropout(dropout), nn.Linear(32, 1)
        )
        nn.init.zeros_(self.head[-1].weight); nn.init.zeros_(self.head[-1].bias)

    def forward(self, seq, ctx, anc):
        T = seq.size(2)
        x = F.gelu(self.norm1(self.conv1(seq)[:, :, :T]))
        x = x + F.gelu(self.norm2(self.conv2(x)[:, :, :T]))
        _, h_last = self.gru(x.transpose(1, 2))
        h_seq = h_last.squeeze(0)
        h_ctx = self.ctx_enc(ctx)
        B = seq.size(0)
        he = self.h_emb(torch.arange(MAX_H, device=seq.device)).unsqueeze(0).expand(B, -1, -1)
        base = torch.cat([h_seq, h_ctx], dim=1).unsqueeze(1).expand(-1, MAX_H, -1)
        inp = torch.cat([base, he, anc.transpose(1, 2)], dim=-1)
        return 0.28 * torch.tanh(self.head(inp).squeeze(-1))


# ============================================================
# Training & Inference Helpers for Saved Artifacts
# ============================================================
def fit_all_global_artifacts(records, context=None, artifact_dir="/work/artifacts",
                             ensemble_weights=None, c_hist=0.30, c_ens=1.30, blend_mode="harm"):
    os.makedirs(artifact_dir, exist_ok=True)

    # 1. Shared 42-feature standalone tabular dataset -> LightGBM, HuberBag, PyTorch TabResMLP!
    X_tr, y_r, y_l, w_tr, _, _ = build_standalone_lgb_features(records, context, train=True)
    w_eff = w_tr * np.clip(1.0 / np.maximum(y_r, 0.2), 0.2, 5.0)

    # 1A. Standalone Global LightGBM (L1 weighted by 1/ratio)
    lgb_st_models = []
    for seed in range(5):
        m = lgb.LGBMRegressor(
            objective="regression_l1", n_estimators=220, learning_rate=0.035,
            num_leaves=15, max_depth=4, min_child_samples=35,
            subsample=0.8, subsample_freq=1, colsample_bytree=0.75,
            reg_alpha=1.0, reg_lambda=5.0, random_state=42 + 101 * seed, n_jobs=4, verbose=-1
        )
        m.fit(X_tr, y_l, sample_weight=w_eff)
        lgb_st_models.append(m)
    with open(os.path.join(artifact_dir, "lgbm_standalone.pkl"), "wb") as f:
        pickle.dump(lgb_st_models, f)

    # 1B. Family 5: Global Bagged Harmonic-Weighted Huber Linear
    X_tr_c = np.clip(np.nan_to_num(X_tr, 0.0), -10.0, 10.0)
    sc_lin = StandardScaler()
    X_tr_s = sc_lin.fit_transform(X_tr_c)
    w_lin = w_tr * np.clip(1.0 / np.maximum(y_r, 0.25), 0.25, 4.0)
    huber_models = []
    for eps, alpha in [(1.05, 10.0), (1.15, 25.0), (1.35, 50.0)]:
        hm = HuberRegressor(epsilon=eps, alpha=alpha, max_iter=350)
        hm.fit(X_tr_s, y_l, sample_weight=w_lin)
        huber_models.append(hm)
    with open(os.path.join(artifact_dir, "huber_bag.pkl"), "wb") as f:
        pickle.dump({"scaler": sc_lin, "models": huber_models}, f)

    # 1C. Family 4A: PyTorch CUDA L4 Gated Residual Tabular MLP (Exact MAPE Loss)
    mu_tab = X_tr_c.mean(axis=0, keepdims=True)
    sd_tab = X_tr_c.std(axis=0, keepdims=True) + 1e-5
    Xt = torch.tensor((X_tr_c - mu_tab) / sd_tab, dtype=torch.float32, device=DEVICE)
    yt = torch.tensor(y_l, dtype=torch.float32, device=DEVICE)
    wt = torch.tensor(w_tr, dtype=torch.float32, device=DEVICE)
    Nt = Xt.size(0); bst = min(1024, Nt)
    tab_states = []
    for seed in range(6):
        torch.manual_seed(500 + 43 * seed)
        model = TabResMLP(in_dim=Xt.size(1)).to(DEVICE)
        opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=4e-2)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=65, eta_min=1.5e-4)
        model.train()
        for ep in range(65):
            perm = torch.randperm(Nt, device=DEVICE)
            for st_i in range(0, Nt, bst):
                idx = perm[st_i:st_i + bst]
                opt.zero_grad(set_to_none=True)
                loss = exact_step_mape_loss(model(Xt[idx]), yt[idx], wt[idx])
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                opt.step()
            sched.step()
        tab_states.append({k: v.detach().cpu() for k, v in model.state_dict().items()})
    torch.save({"states": tab_states, "mu": mu_tab, "sd": sd_tab, "in_dim": int(Xt.size(1))},
               os.path.join(artifact_dir, "torch_tabresmlp.pt"))

    # 2. Calibrated-Residual LightGBM + PyTorch CUDA TightResTCNGRU
    cr = build_calres_features(records, context, train=True, stride=2, max_back_cap=52)
    Xc_tr, yc_r, yc_l, wc_tr = cr["lgb_tr"]
    wc_eff = wc_tr * np.clip(1.0 / np.maximum(yc_r, 0.25), 0.25, 4.0)
    lgb_cr_models = []
    for seed in range(5):
        m = lgb.LGBMRegressor(
            objective="regression_l1", n_estimators=120, learning_rate=0.025,
            num_leaves=7, max_depth=3, min_child_samples=55,
            subsample=0.75, subsample_freq=1, colsample_bytree=0.7,
            reg_alpha=3.0, reg_lambda=20.0, random_state=42 + 101 * seed, n_jobs=4, verbose=-1
        )
        m.fit(Xc_tr, yc_l, sample_weight=wc_eff)
        lgb_cr_models.append(m)
    with open(os.path.join(artifact_dir, "lgbm_calres.pkl"), "wb") as f:
        pickle.dump(lgb_cr_models, f)

    nn_tr = cr["nn_tr"]
    mu_cr = nn_tr["ctx_raw"].mean(axis=0, keepdims=True)
    sd_cr = nn_tr["ctx_raw"].std(axis=0, keepdims=True) + 1e-5
    tr_seq = torch.tensor(nn_tr["seq"], device=DEVICE)
    tr_ctx = torch.tensor((nn_tr["ctx_raw"] - mu_cr) / sd_cr, device=DEVICE)
    tr_anc = torch.tensor(nn_tr["anc"], device=DEVICE)
    tr_y = torch.tensor(nn_tr["y"], device=DEVICE)
    tr_m = torch.tensor(nn_tr["mask"], device=DEVICE)
    tr_w = torch.tensor(nn_tr["w"], device=DEVICE)
    N = tr_seq.size(0); bs = min(512, N)
    cr_states = []
    for seed in range(5):
        torch.manual_seed(400 + 37 * seed)
        model = TightResTCNGRU().to(DEVICE)
        opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=8e-2)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=50, eta_min=1e-4)
        model.train()
        for ep in range(50):
            perm = torch.randperm(N, device=DEVICE)
            for st_i in range(0, N, bs):
                idx = perm[st_i:st_i + bs]
                opt.zero_grad(set_to_none=True)
                pred = model(tr_seq[idx], tr_ctx[idx], tr_anc[idx])
                loss = exact_mape_loss(pred, tr_y[idx], tr_m[idx], tr_w[idx]) + 0.08 * torch.mean(pred ** 2)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.5)
                opt.step()
            sched.step()
        cr_states.append({k: v.detach().cpu() for k, v in model.state_dict().items()})
    torch.save({"states": cr_states, "mu": mu_cr, "sd": sd_cr}, os.path.join(artifact_dir, "torch_calres.pt"))

    if ensemble_weights is None:
        ensemble_weights = {
            "Torch_TabResMLP_MAPE": 0.1572,
            "RobustMedian_MAPE": 0.1448,
            "BC_ARIMA_MAPE": 0.1278,
            "BC_DOTM_MAPE": 0.1124,
            "Torch_CalRes_TCNGRU": 0.0971,
            "LGBM_CalRes_L1W": 0.0964,
            "LGBM_Standalone_L1W": 0.0934,
            "Log_RobustAR_MAPE": 0.0835,
            "BC_HWDamp_MAPE": 0.0461,
            "Global_HuberBag_L1W": 0.0414,
        }
    cfg = {"weights": ensemble_weights, "blend_mode": blend_mode, "c_hist": c_hist, "c_ens": c_ens}
    with open(os.path.join(artifact_dir, "ensemble_config.json"), "w") as f:
        json.dump(cfg, f, indent=2)
    return cfg


def predict_full_ensemble(records, context=None, artifact_dir="/work/artifacts"):
    cfg_path = os.path.join(artifact_dir, "ensemble_config.json")
    if not os.path.exists(cfg_path):
        fit_all_global_artifacts(records, context, artifact_dir=artifact_dir)

    with open(cfg_path, "r") as f:
        cfg = json.load(f)
    weights = cfg["weights"]
    blend_mode = cfg.get("blend_mode", "harm")
    c_hist = float(cfg.get("c_hist", 0.30))
    c_ens = float(cfg.get("c_ens", 1.30))

    preds_by_model = {}

    # Family 1: Statistical & State-Space (always fit fresh on --input!)
    if weights.get("RobustMedian_MAPE", 0) > 0:
        preds_by_model["RobustMedian_MAPE"] = predict_robust_median_mape(records)
    if weights.get("BC_DOTM_MAPE", 0) > 0:
        preds_by_model["BC_DOTM_MAPE"] = predict_bc_stat(records, "dotm", 0.55)
    if weights.get("BC_ARIMA_MAPE", 0) > 0:
        preds_by_model["BC_ARIMA_MAPE"] = predict_bc_stat(records, "arima", 0.55)
    if weights.get("BC_HWDamp_MAPE", 0) > 0:
        preds_by_model["BC_HWDamp_MAPE"] = predict_bc_stat(records, "hw_damped", 0.55)
    if weights.get("Log_RobustAR_MAPE", 0) > 0:
        preds_by_model["Log_RobustAR_MAPE"] = predict_robust_ar_mape(records, 0.55)

    # Shared 42-feature standalone inference -> LightGBM, HuberBag, PyTorch TabResMLP
    need_tab = any(weights.get(k, 0) > 0 for k in ("LGBM_Standalone_L1W", "Global_HuberBag_L1W", "Torch_TabResMLP_MAPE"))
    if need_tab:
        X_te, te_meta = build_standalone_lgb_features(records, context, train=False)
        X_te_c = np.clip(np.nan_to_num(X_te, 0.0), -10.0, 10.0)

        if weights.get("LGBM_Standalone_L1W", 0) > 0:
            with open(os.path.join(artifact_dir, "lgbm_standalone.pkl"), "rb") as f:
                models = pickle.load(f)
            p_log = np.mean(np.vstack([np.clip(m.predict(X_te), -2.5, 2.5) for m in models]), axis=0)
            d = {}
            for i, (sid, step, la, zmin, zmax) in enumerate(te_meta):
                sp = max(zmax - zmin, 0.5)
                d.setdefault(sid, []).append(float(np.exp(np.clip(la + p_log[i], zmin - 1.5 * sp, zmax + 1.5 * sp))))
            preds_by_model["LGBM_Standalone_L1W"] = {sid: np.asarray(v, float) for sid, v in d.items()}

        if weights.get("Global_HuberBag_L1W", 0) > 0:
            with open(os.path.join(artifact_dir, "huber_bag.pkl"), "rb") as f:
                hpack = pickle.load(f)
            X_te_s = hpack["scaler"].transform(X_te_c)
            p_log = np.mean(np.vstack([np.clip(m.predict(X_te_s), -2.0, 2.0) for m in hpack["models"]]), axis=0)
            d = {}
            for i, (sid, step, la, zmin, zmax) in enumerate(te_meta):
                sp = max(zmax - zmin, 0.5)
                d.setdefault(sid, []).append(float(np.exp(np.clip(la + p_log[i], zmin - 1.5 * sp, zmax + 1.5 * sp))))
            preds_by_model["Global_HuberBag_L1W"] = {sid: np.asarray(v, float) for sid, v in d.items()}

        if weights.get("Torch_TabResMLP_MAPE", 0) > 0:
            ckpt = torch.load(os.path.join(artifact_dir, "torch_tabresmlp.pt"), map_location=DEVICE, weights_only=False)
            Xe = torch.tensor((X_te_c - ckpt["mu"]) / ckpt["sd"], dtype=torch.float32, device=DEVICE)
            ps = []
            for st_dict in ckpt["states"]:
                model = TabResMLP(in_dim=ckpt["in_dim"]).to(DEVICE)
                model.load_state_dict(st_dict)
                model.eval()
                with torch.no_grad():
                    ps.append(np.clip(model(Xe).cpu().numpy(), -2.2, 2.2))
            p_log = np.median(np.vstack(ps), axis=0)
            d = {}
            for i, (sid, step, la, zmin, zmax) in enumerate(te_meta):
                sp = max(zmax - zmin, 0.5)
                d.setdefault(sid, []).append(float(np.exp(np.clip(la + p_log[i], zmin - 1.5 * sp, zmax + 1.5 * sp))))
            preds_by_model["Torch_TabResMLP_MAPE"] = {sid: np.asarray(v, float) for sid, v in d.items()}

    # Calibrated-Residual LightGBM & PyTorch CUDA TightResTCNGRU
    if weights.get("LGBM_CalRes_L1W", 0) > 0 or weights.get("Torch_CalRes_TCNGRU", 0) > 0:
        cr = build_calres_features(records, context, train=False)
        if weights.get("LGBM_CalRes_L1W", 0) > 0:
            Xc_te, meta_c = cr["lgb_te"]
            with open(os.path.join(artifact_dir, "lgbm_calres.pkl"), "rb") as f:
                models = pickle.load(f)
            pa = np.median(np.vstack([np.clip(m.predict(Xc_te), -0.35, 0.35) for m in models]), axis=0)
            d = {}
            for i, (sid, step, la, zmin, zmax) in enumerate(meta_c):
                sp = max(zmax - zmin, 0.5)
                d.setdefault(sid, []).append(float(np.exp(np.clip(la + pa[i], zmin - 1.5 * sp, zmax + 1.5 * sp))))
            preds_by_model["LGBM_CalRes_L1W"] = {sid: np.asarray(v, float) for sid, v in d.items()}

        if weights.get("Torch_CalRes_TCNGRU", 0) > 0:
            ckpt = torch.load(os.path.join(artifact_dir, "torch_calres.pt"), map_location=DEVICE, weights_only=False)
            nn_te = cr["nn_te"]
            seq_t = torch.tensor(nn_te["seq"], device=DEVICE)
            ctx_t = torch.tensor((nn_te["ctx_raw"] - ckpt["mu"]) / ckpt["sd"], device=DEVICE)
            anc_t = torch.tensor(nn_te["anc"], device=DEVICE)
            ps = []
            for st_dict in ckpt["states"]:
                model = TightResTCNGRU().to(DEVICE)
                model.load_state_dict(st_dict)
                model.eval()
                with torch.no_grad():
                    ps.append(model(seq_t, ctx_t, anc_t).cpu().numpy())
            agg = np.median(np.stack(ps, axis=0), axis=0)
            d = {}
            for i, (sid, h, la, zmin, zmax) in enumerate(nn_te["meta"]):
                sp = max(zmax - zmin, 0.5)
                d[sid] = np.exp(np.clip(la[:h] + agg[i, :h], zmin - 1.5 * sp, zmax + 1.5 * sp))
            preds_by_model["Torch_CalRes_TCNGRU"] = d

    # Harmonic Blend + Aleatoric & Epistemic Disagreement Bayes-Optimal MAPE Calibration
    active_names = [m for m, w in weights.items() if w > 0 and m in preds_by_model]
    w_vec = np.array([weights[m] for m in active_names], dtype=float)
    w_vec = w_vec / np.sum(w_vec)

    final_out = {}
    for rec in records:
        sid = rec["series_id"]
        y = np.asarray(rec["y"], dtype=float)
        h, s = int(rec["horizon"]), int(rec.get("season_length", 1))
        arrs = np.stack([np.maximum(preds_by_model[m][sid], 1e-6) for m in active_names], axis=0)
        log_arrs = np.log(arrs)
        if blend_mode == "harm":
            yp = 1.0 / np.sum(w_vec[:, None] / arrs, axis=0)
        elif blend_mode == "geom":
            yp = np.exp(np.sum(w_vec[:, None] * log_arrs, axis=0))
        else:
            yp = np.sum(w_vec[:, None] * arrs, axis=0)

        sig_h2 = estimate_sigma_h2(y, s, h)
        mu_l = np.sum(w_vec[:, None] * log_arrs, axis=0)
        var_ens = np.sum(w_vec[:, None] * ((log_arrs - mu_l[None, :]) ** 2), axis=0)
        shift = -(c_hist * sig_h2 + c_ens * var_ens)
        final_out[sid] = yp * np.exp(np.clip(shift, -0.55, 0.15))
    return final_out
