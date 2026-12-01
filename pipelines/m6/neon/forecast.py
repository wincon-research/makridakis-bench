import argparse
import json
import os
import sys
import numpy as np
import pandas as pd
import lightgbm as lgb
import torch

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

from features import (
    extract_features_at_t,
    extract_sequence_at_t,
    har_vol_forecast,
    fhs_probs_at_t,
    multiday_gauss_probs_at_t,
)
from models_nn import (
    CrossSectionalTransformer,
    CorrGraphAttentionNet,
    TemporalCrossNet,
    sinkhorn_doubly_stochastic,
)


def cum_to_probs(F_pred: np.ndarray) -> np.ndarray:
    F = np.clip(F_pred, 0.0, 1.0)
    F_inc = np.maximum.accumulate(F, axis=1)
    F_dec = np.minimum.accumulate(F[:, ::-1], axis=1)[:, ::-1]
    F_mono = np.clip(0.5 * (F_inc + F_dec), 1e-5, 1.0 - 1e-5)
    F_mono = np.maximum.accumulate(F_mono, axis=1)
    p = np.zeros((len(F), 5), dtype=np.float64)
    p[:, 0] = F_mono[:, 0]
    p[:, 1] = F_mono[:, 1] - F_mono[:, 0]
    p[:, 2] = F_mono[:, 2] - F_mono[:, 1]
    p[:, 3] = F_mono[:, 3] - F_mono[:, 2]
    p[:, 4] = 1.0 - F_mono[:, 3]
    p = np.clip(p, 1e-6, 1.0)
    p /= p.sum(axis=1, keepdims=True)
    return p


def project_capped_simplex(v: np.ndarray, cap: float = 1.0, total: float = 1.0) -> np.ndarray:
    lo = float(np.min(v)) - cap - 1.0
    hi = float(np.max(v)) + 1.0
    for _ in range(45):
        mid = 0.5 * (lo + hi)
        if np.sum(np.clip(v - mid, 0.0, cap)) > total:
            lo = mid
        else:
            hi = mid
    return np.clip(v - 0.5 * (lo + hi), 0.0, cap)


def fast_qp_simplex(Q: np.ndarray, cap: float = 0.10, n_iter: int = 300) -> np.ndarray:
    m = Q.shape[0]
    L = float(np.linalg.eigvalsh(Q)[-1]) + 1e-12
    step = 1.0 / L
    w = np.full(m, 1.0 / m)
    y = w.copy()
    tk = 1.0
    for _ in range(n_iter):
        w_new = project_capped_simplex(y - step * (Q @ y), cap=cap, total=1.0)
        tk_new = 0.5 * (1.0 + np.sqrt(1.0 + 4.0 * tk * tk))
        y = w_new + ((tk - 1.0) / tk_new) * (w_new - w)
        w = w_new
        tk = tk_new
    return w


def est_shrunk_ewma_cov(r_hist: np.ndarray, win: int = 252, halflife: float = 90.0, shrink: float = 0.20):
    sub = r_hist[-min(len(r_hist), win):]
    valid_cols = np.isfinite(sub[-min(len(sub), 20):]).all(axis=0)
    x = np.where(np.isfinite(sub), sub, 0.0)
    T = len(x)
    alpha = 1.0 - np.exp(-np.log(2.0) / halflife)
    w = (1.0 - alpha) ** np.arange(T - 1, -1, -1)
    w /= w.sum()
    mu = (w[:, None] * x).sum(axis=0)
    xc = x - mu
    cov = (xc.T * w) @ xc
    sd = np.sqrt(np.maximum(np.diag(cov), 1e-10))
    corr = np.clip(cov / np.outer(sd, sd), -0.999, 0.999)
    np.fill_diagonal(corr, 1.0)
    n = len(corr)
    avg_c = (np.sum(corr) - n) / max(n * (n - 1), 1)
    tgt = np.full_like(corr, avg_c)
    np.fill_diagonal(tgt, 1.0)
    corr_s = (1.0 - shrink) * corr + shrink * tgt
    cov_s = np.outer(sd, sd) * corr_s + 1e-9 * np.eye(n)
    return cov_s, valid_cols


def compute_portfolio_weights(P: np.ndarray, rets_log: np.ndarray, port_cfg: dict) -> np.ndarray:
    rets_simple = np.zeros_like(P)
    rets_simple[1:] = P[1:] / P[:-1] - 1.0
    r_hist = rets_simple[1:]
    valid_now = np.isfinite(P[-1])
    cov, valid_cov = est_shrunk_ewma_cov(r_hist, win=252, halflife=120.0, shrink=0.15)
    v_har = har_vol_forecast(rets_log[1:])
    if bool(port_cfg.get("use_har_vol", True)):
        sd_old = np.sqrt(np.maximum(np.diag(cov), 1e-10))
        corr = cov / np.outer(sd_old, sd_old)
        cov = np.outer(v_har, v_har) * corr + 1e-9 * np.eye(P.shape[1])

    valid = valid_now & valid_cov
    if valid.sum() < 5:
        valid = valid_now
    idx = np.where(valid)[0]
    m = len(idx)
    sc = cov[np.ix_(idx, idx)]
    sd = np.sqrt(np.maximum(np.diag(sc), 1e-10))

    # 1. Maximum Diversification Portfolio (MDP)
    mdp_cap = float(port_cfg["mdp_cap"])
    corr = sc / np.outer(sd, sd) + 0.05 * np.eye(m)
    y_mdp = fast_qp_simplex(corr, cap=min(mdp_cap * 3.0, 1.0), n_iter=300)
    w_mdp_sub = y_mdp / sd
    w_mdp_sub = project_capped_simplex(w_mdp_sub / np.sum(w_mdp_sub), cap=mdp_cap, total=1.0)

    # 2. Capped Global Minimum Variance Portfolio (GMVP)
    gmvp_cap = float(port_cfg["gmvp_cap"])
    sc_reg = sc + 0.05 * np.mean(np.diag(sc)) * np.eye(m)
    w_gmvp_sub = fast_qp_simplex(sc_reg, cap=gmvp_cap, n_iter=300)
    w_gmvp_sub = w_gmvp_sub / np.sum(np.abs(w_gmvp_sub))

    w_base = np.zeros(P.shape[1], dtype=np.float64)
    w_base[idx] = float(port_cfg["mdp_weight"]) * w_mdp_sub + float(port_cfg["gmvp_weight"]) * w_gmvp_sub
    w_base = w_base / np.sum(np.abs(w_base))

    # 3. Validated Multi-Lookback (21, 42, 63) Defensive Bear-Regime Trend Rotation (strictly long-only!)
    if bool(port_cfg.get("use_bear_trend_hedge", True)) and len(P) > 64:
        lbs = port_cfg.get("bear_hedge_lbs", [21, 42, 63])
        strength = float(port_cfg.get("bear_hedge_strength", 0.40))
        g_scale = float(port_cfg.get("bear_hedge_gate", 0.03))
        w_acc = np.zeros_like(w_base)
        for lb in lbs:
            lb = int(lb)
            r_lb = P[-1] / P[-1 - lb] - 1.0
            mkt = float(np.nanmedian(r_lb))
            w_l = w_base.copy()
            if mkt < 0.0 and strength > 0.0:
                gate = float(np.clip(-mkt / g_scale, 0.0, 1.0))
                lr = np.nan_to_num(np.log(np.maximum(P[-1], 1e-8) / np.maximum(P[-1 - lb], 1e-8)), nan=0.0)
                z = lr / np.maximum(v_har * np.sqrt(float(lb)), 0.02)
                tilt = np.clip((1.0 - strength * gate) + strength * gate * np.tanh(z), 0.05, 1.5)
                w_l = np.where(valid, w_l * tilt, 0.0)
                s = float(np.sum(np.abs(w_l)))
                w_l = (w_l / s) if s > 1e-9 else w_base
            w_acc += w_l / len(lbs)
        w_unit = w_acc / np.sum(np.abs(w_acc))
        post_cap = float(port_cfg.get("post_cap", 0.08))
        if 0.0 < post_cap < 1.0:
            w_sub = project_capped_simplex(w_unit[idx], cap=post_cap, total=1.0)
            w_unit = np.zeros_like(w_unit)
            w_unit[idx] = w_sub
    else:
        w_unit = w_base

    l1_target = float(port_cfg["l1_target"])
    return w_unit * l1_target


def compute_forecast(input_dir: str, output_csv: str) -> None:
    torch.manual_seed(42)
    np.random.seed(42)

    with open(os.path.join(input_dir, "task.json"), "r") as f:
        task = json.load(f)
    origin_id = task["origin_id"]
    assets = task["assets"]

    prices = pd.read_csv(os.path.join(input_dir, "prices.csv"), parse_dates=["date"])
    prices = prices.set_index("date").sort_index()[assets]
    P = prices.values.astype(np.float64)
    t_now = len(P) - 1

    rets_log = np.zeros_like(P)
    with np.errstate(divide="ignore", invalid="ignore"):
        rets_log[1:] = np.log(P[1:] / P[:-1])

    art_dir = os.path.join(SCRIPT_DIR, "artifacts")
    with open(os.path.join(art_dir, "config.json"), "r") as f:
        cfg = json.load(f)

    block_sizes = tuple(cfg.get("fhs_block_sizes", [4, 5, 10]))
    fhs_max_win = int(cfg.get("fhs_max_win", 315))

    # 1. Extract strictly causal features & 60-day sequence at current cutoff
    X_tab, valid_now, _ = extract_features_at_t(P, rets_log, t_now, include_mc_priors=False)
    seq_now = extract_sequence_at_t(rets_log, P, t_now, seq_len=60)
    r_hist = rets_log[1 : t_now + 1]
    v_har = har_vol_forecast(r_hist)

    # 2. Family 1: Statistical Correlated Models (FHS Circular B=(4,5,10) + Multi-day 5d Gauss)
    p_fhs_a, p_fhs_s, _ = fhs_probs_at_t(
        r_hist, valid_now, v_har, block_sizes=block_sizes, max_win=fhs_max_win, n_sims=12000, seed=10042
    )
    p_g5 = multiday_gauss_probs_at_t(
        r_hist, valid_now, v_har, step=5, win=252, shrink=0.15, halflife=120.0, n_sims=12000, seed=20042
    )

    # 3. Family 2: LightGBM Models (Vol-Driven FHS + Risk-Only Residual Direct-RPS)
    b_vol = lgb.Booster(model_file=os.path.join(art_dir, "lgb_vol.txt"))
    vol_lgb = np.exp(b_vol.predict(X_tab))
    p_va, p_vs, _ = fhs_probs_at_t(
        r_hist, valid_now, vol_lgb, block_sizes=block_sizes, max_win=fhs_max_win, n_sims=12000, seed=30042
    )
    # Regime-adaptive asymmetry damping in broad bear drawdowns (validated on last24/last12/last6!)
    bear_damp = float(cfg.get("bear_fhs_damp", 0.65))
    mkt63 = float(np.nanmedian(P[-1] / P[-64] - 1.0)) if len(P) > 64 else 0.0
    bear_g = float(np.clip(-mkt63 / 0.03, 0.0, 1.0))
    d_eff = bear_damp * bear_g

    p_fhs_stat = (1.0 - d_eff) * p_fhs_a + d_eff * p_fhs_s
    p_lgb_vol_fhs = (0.80 * (1.0 - d_eff)) * p_va + (1.0 - 0.80 * (1.0 - d_eff)) * p_vs

    risk_idx = cfg["risk_idx"]
    X_risk = X_tab[:, risk_idx]
    fa = np.cumsum(p_fhs_a, axis=1)[:, :4]
    fs = np.cumsum(p_fhs_s, axis=1)[:, :4]
    fg = np.cumsum(p_g5, axis=1)[:, :4]
    X_full = np.hstack([X_risk, fa, fs, fg]).astype(np.float32)

    p_prior = (0.75 * p_fhs_stat + 0.25 * p_g5).astype(np.float32)
    fp_prior = np.cumsum(p_prior, axis=1)[:, :4]
    res_preds = []
    for k in range(4):
        br = lgb.Booster(model_file=os.path.join(art_dir, f"lgb_resid_{k}.txt"))
        res_preds.append(br.predict(X_full))
    p_lgb_hybrid = cum_to_probs(fp_prior + np.column_stack(res_preds))

    # 4. Family 3: PyTorch GPU/CPU Neural Models (CrossSectionalTransformer + TemporalCrossNet)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    scalers = np.load(os.path.join(art_dir, "nn_scalers.npz"))
    mu_f, sd_f = scalers["mu_f"][0], scalers["sd_f"][0]
    mu_r, sd_r = scalers["mu_r"][0], scalers["sd_r"][0]

    xf_t = torch.tensor(np.clip((X_full - mu_f) / sd_f, -5.0, 5.0), dtype=torch.float32, device=device).unsqueeze(0)
    xr_t = torch.tensor(np.clip((X_risk - mu_r) / sd_r, -5.0, 5.0), dtype=torch.float32, device=device).unsqueeze(0)
    seq_t = torch.tensor(seq_now, dtype=torch.float32, device=device).unsqueeze(0)
    pr_t = torch.tensor(p_prior, dtype=torch.float32, device=device).unsqueeze(0)

    n_seeds = int(cfg["n_nn_seeds"])
    sub_c = np.where(np.isfinite(r_hist[-126:]), r_hist[-126:], 0.0)
    sc_c = sub_c - sub_c.mean(axis=0)
    sd_c = np.sqrt(np.maximum((sc_c ** 2).mean(axis=0), 1e-10))
    z_c = sc_c / sd_c
    corr_now = np.clip((z_c.T @ z_c) / max(len(z_c), 1), -1.0, 1.0).astype(np.float32)
    np.fill_diagonal(corr_now, 1.0)
    corr_t = torch.tensor(corr_now, dtype=torch.float32, device=device).unsqueeze(0)

    p_nn_trans = np.zeros_like(p_fhs_a)
    p_nn_cgraph = np.zeros_like(p_fhs_a)
    p_nn_temp = np.zeros_like(p_fhs_a)

    with torch.no_grad():
        for s_i in range(n_seeds):
            mt = CrossSectionalTransformer(
                int(cfg["in_dim_full"]), d_model=64, nhead=4, num_layers=2, dropout=0.25, residual_scale=0.35
            ).to(device)
            mt.load_state_dict(torch.load(os.path.join(art_dir, f"nn_transformer_{s_i}.pt"), map_location=device, weights_only=True))
            mt.eval()
            pt, _ = mt(xf_t, pr_t)
            pt = sinkhorn_doubly_stochastic(pt, n_iters=4)
            p_nn_trans += pt[0].cpu().numpy() / n_seeds

            cg_path = os.path.join(art_dir, f"nn_corrgraph_{s_i}.pt")
            if os.path.exists(cg_path):
                mc = CorrGraphAttentionNet(
                    int(cfg["in_dim_full"]), d_model=64, nhead=4, num_layers=2, dropout=0.25, residual_scale=0.30
                ).to(device)
                mc.load_state_dict(torch.load(cg_path, map_location=device, weights_only=True))
                mc.eval()
                pc, _ = mc(xf_t, corr_t, pr_t)
                p_nn_cgraph += pc[0].cpu().numpy() / n_seeds
            else:
                p_nn_cgraph += pt[0].cpu().numpy() / n_seeds

            ms = TemporalCrossNet(
                seq_channels=5, stat_dim=int(cfg["in_dim_risk"]), d_model=64, dropout=0.25
            ).to(device)
            ms.load_state_dict(torch.load(os.path.join(art_dir, f"nn_tempnet_{s_i}.pt"), map_location=device, weights_only=True))
            ms.eval()
            ps, _ = ms(seq_t, xr_t)
            p_nn_temp += ps[0].cpu().numpy() / n_seeds

    # 5. Combine 3-Family Ensemble (with 3 distinct PyTorch GPU architectures!)
    ew = cfg["ensemble_weights"]
    probs = (
        ew.get("stat_fhs_asym", 0.20) * p_fhs_stat
        + ew.get("stat_fhs_sym", 0.05) * p_fhs_s
        + ew.get("stat_gauss5d", 0.07) * p_g5
        + ew.get("lgb_vol_fhs", 0.14) * p_lgb_vol_fhs
        + ew.get("lgb_hybrid_risk", 0.18) * p_lgb_hybrid
        + ew.get("nn_transformer", 0.09) * p_nn_trans
        + ew.get("nn_corrgraph", 0.13) * p_nn_cgraph
        + ew.get("nn_tempnet", 0.14) * p_nn_temp
    )
    probs = np.clip(probs, 1e-6, 1.0)
    probs = probs / probs.sum(axis=1, keepdims=True)

    # 6. Compute Portfolio Weights
    weights = compute_portfolio_weights(P, rets_log, cfg["portfolio"])

    out = pd.DataFrame({
        "origin_id": origin_id,
        "series_id": assets,
        "p1": probs[:, 0],
        "p2": probs[:, 1],
        "p3": probs[:, 2],
        "p4": probs[:, 3],
        "p5": probs[:, 4],
        "weight": weights,
    })
    out.to_csv(output_csv, index=False, float_format="%.10f")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    compute_forecast(args.input, args.output)


if __name__ == "__main__":
    main()
