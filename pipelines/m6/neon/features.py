import numpy as np
import pandas as pd


def ewma_vol_vec(r_mat: np.ndarray, halflife: float) -> np.ndarray:
    """r_mat: (T, N) log returns with NaN allowed. Returns (N,) daily vol."""
    T, N = r_mat.shape
    alpha = 1.0 - np.exp(-np.log(2.0) / halflife)
    w = (1.0 - alpha) ** np.arange(T - 1, -1, -1)
    valid = np.isfinite(r_mat)
    r0 = np.where(valid, r_mat, 0.0)
    w_mat = w[:, None] * valid
    w_sum = np.maximum(w_mat.sum(axis=0), 1e-12)
    mean = (w_mat * r0).sum(axis=0) / w_sum
    var = (w_mat * (r0 - mean) ** 2).sum(axis=0) / w_sum
    return np.sqrt(np.maximum(var, 1e-10))


def har_vol_forecast(r_hist: np.ndarray) -> np.ndarray:
    v10 = ewma_vol_vec(r_hist[-60:], 10.0)
    v21 = ewma_vol_vec(r_hist[-126:], 21.0)
    v63 = ewma_vol_vec(r_hist[-252:], 63.0)
    v126 = ewma_vol_vec(r_hist[-504:] if len(r_hist) >= 504 else r_hist, 126.0)
    return np.exp(
        0.15 * np.log(v10 + 1e-6)
        + 0.30 * np.log(v21 + 1e-6)
        + 0.35 * np.log(v63 + 1e-6)
        + 0.20 * np.log(v126 + 1e-6)
    )


def cs_rank(x: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """Cross-sectional percentile rank in [-1, 1] over valid assets."""
    out = np.zeros_like(x, dtype=np.float64)
    idx = np.where(valid & np.isfinite(x))[0]
    if len(idx) < 2:
        return out
    order = np.argsort(x[idx])
    ranks = np.empty_like(order, dtype=np.float64)
    ranks[order] = np.linspace(-1.0, 1.0, len(idx))
    out[idx] = ranks
    return out


def cs_zscore(x: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """Robust cross-sectional z-score clipped to [-4, 4]."""
    out = np.zeros_like(x, dtype=np.float64)
    idx = np.where(valid & np.isfinite(x))[0]
    if len(idx) < 2:
        return out
    vals = x[idx]
    med = np.median(vals)
    mad = np.median(np.abs(vals - med)) * 1.4826
    sd = max(mad, float(np.std(vals)), 1e-8)
    out[idx] = np.clip((vals - med) / sd, -4.0, 4.0)
    return out


def sim_to_probs(sim_rets: np.ndarray, valid_mask: np.ndarray) -> np.ndarray:
    n_sims, N = sim_rets.shape
    probs = np.full((N, 5), 0.2, dtype=np.float64)
    idx = np.where(valid_mask)[0]
    m = len(idx)
    if m < 5:
        return probs
    sub = sim_rets[:, idx]
    order = np.argsort(sub, axis=1)
    ranks = np.empty_like(order)
    ranks[np.arange(n_sims)[:, None], order] = np.arange(m)[None, :]
    q = (ranks * 5) // m
    p_sub = np.stack([(q == k).mean(axis=0) for k in range(5)], axis=1)
    p_sub /= p_sub.sum(axis=1, keepdims=True)
    probs[idx] = p_sub
    return probs


def fhs_probs_at_t(
    r_hist: np.ndarray,
    valid_now: np.ndarray,
    vol_hat: np.ndarray,
    block_sizes=(5, 10),
    max_win: int = 273,
    n_sims: int = 6000,
    seed: int = 42,
    symmetrize_weight: float = 0.30,
) -> tuple:
    """
    Fast Filtered Historical Simulation (circular block bootstrap) returning:
    (p_asym, p_sym, p_blend) each (N, 5).
    """
    n_assets = r_hist.shape[1]
    win = min(len(r_hist), max_win)
    sub_r = r_hist[-win:]
    alpha = 1.0 - np.exp(-np.log(2.0) / 21.0)
    var_t = np.zeros_like(sub_r)
    v_cur = np.full(n_assets, 1e-4)
    for j in range(n_assets):
        col = sub_r[:, j]
        fv = np.where(np.isfinite(col))[0]
        if len(fv) >= 5:
            v_cur[j] = max(float(np.var(col[fv[:21]])), 1e-10)
    for i in range(win):
        var_t[i] = v_cur
        ri = sub_r[i]
        ok = np.isfinite(ri)
        v_cur = np.where(ok, (1.0 - alpha) * v_cur + alpha * (ri ** 2), v_cur)

    z = sub_r[21:] / np.sqrt(np.maximum(var_t[21:], 1e-10))
    z = np.clip(z, -6.0, 6.0)
    with np.errstate(invalid="ignore"):
        cm = np.nanmean(z, axis=0)
        z = z - np.where(np.isfinite(cm), cm, 0.0)
        cs = np.nanstd(z, axis=0)
    z = z / np.where(np.isfinite(cs) & (cs > 1e-6), cs, 1.0)
    z = np.where(np.isfinite(z), z, 0.0)
    scaled = z * vol_hat[None, :]

    rng = np.random.default_rng(seed)
    p_asym_acc = np.zeros((n_assets, 5), dtype=np.float64)
    p_sym_acc = np.zeros((n_assets, 5), dtype=np.float64)

    for B in block_sizes:
        n_blk = 20 // B
        sc_ext = np.vstack([scaled, scaled[: B - 1]])
        cs_ext = np.vstack([np.zeros((1, n_assets)), np.cumsum(sc_ext, axis=0)])
        blk = cs_ext[B:] - cs_ext[:-B]
        idx = rng.integers(0, len(blk), size=(n_sims, n_blk))
        sim_a = blk[idx].sum(axis=1)
        p_asym_acc += sim_to_probs(sim_a, valid_now)

        signs = rng.choice([-1.0, 1.0], size=(n_sims, n_blk, 1))
        sim_s = (blk[idx] * signs).sum(axis=1)
        p_sym_acc += sim_to_probs(sim_s, valid_now)

    p_asym = p_asym_acc / len(block_sizes)
    p_sym = p_sym_acc / len(block_sizes)
    p_blend = (1.0 - symmetrize_weight) * p_asym + symmetrize_weight * p_sym
    p_blend /= p_blend.sum(axis=1, keepdims=True)
    return p_asym, p_sym, p_blend


def multiday_gauss_probs_at_t(
    r_hist: np.ndarray,
    valid_now: np.ndarray,
    vol_hat: np.ndarray,
    step: int = 5,
    win: int = 252,
    shrink: float = 0.15,
    halflife: float = 120.0,
    n_sims: int = 6000,
    seed: int = 142,
) -> np.ndarray:
    n_assets = r_hist.shape[1]
    sub = r_hist[-min(len(r_hist), win):]
    x = np.where(np.isfinite(sub), sub, 0.0)
    csum = np.vstack([np.zeros((1, n_assets)), np.cumsum(x, axis=0)])
    xb = csum[step:] - csum[:-step]
    T = len(xb)
    alpha = 1.0 - np.exp(-np.log(2.0) / halflife)
    w = (1.0 - alpha) ** np.arange(T - 1, -1, -1)
    w /= w.sum()
    mu = (w[:, None] * xb).sum(axis=0)
    xc = xb - mu
    cov_b = (xc.T * w) @ xc
    sd_b = np.sqrt(np.maximum(np.diag(cov_b), 1e-10))
    corr = np.clip(cov_b / np.outer(sd_b, sd_b), -0.999, 0.999)
    np.fill_diagonal(corr, 1.0)
    avg_c = (np.sum(corr) - n_assets) / (n_assets * (n_assets - 1))
    tgt = np.full_like(corr, avg_c)
    np.fill_diagonal(tgt, 1.0)
    corr_s = (1.0 - shrink) * corr + shrink * tgt
    # Combine HAR vol forecast with multi-day step correlation & variance ratio!
    # Variance ratio = (sd_b / sqrt(step)) / vol_1d_ewma (clipped for stability)
    v1_ref = ewma_vol_vec(sub, halflife)
    vr = np.clip((sd_b / np.sqrt(step)) / np.maximum(v1_ref, 1e-6), 0.7, 1.4)
    eff_vol = vol_hat * (0.5 + 0.5 * vr)
    cov20 = np.outer(eff_vol, eff_vol) * corr_s * 20.0
    eigvals, eigvecs = np.linalg.eigh(cov20)
    eigvals = np.maximum(eigvals, 1e-9)
    L = eigvecs @ np.diag(np.sqrt(eigvals))
    rng = np.random.default_rng(seed)
    sim = rng.standard_normal((n_sims, n_assets)) @ L.T
    return sim_to_probs(sim, valid_now)


def extract_features_at_t(P: np.ndarray, rets_log: np.ndarray, t: int, include_mc_priors: bool = False):
    """
    Extract rich strictly-causal cross-sectional & time-series features at index t.
    Returns X: (N, F) float32, valid: (N,) bool, feature_names: list[str]
    """
    r_hist = rets_log[1 : t + 1]
    N = P.shape[1]
    valid = np.isfinite(P[t])

    # Equal-weighted market log return
    with np.errstate(invalid="ignore"):
        mkt = np.nanmean(r_hist, axis=1)
    mkt = np.where(np.isfinite(mkt), mkt, 0.0)
    rel_hist = r_hist - mkt[:, None]

    feats = []
    names = []

    def add(arr, name, add_rank=True, add_z=False):
        a = np.where(np.isfinite(arr), arr, 0.0)
        feats.append(a)
        names.append(name)
        if add_rank:
            feats.append(cs_rank(a, valid))
            names.append(name + "_rank")
        if add_z:
            feats.append(cs_zscore(a, valid))
            names.append(name + "_z")

    # 1. Multi-horizon absolute volatilities (log-scale)
    v5 = ewma_vol_vec(r_hist[-30:], 5.0)
    v10 = ewma_vol_vec(r_hist[-60:], 10.0)
    v21 = ewma_vol_vec(r_hist[-126:], 21.0)
    v63 = ewma_vol_vec(r_hist[-252:], 63.0)
    v126 = ewma_vol_vec(r_hist[-min(len(r_hist), 504):], 126.0)
    v_har = har_vol_forecast(r_hist)

    for v, nm in [(v5, "lv5"), (v10, "lv10"), (v21, "lv21"), (v63, "lv63"), (v126, "lv126"), (v_har, "lv_har")]:
        add(np.log(v + 1e-6), nm, add_rank=True, add_z=(nm == "lv_har"))

    # Volatility ratios (term structure / regime acceleration)
    add(np.log((v10 + 1e-6) / (v63 + 1e-6)), "vr_10_63", add_rank=True)
    add(np.log((v21 + 1e-6) / (v126 + 1e-6)), "vr_21_126", add_rank=True)

    # 2. Multi-horizon RELATIVE-to-market volatility (the #1 theoretical driver of quintile dispersion!)
    rv21 = ewma_vol_vec(rel_hist[-126:], 21.0)
    rv63 = ewma_vol_vec(rel_hist[-252:], 63.0)
    rv126 = ewma_vol_vec(rel_hist[-min(len(rel_hist), 504):], 126.0)
    rv_har = np.exp(0.35 * np.log(rv21 + 1e-6) + 0.40 * np.log(rv63 + 1e-6) + 0.25 * np.log(rv126 + 1e-6))
    for rv, nm in [(rv21, "lrv21"), (rv63, "lrv63"), (rv126, "lrv126"), (rv_har, "lrv_har")]:
        add(np.log(rv + 1e-6), nm, add_rank=True, add_z=(nm == "lrv_har"))
    # Ratio of relative vol to absolute vol (captures diversification/hedging nature!)
    add(np.log((rv_har + 1e-6) / (v_har + 1e-6)), "rel_to_abs_vol", add_rank=True)

    # 3. Correlation, Beta, and Idiosyncratic vol vs Market (63d and 252d)
    for win, tag in [(63, "63"), (252, "252")]:
        sub = r_hist[-min(len(r_hist), win):]
        mk = mkt[-len(sub):]
        ok = np.isfinite(sub)
        x0 = np.where(ok, sub, 0.0)
        cnt = np.maximum(ok.sum(axis=0), 1.0)
        mx = x0.sum(axis=0) / cnt
        mm = (mk[:, None] * ok).sum(axis=0) / cnt
        dx = (x0 - mx) * ok
        dm = (mk[:, None] - mm) * ok
        cov_m = (dx * dm).sum(axis=0) / np.maximum(cnt - 1.0, 1.0)
        var_x = (dx * dx).sum(axis=0) / np.maximum(cnt - 1.0, 1.0)
        var_m = (dm * dm).sum(axis=0) / np.maximum(cnt - 1.0, 1.0)
        corr_m = cov_m / np.sqrt(np.maximum(var_x * var_m, 1e-12))
        beta_m = cov_m / np.maximum(var_m, 1e-10)
        idio_v = np.sqrt(np.maximum(var_x - (beta_m ** 2) * var_m, 1e-10))
        add(np.clip(corr_m, -1.0, 1.0), f"corr_mkt_{tag}", add_rank=True)
        add(np.clip(beta_m, -3.0, 4.0), f"beta_mkt_{tag}", add_rank=True)
        add(np.log(idio_v + 1e-6), f"lidio_{tag}", add_rank=True)

    # Average pairwise correlation to universe (last 126d)
    sub126 = np.where(np.isfinite(r_hist[-126:]), r_hist[-126:], 0.0)
    sc126 = sub126 - sub126.mean(axis=0)
    sd126 = np.sqrt(np.maximum((sc126 ** 2).mean(axis=0), 1e-10))
    zn126 = sc126 / sd126
    corr_mat = (zn126.T @ zn126) / len(zn126)
    avg_corr = (corr_mat.sum(axis=1) - 1.0) / max(N - 1, 1)
    add(avg_corr, "avg_corr_126", add_rank=True)

    # 4. Higher moments: Skewness, Kurtosis, Upside/Downside Semi-Vol, 5d-vs-1d Variance Ratio!
    sub252 = r_hist[-min(len(r_hist), 252):]
    ok252 = np.isfinite(sub252)
    x252 = np.where(ok252, sub252, 0.0)
    cnt252 = np.maximum(ok252.sum(axis=0), 1.0)
    m252 = x252.sum(axis=0) / cnt252
    d252 = (x252 - m252) * ok252
    s252 = np.sqrt(np.maximum((d252 ** 2).sum(axis=0) / cnt252, 1e-10))
    z252 = d252 / s252
    skew252 = np.clip((z252 ** 3).sum(axis=0) / cnt252, -5.0, 5.0)
    kurt252 = np.clip((z252 ** 4).sum(axis=0) / cnt252 - 3.0, -3.0, 20.0)
    add(skew252, "skew_252", add_rank=True)
    add(np.log1p(np.maximum(kurt252 + 3.0, 0.1)), "lkurt_252", add_rank=False)

    # Downside vs upside semi-vol ratio (captures crash asymmetry!)
    down_v = np.sqrt(np.maximum(((np.minimum(d252, 0.0)) ** 2).sum(axis=0) / cnt252, 1e-10))
    up_v = np.sqrt(np.maximum(((np.maximum(d252, 0.0)) ** 2).sum(axis=0) / cnt252, 1e-10))
    add(np.log((down_v + 1e-6) / (up_v + 1e-6)), "down_up_vol_ratio", add_rank=True)

    # Relative skewness (skew of r_i - mkt over 5-day rolling blocks!)
    rel252 = np.where(np.isfinite(rel_hist[-min(len(rel_hist), 252):]), rel_hist[-min(len(rel_hist), 252):], 0.0)
    cs_rel = np.vstack([np.zeros((1, N)), np.cumsum(rel252, axis=0)])
    rel5 = cs_rel[5:] - cs_rel[:-5]
    rel5_c = rel5 - rel5.mean(axis=0)
    rel5_s = np.sqrt(np.maximum((rel5_c ** 2).mean(axis=0), 1e-10))
    rel5_skew = np.clip(((rel5_c / rel5_s) ** 3).mean(axis=0), -5.0, 5.0)
    add(rel5_skew, "rel5_skew_252", add_rank=True)
    # 5-day variance ratio
    vr5 = np.clip((rel5_s / np.sqrt(5.0)) / np.maximum(rv63, 1e-6), 0.5, 1.8)
    add(np.log(vr5), "rel_vr5", add_rank=True)

    # 5. Return / Momentum / Reversal / Drawdown features (vol-normalized!)
    for h in [5, 10, 20, 60, 120, 252]:
        if t >= h:
            ret_h = np.log(np.maximum(P[t], 1e-8) / np.maximum(P[t - h], 1e-8))
        else:
            ret_h = np.zeros(N)
        ret_h = np.where(np.isfinite(ret_h), ret_h, 0.0)
        # Vol-normalized return (t-stat / z-return)
        z_ret = np.clip(ret_h / np.maximum(v_har * np.sqrt(h), 1e-4), -5.0, 5.0)
        add(z_ret, f"zret_{h}", add_rank=True)

    # Distance from 60d and 252d high (drawdown)
    for h in [60, 252]:
        sub_p = P[max(0, t - h) : t + 1]
        with np.errstate(invalid="ignore"):
            hi = np.nanmax(sub_p, axis=0)
        dd = np.log(np.maximum(P[t], 1e-8) / np.maximum(hi, 1e-8))
        dd = np.where(np.isfinite(dd), dd, 0.0)
        add(dd / np.maximum(v_har * np.sqrt(h), 1e-4), f"zdd_{h}", add_rank=True)

    # Market-wide regime context (broadcast across all 100 assets so tree/NN knows current regime!)
    mkt_v21 = float(np.median(v21[valid])) if valid.any() else 0.01
    mkt_v126 = float(np.median(v126[valid])) if valid.any() else 0.01
    mkt_ret20 = float(np.sum(mkt[-20:]))
    add(np.full(N, np.log(mkt_v21 + 1e-6)), "mkt_lv21", add_rank=False)
    add(np.full(N, np.log((mkt_v21 + 1e-6) / (mkt_v126 + 1e-6))), "mkt_vratio", add_rank=False)
    add(np.full(N, np.clip(mkt_ret20 / max(mkt_v21 * np.sqrt(20), 1e-4), -4.0, 4.0)), "mkt_zret20", add_rank=False)

    # Optional: Statistical MC prior cumulative probs (strictly causal!)
    if include_mc_priors:
        p_asym, p_sym, _ = fhs_probs_at_t(r_hist, valid, v_har, block_sizes=(5, 10), n_sims=4000, seed=100 + t)
        p_g5 = multiday_gauss_probs_at_t(r_hist, valid, v_har, step=5, n_sims=4000, seed=200 + t)
        for p_arr, tag in [(p_asym, "fhs_a"), (p_sym, "fhs_s"), (p_g5, "g5")]:
            F_arr = np.cumsum(p_arr, axis=1)[:, :4]
            for k in range(4):
                add(F_arr[:, k], f"{tag}_F{k+1}", add_rank=False)

    X = np.column_stack(feats).astype(np.float32)
    X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
    return X, valid, names


def extract_sequence_at_t(rets_log: np.ndarray, P: np.ndarray, t: int, seq_len: int = 60) -> np.ndarray:
    """
    Extract strictly causal per-asset daily sequence (N, seq_len, C) for PyTorch TemporalCrossNet.
    Channels: [r_i, r_i - mkt, |r_i|, r_i / vol_63, (r_i - mkt) / rel_vol_63]
    """
    N = P.shape[1]
    r_hist = rets_log[1 : t + 1]
    sub = r_hist[-seq_len:]
    if len(sub) < seq_len:
        pad = np.zeros((seq_len - len(sub), N), dtype=np.float64)
        sub = np.vstack([pad, sub])
    with np.errstate(invalid="ignore"):
        mkt = np.nanmean(sub, axis=1)
    mkt = np.where(np.isfinite(mkt), mkt, 0.0)
    r0 = np.where(np.isfinite(sub), sub, 0.0)
    rel = r0 - mkt[:, None]

    v63 = ewma_vol_vec(r_hist[-252:], 63.0)
    rv63 = ewma_vol_vec((r_hist - np.nan_to_num(np.nanmean(r_hist, axis=1))[:, None])[-252:], 63.0)

    c0 = np.clip(r0 * 100.0, -20.0, 20.0)
    c1 = np.clip(rel * 100.0, -20.0, 20.0)
    c2 = np.clip(np.abs(r0) * 100.0, 0.0, 20.0)
    c3 = np.clip(r0 / np.maximum(v63[None, :], 1e-4), -5.0, 5.0)
    c4 = np.clip(rel / np.maximum(rv63[None, :], 1e-4), -5.0, 5.0)
    # Shape: (seq_len, N, 5) -> transpose to (N, seq_len, 5)
    seq = np.stack([c0, c1, c2, c3, c4], axis=-1).transpose(1, 0, 2).astype(np.float32)
    return np.nan_to_num(seq, nan=0.0, posinf=0.0, neginf=0.0)


if __name__ == "__main__":
    from val_harness import load_data
    _, prices = load_data()
    P = prices.values
    rets_log = np.zeros_like(P)
    with np.errstate(divide="ignore", invalid="ignore"):
        rets_log[1:] = np.log(P[1:] / P[:-1])
    X, valid, names = extract_features_at_t(P, rets_log, len(P) - 1, include_mc_priors=False)
    seq = extract_sequence_at_t(rets_log, P, len(P) - 1)
    print("Tabular X shape:", X.shape, "n_features:", len(names), "valid:", valid.sum())
    print("Sequence shape:", seq.shape)
