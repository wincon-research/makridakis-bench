import gc
import time
import numpy as np
import lightgbm as lgb

from features import build_origin_features, FEATURE_NAMES

STAT_PRIOR_IDX = FEATURE_NAMES.index('stat_prior')
M28_IDX = FEATURE_NAMES.index('mean_28')
M56_IDX = FEATURE_NAMES.index('mean_56')


def compute_log_anchor_2d(X_flat):
    """Compute log(anchor) from flat (N*H, F) feature matrix for residual Tweedie/Poisson init_score."""
    sp = X_flat[:, STAT_PRIOR_IDX]
    m28 = X_flat[:, M28_IDX]
    m56 = X_flat[:, M56_IDX]
    anc = np.maximum(sp, np.maximum(0.02, 0.05 * (m28 + m56)))
    return np.log(anc).astype(np.float32)


def build_lgb_dataset(
    Y, P, snap_all, cal_arr, hier, T_cut, offsets, H=28,
    zero_keep_rate=0.40, dollar_weight_power=0.0, seed=42
):
    """
    Build origin-based direct LightGBM training arrays with:
    - exact unbiased zero-row subsampling
    - init_score = log(anchor) for scale-equivariant residual boosting!
    - optional WRMSSE dollar-volume importance weighting
    """
    rng = np.random.RandomState(seed)
    X_list, y_list, w_list, init_list = [], [], [], []

    for off in offsets:
        t0 = T_cut - off
        if t0 < 400:
            continue
        X_o = build_origin_features(Y, P, snap_all, cal_arr, hier, t0=t0, H=H)
        y_o = Y[:, t0:t0 + H].reshape(-1).astype(np.float32)
        init_o = compute_log_anchor_2d(X_o)

        p_win = P[:, t0:t0 + H]
        keep = (~np.isnan(p_win)).reshape(-1)

        if zero_keep_rate < 1.0:
            is_zero = (y_o == 0)
            z_draw = rng.rand(len(y_o)) < zero_keep_rate
            sub_mask = keep & ((~is_zero) | z_draw)
            w_sub = np.where(is_zero[sub_mask], 1.0 / zero_keep_rate, 1.0).astype(np.float32)
        else:
            sub_mask = keep
            w_sub = np.ones(sub_mask.sum(), dtype=np.float32)

        age = off - 28
        mod364 = min(abs(age - 364), abs(age - 728))
        rec_w = float(np.exp(-0.0009 * age)) + (0.25 if mod364 <= 28 else 0.0)
        w_sub *= rec_w

        if dollar_weight_power > 0.0:
            p28 = np.nan_to_num(P[:, t0 - 28:t0], nan=0.0)
            dol = (Y[:, t0 - 28:t0] * p28).sum(axis=1).astype(np.float32)
            s_wt = np.power(dol + 1.0, dollar_weight_power)
            s_wt /= max(float(s_wt.mean()), 1e-6)
            w_sub *= np.repeat(s_wt, H)[sub_mask]

        X_list.append(X_o[sub_mask])
        y_list.append(y_o[sub_mask])
        w_list.append(w_sub)
        init_list.append(init_o[sub_mask])

    return (
        np.concatenate(X_list, axis=0),
        np.concatenate(y_list, axis=0),
        np.concatenate(w_list, axis=0),
        np.concatenate(init_list, axis=0),
    )


def train_lgb_residual(
    X_tr, y_tr, w_tr, init_tr, objective='tweedie', tweedie_p=1.1,
    num_boost_round=420, lr=0.05, num_leaves=79, max_bin=127,
    n_jobs=6, seed=42
):
    params = {
        'objective': objective,
        'boosting_type': 'gbdt',
        'learning_rate': lr,
        'num_leaves': num_leaves,
        'min_child_samples': 150,
        'subsample': 0.8,
        'subsample_freq': 1,
        'colsample_bytree': 0.6,
        'reg_alpha': 1.5,
        'reg_lambda': 8.0,
        'max_bin': max_bin,
        'n_jobs': n_jobs,
        'verbose': -1,
        'seed': seed,
    }
    if objective == 'tweedie':
        params['tweedie_variance_power'] = tweedie_p
    dtr = lgb.Dataset(
        X_tr, label=y_tr, weight=w_tr, init_score=init_tr,
        feature_name=FEATURE_NAMES, free_raw_data=True
    )
    model = lgb.train(params, dtr, num_boost_round=num_boost_round)
    del dtr
    return model


def predict_lgb_residual(model, X_va, N, H=28):
    log_anc = compute_log_anchor_2d(X_va)
    raw = model.predict(X_va, raw_score=True)
    # Clip residual log-correction safely for stability
    pred = np.exp(log_anc + np.clip(raw, -3.5, 3.5))
    return np.maximum(pred.reshape(N, H), 0.0).astype(np.float32)
