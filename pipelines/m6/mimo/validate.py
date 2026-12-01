#!/usr/bin/env python3
"""Chronological training-only validation harness (imports forecast as F)."""
import json, os, sys
import numpy as np
import pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import forecast as F

task, prices = F.load_input('/task')
pre = F.precompute(prices)
idx = prices.index

def pos_range(s, e, step=5):
    lo = int(np.searchsorted(idx, pd.Timestamp(s), 'left'))
    hi = int(np.searchsorted(idx, pd.Timestamp(e), 'right')) - 1
    hi = min(hi, len(idx) - 1 - F.HORIZON)
    return list(range(lo, hi + 1, step))

TRAIN = pos_range('2018-06-01', '2020-06-30')
CALIB = pos_range('2020-07-01', '2020-12-31')
VAL = pos_range('2021-01-05', '2022-01-15')
print('n train/calib/val cutoffs:', len(TRAIN), len(CALIB), len(VAL))

def evaluate(pipeline, wconf, val_pos=VAL):
    rps_list, ir_list, lp_all = [], [], []
    for pos in val_pos:
        p, mu, assets = F.predict_pipeline(pre, pos, pipeline)
        fwd = pre['fwd'].iloc[pos].values.astype(float)
        outcomes = F.quintile_outcomes(fwd)
        rps_list.append(F.rps_score(p, outcomes))
        lr_win = pre['lr'].iloc[max(0, pos - 251):pos + 1]
        w = F.make_weights(mu, lr_win, **wconf)
        R = pre['lr'].iloc[pos + 1:pos + 1 + F.HORIZON].values.astype(float)
        R = np.where(np.isnan(R), 0.0, R)
        lp = R @ w
        lp_all.append(lp)
        sd = lp.std(ddof=1)
        ir_list.append(float(lp.sum() / sd) if sd > 0 else 0.0)
    cat = np.concatenate(lp_all)
    ir_cat = float(cat.sum() / cat.std(ddof=1))
    return dict(rps=float(np.mean(rps_list)), ir_round=float(np.mean(ir_list)),
                ir_cat=ir_cat)

# uniform-probability baseline RPS
ub = []
for pos in VAL:
    outcomes = F.quintile_outcomes(pre['fwd'].iloc[pos].values.astype(float))
    ub.append(F.rps_score(np.full(outcomes.shape, 0.2), outcomes))
print('uniform RPS baseline: %.5f' % np.mean(ub))

STAT_CFGS = {
    'stat_A': dict(r_mom121=1.0, r_rev5=0.6, r_voladj63=0.5, r_sma63=-0.3),
    'stat_B': dict(r_mom121=1.0, r_rev5=0.0),
    'stat_C': dict(r_mom121=1.0, r_rev5=0.6, r_voladj63=0.5, r_sma63=-0.3,
                   r_skew63=0.2, r_hi252=-0.2, r_vol63=-0.2),
}

results = {}
def run(name, fam_specs, ens_w, wconf):
    fams = []
    for ftype, fparams in fam_specs:
        fams.append(F.fit_family(pre, TRAIN, CALIB, ftype, params=fparams))
    pipeline = dict(families=fams, weights=ens_w)
    r = evaluate(pipeline, wconf)
    results[name] = dict(r, fam_specs=fam_specs, ens_w=ens_w, wconf=wconf)
    print('%-24s RPS %.5f  IR_round %+.4f  IR_cat %+.3f' %
          (name, r['rps'], r['ir_round'], r['ir_cat']))
    return pipeline

W_D = dict(method='diag', shrink=0.6, cap=0.2, neutral=True, net=0.0)

for sn, cfg in STAT_CFGS.items():
    run(sn, [('stat', dict(cfg=cfg))], [1.0], W_D)

run('lgbm_300', [('lgbm', dict(nround=300))], [1.0], W_D)
run('ens_statB_lgbm', [('stat', dict(cfg=STAT_CFGS['stat_B'])),
                       ('lgbm', dict(nround=300))], [0.4, 0.6], W_D)

with open('/work/val_results.json', 'w') as f:
    json.dump(results, f, indent=1, default=str)
