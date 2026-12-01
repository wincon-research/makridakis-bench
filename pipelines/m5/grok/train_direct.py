#!/usr/bin/env python3
"""Direct (non-recursive) LightGBM, one model per horizon step."""
import time, sys
import numpy as np
import lightgbm as lgb
import pandas as pd
sys.path.insert(0,'/work')
from forecast import load_series, seasonal_forecast
from features import build_price_day, calendar_arrays, N_FEAT
from wrmsse import wrmsse_12

def codes(arr):
    _, inv = np.unique(arr, return_inverse=True)
    return inv.astype(np.int32)
def comb(*xs):
    c=xs[0].astype(np.int64)
    for x in xs[1:]:
        c=c*(int(x.max())+1)+x.astype(np.int64)
    _, inv=np.unique(c, return_inverse=True)
    return inv.astype(np.int32)

def feats_at_origin(Y, origin, cal, price_day, cat_mat, H=28):
    """Return list of X_h (n, f) for h=0..H-1 using only Y[:, :origin]."""
    n=Y.shape[0]
    t=origin  # first unknown index; known is [:t]
    def lag(k):
        return Y[:, t-k]
    base=np.empty((n, 24), np.float32)
    base[:,0]=lag(1)  # yesterday
    base[:,1]=lag(7)
    base[:,2]=lag(14)
    base[:,3]=lag(21)
    base[:,4]=lag(28)
    base[:,5]=lag(35)
    base[:,6]=lag(56)
    base[:,7]=lag(364) if t>=364 else 0
    base[:,8]=Y[:,t-7:t].mean(1)
    base[:,9]=Y[:,t-28:t].mean(1)
    base[:,10]=Y[:,t-56:t].mean(1)
    base[:,11]=Y[:,t-28:t].std(1)
    base[:,12]=(lag(7)+lag(14)+lag(21)+lag(28))*0.25
    base[:,13]=(lag(7)+lag(14)+lag(21)+lag(28)+lag(35)+lag(42)+lag(49)+lag(56))*0.125
    base[:,14]=(Y[:,t-28:t]==0).mean(1)
    older=Y[:,t-56:t-28].mean(1)
    recent=base[:,9]
    ratio=np.ones(n, np.float32)
    m=older>0.2
    ratio[m]=recent[m]/np.maximum(older[m],1e-3)
    base[:,15]=np.clip(ratio,0.5,2)
    base[:,16]=lag(42)
    base[:,17]=Y[:,t-91:t].mean(1) if t>=91 else base[:,10]
    # price recent
    base[:,18]=price_day[:,t-1]
    base[:,19]=price_day[:,t-1]/(price_day[:,t-28]+1e-3)
    base[:,20]=lag(2)
    base[:,21]=lag(3)
    base[:,22]=Y[:,t-14:t].mean(1)
    base[:,23]=Y[:,t-7:t].std(1)
    Xs=[]
    for h in range(H):
        td=t+h
        seas=np.zeros(n, np.float32)
        wsum=0
        weights=[0.30,0.22,0.16,0.12,0.10,0.10]
        for wi,w in enumerate((1,2,3,4,5,6)):
            idx=t+h-7*w
            if 0<=idx<t:
                seas+=weights[wi]*Y[:,idx]
                wsum+=weights[wi]
        seas=seas/max(wsum,1e-6)
        extra=np.column_stack([
            np.full(n, h, np.float32),
            np.full(n, cal['wday'][td], np.float32),
            np.full(n, cal['month'][td], np.float32),
            cal['snap_cols'][td, cal['series_snap_col']],
            np.full(n, cal['is_event'][td], np.float32),
            np.full(n, cal['et'][td], np.float32),
            price_day[:,td],
            seas,
            price_day[:,td]*seas,
        ]).astype(np.float32)
        Xs.append(np.concatenate([base, extra, cat_mat], axis=1))
    return Xs

def main():
    t0=time.time()
    ids,Y,horizon,metas=load_series('/task/train.jsonl')
    Y=Y.astype(np.float32)
    n,T=Y.shape
    H=28
    Th=T-H
    caldf=pd.read_csv('/task/calendar.csv')
    cal=calendar_arrays(caldf, metas['state_id'], '/task/calendar_state_keys.json')
    price_day=build_price_day(metas['store_id'], metas['item_id'], caldf, '/task/sell_prices.csv')
    dept,cat,store,state,item=[codes(metas[k]) for k in ('dept_id','cat_id','store_id','state_id','item_id')]
    cat_mat=np.column_stack([dept,cat,store,state,item]).astype(np.float32)
    levels=[np.zeros(n,np.int32),state,store,cat,dept,comb(state,cat),comb(state,dept),comb(store,cat),comb(store,dept),item,comb(item,state),comb(item,store)]
    dollar=(price_day[:,Th-H:Th].astype(np.float64)*Y[:,Th-H:Th].astype(np.float64)).sum(1)
    # train origins whose full horizon ends before Th
    last_origin=Th-H  # 1885
    origins=[last_origin-7*k for k in range(0,36)]
    origins=[o for o in origins if o-364>=0]
    print('origins', len(origins), origins[0], origins[-1], flush=True)
    # collect per horizon
    buckets=[[] for _ in range(H)]
    yb=[[] for _ in range(H)]
    for o in origins:
        Xs=feats_at_origin(Y,o,cal,price_day,cat_mat,H)
        for h in range(H):
            buckets[h].append(Xs[h])
            yb[h].append(Y[:,o+h])
        print('origin', o, 't', round(time.time()-t0,1), flush=True)
    cat_idx=list(range(24+9, 24+9+5))  # cats at end
    print('cat_idx', cat_idx, 'ncols', buckets[0][0].shape[1])
    models=[]
    params=dict(objective='regression', metric='rmse', learning_rate=0.08,
                num_leaves=63, min_data_in_leaf=50, feature_fraction=0.9,
                bagging_fraction=0.8, bagging_freq=1, verbosity=-1, num_threads=8, seed=0,
                lambda_l2=0.1)
    w=np.sqrt(np.maximum(dollar,0)).astype(np.float32)
    for h in range(H):
        X=np.concatenate(buckets[h],0)
        y=np.concatenate(yb[h],0)
        ww=np.tile(w, len(origins))
        dtrain=lgb.Dataset(X, label=y, weight=ww, categorical_feature=cat_idx, free_raw_data=True)
        bst=lgb.train(params, dtrain, num_boost_round=80)
        models.append(bst)
        print('trained h', h, 't', round(time.time()-t0,1), flush=True)
    # predict holdout origin Th
    Xs=feats_at_origin(Y, Th, cal, price_day, cat_mat, H)
    pred=np.column_stack([np.clip(models[h].predict(Xs[h]),0,None) for h in range(H)])
    pred_s=seasonal_forecast(Y[:,:Th], H)
    y_true=Y[:,Th:Th+H]
    Yh=Y[:,:Th]
    for a in [0,0.5,0.7,0.85,1.0]:
        sc,_=wrmsse_12(y_true, a*pred+(1-a)*pred_s, Yh, dollar, levels)
        print(f'a={a:.2f} {sc:.5f}', flush=True)
    # save models
    import os
    os.makedirs('/work/direct_models', exist_ok=True)
    for h,m in enumerate(models):
        m.save_model(f'/work/direct_models/h{h}.txt')
    print('DONE', time.time()-t0)

if __name__=='__main__':
    main()
