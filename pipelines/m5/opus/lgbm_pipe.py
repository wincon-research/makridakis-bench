import numpy as np, pandas as pd, os, json, time, lightgbm as lgb
from common import load
def prep(inp):
    meta,A=load(inp)
    cal=pd.read_csv(os.path.join(inp,'calendar.csv'))
    sp=pd.read_csv(os.path.join(inp,'sell_prices.csv'))
    key=(meta.store_id+'_'+meta.item_id).values
    wks=np.sort(cal.wm_yr_wk.unique())
    P=sp.pivot_table(index=sp.store_id+'_'+sp.item_id,columns='wm_yr_wk',values='sell_price').reindex(index=key,columns=wks)
    widx=np.searchsorted(wks,cal.wm_yr_wk.values)
    PD=P.values[:,widx].astype(np.float32)  # (N, ncal)
    skeys=json.load(open(os.path.join(inp,'calendar_state_keys.json')))
    return meta,A,cal,PD,skeys
def features(meta,A,cal,PD,skeys,T,start,H=28):
    """rows for days d in [start, T+H) (0-based column index); uses Y[:, :T] only"""
    N=A.shape[0]
    Y=A[:,:T].copy()
    Yz=np.nan_to_num(Y)
    pad=np.zeros((N,H),np.float32)
    Yf=np.concatenate([Yz,pad],1)  # full width T+H
    valid=np.concatenate([~np.isnan(Y),np.ones((N,H),bool)],1)
    # first sale
    nzs=(Yz>0)
    first=np.where(nzs.any(1),nzs.argmax(1),T)
    days=np.arange(start,T+H)
    D=len(days)
    cs=np.concatenate([np.zeros((N,1),np.float32),np.cumsum(Yf,1,dtype=np.float64)],1)
    f={}
    def lag(k): return Yf[:,days-k]
    for k in [28,29,30,31,35,42,49,56,63,91,364]:
        f[f'lag{k}']=lag(k)
    for w in [7,14,28,56,112,224]:
        e=days-28+1; s=e-w
        f[f'rm{w}']=((cs[:,e]-cs[:,np.maximum(s,0)])/w).astype(np.float32)
    # same-dow mean of last 4 / 8 weeks before horizon (lags 28..)
    f['dow4']=(lag(28)+lag(35)+lag(42)+lag(49))/4
    # std 28
    cs2=np.concatenate([np.zeros((N,1)),np.cumsum(Yf.astype(np.float64)**2,1)],1)
    e=days-28+1; s=e-28
    m=(cs[:,e]-cs[:,s])/28; f['rs28']=np.sqrt(np.maximum((cs2[:,e]-cs2[:,s])/28-m**2,0)).astype(np.float32)
    f['zero_frac28']=None
    nz_cs=np.concatenate([np.zeros((N,1)),np.cumsum((Yf>0),1)],1)
    f['zero_frac28']=((nz_cs[:,e]-nz_cs[:,s])/28).astype(np.float32)
    f['age']=(days[None,:]-first[:,None]).astype(np.float32)
    # price
    pr=PD[:,days]
    f['price']=pr
    pm=np.nanmean(PD[:,:T+H],1,keepdims=True)
    f['price_rel']=pr/pm
    f['price_chg7']=pr/PD[:,days-7]
    f['price_max']=pr/np.nanmax(PD[:,:T+H],1,keepdims=True)
    it=meta.item_id.values
    dfp=pd.DataFrame(pr); dfp['it']=it
    itm=dfp.groupby('it').transform('mean').values
    f['price_vs_item']=pr/itm
    out=pd.DataFrame({k:v.ravel() for k,v in f.items()})
    for c in ['item_id','dept_id','cat_id','store_id','state_id']:
        codes=pd.Categorical(meta[c],categories=sorted(meta[c].unique())).codes
        out[c]=np.repeat(codes,D).astype(np.int16)
    c=cal.iloc[days]
    dt=pd.to_datetime(c.date.values)
    tile=lambda v: np.tile(np.asarray(v),N)
    out['dow']=tile(dt.dayofweek).astype(np.int8)
    out['mday']=tile(dt.day).astype(np.int8)
    out['month']=tile(dt.month).astype(np.int8)
    out['week']=tile(dt.isocalendar().week.values.astype(int)).astype(np.int8)
    ev=pd.Categorical(cal.event_name_1.fillna('none'),categories=sorted(cal.event_name_1.fillna('none').unique())).codes
    evt=pd.Categorical(cal.event_type_1.fillna('none'),categories=sorted(cal.event_type_1.fillna('none').unique())).codes
    out['ev1']=tile(ev[days]).astype(np.int16); out['evt1']=tile(evt[days]).astype(np.int8)
    ev2=cal.event_name_1.shift(-1).fillna('none'); out['ev_next']=tile(pd.Categorical(ev2,categories=sorted(ev2.unique())).codes[days]).astype(np.int16)
    snap=np.zeros((N,D),np.int8)
    for st,col in skeys.items():
        snap[meta.state_id.values==st]=cal[col].values[days]
    out['snap']=snap.ravel()
    out['h']=tile(np.maximum(days-T+1,0)).astype(np.int8)
    yv=Yf[:,days].ravel(); vv=(valid[:,days]&(days[None,:]>=first[:,None])&~np.isnan(pr)).ravel()
    return out,yv,vv,days
CATS=['item_id','dept_id','cat_id','store_id','state_id','dow','ev1','evt1','ev_next']
def fit_predict(meta,A,cal,PD,skeys,T,ndays=500,H=28,params=None,rounds=800,seed=0,log=True):
    t0=time.time()
    X,y,v,days=features(meta,A,cal,PD,skeys,T,T-ndays,H)
    N=A.shape[0]; D=len(days)
    istrain=np.tile(days<T,N)
    tr=istrain&v
    X=X.drop(columns=['h'])
    if log: print('feat',time.time()-t0,X.shape,tr.sum(),flush=True)
    p=dict(objective='tweedie',tweedie_variance_power=1.1,learning_rate=0.05,num_leaves=255,min_data_in_leaf=100,feature_fraction=0.7,bagging_fraction=0.7,bagging_freq=1,lambda_l2=0.1,max_bin=255,num_threads=6,verbose=-1,seed=seed)
    if params: p.update(params)
    ds=lgb.Dataset(X[tr],y[tr],categorical_feature=CATS,free_raw_data=True)
    m=lgb.train(p,ds,rounds)
    if log: print('train',time.time()-t0,flush=True)
    te=~istrain
    pred=m.predict(X[te]).reshape(N,H)
    return pred,m
