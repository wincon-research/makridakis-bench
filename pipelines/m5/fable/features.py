import numpy as np, pandas as pd
SHIFT=28
def rolling_mean(X,w):
    # mean over [t-w+1..t] along axis1, nan for t<w-1
    c=np.cumsum(np.concatenate([np.zeros((X.shape[0],1),np.float64),X],1),1)
    out=np.full(X.shape,np.nan,np.float32); out[:,w-1:]=((c[:,w:]-c[:,:-w])/w).astype(np.float32); return out
def shift(X,k):
    out=np.full(X.shape,np.nan,np.float32); out[:,k:]=X[:,:-k]; return out
def build(Y,price,meta,cal,days,snapmap):
    """Y: n x T sales (T may include test days as zeros/NaN), price n x T', days: array of day indices (0-based) to emit rows for.
    Returns DataFrame of features (rows ordered series-major within each day? -> day-major: for d in days for i in series)."""
    n,T=Y.shape
    Ys=shift(Y,SHIFT)  # Ys[:,t]=Y[:,t-28]
    days=np.asarray(days); D=len(days)
    out={}
    def put(name,M): out[name]=np.ascontiguousarray(M[:,days].T.reshape(-1)).astype(np.float32)
    for k in range(7): put(f'lag{SHIFT+k}',shift(Y,SHIFT+k))
    for k in (35,42,49,56): put(f'lag{k}',shift(Y,k))
    Yz=np.nan_to_num(Ys); del Ys
    rm28=rolling_mean(Yz,28)
    for w in (7,14,56,180): put(f'rm{w}',rolling_mean(Yz,w))
    put('rm28',rm28)
    sq=rolling_mean(Yz*Yz,28); put('rs28',np.sqrt(np.maximum(sq-rm28**2,0))); del sq
    put('zf28',rolling_mean((Yz==0).astype(np.float32),28)); del Yz
    wk4=(shift(Y,28)+shift(Y,35)+shift(Y,42)+shift(Y,49))/4
    put('wk4',wk4); put('wk4r',wk4/(rm28+0.1)); del wk4,rm28
    P=price[:,:T]
    put('price',P)
    pm=np.nanmax(np.where(np.isnan(P),-1,P),axis=1,keepdims=True); put('pr_max',P/np.where(pm<=0,np.nan,pm))
    put('pr_lag7',P/shift(P,7)); put('pr_lag28',P/shift(P,28))
    out['sid']=np.tile(np.arange(n),D)
    out['day']=np.repeat(np.asarray(days),n)
    df=pd.DataFrame(out)
    for c in ['item_id','dept_id','cat_id','store_id','state_id']:
        codes=pd.factorize(meta[c])[0].astype(np.int32); df[c]=codes[df.sid.values]
    c=cal.iloc[df.day.values]
    df['wday']=c.wday.values.astype(np.int8); df['month']=c.month.values.astype(np.int8)
    dt=pd.to_datetime(c.date.values); df['dom']=dt.day.astype(np.int8); df['woy']=dt.isocalendar().week.values.astype(np.int8)
    ev_names=['none']+sorted(set(cal.event_name_1.dropna().unique())); ev_types=['none']+sorted(set(cal.event_type_1.dropna().unique()))
    df['ev1']=c.event_name_1.fillna('none').map({k:i for i,k in enumerate(ev_names)}).fillna(0).values.astype(np.int16)
    df['evt1']=c.event_type_1.fillna('none').map({k:i for i,k in enumerate(ev_types)}).fillna(0).values.astype(np.int8)
    df['ev2']=(~c.event_name_2.isna()).values.astype(np.int8)
    # snap for the series' state
    st=meta.state_id.values[df.sid.values]
    snap=np.zeros(len(df),np.int8)
    for s,col in snapmap.items():
        m=st==s; snap[m]=c[col].values[m]
    df['snap']=snap
    # event in next/prev days
    ev=(~cal.event_name_1.isna()).values.astype(np.int8)
    for k in (1,2,-1):
        e=np.roll(ev,-k); df[f'ev_n{k}']=e[df.day.values]
    df['y']=np.concatenate([Y[:,d] for d in days])
    return df
FEATS=None
