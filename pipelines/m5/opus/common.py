import json, numpy as np, pandas as pd, os
def load(inp):
    ids=[];Y=[];meta=[]
    with open(os.path.join(inp,'train.jsonl')) as f:
        for line in f:
            d=json.loads(line)
            ids.append(d['series_id']); Y.append(d['y'])
            meta.append({k:d[k] for k in ['series_id','item_id','dept_id','cat_id','store_id','state_id','horizon']})
    L=max(len(y) for y in Y)
    A=np.full((len(Y),L),np.nan,dtype=np.float32)
    for i,y in enumerate(Y): A[i,L-len(y):]=y
    meta=pd.DataFrame(meta)
    return meta,A
def wrmsse_setup(meta,A,prices_daily):
    # A: train (N,T) ; prices_daily: (N,T) price per day for last 28 days
    N,T=A.shape
    levels=[[],['state_id'],['store_id'],['cat_id'],['dept_id'],['state_id','cat_id'],['state_id','dept_id'],['store_id','cat_id'],['store_id','dept_id'],['item_id'],['item_id','state_id'],['item_id','store_id']]
    mats=[]
    import scipy.sparse as sp
    for lv in levels:
        if not lv: g=np.zeros(N,int)
        else: g=meta[lv].astype(str).agg('|'.join,axis=1).factorize()[0] if len(lv)>1 else meta[lv[0]].factorize()[0]
        M=sp.csr_matrix((np.ones(N),(g,np.arange(N))),shape=(g.max()+1,N))
        mats.append(M)
    Y0=np.nan_to_num(A)
    dollar=(Y0[:,-28:]*prices_daily).sum(1)
    out=[]
    for M in mats:
        agg=M@Y0
        sc=[]
        for r in agg:
            nz=np.nonzero(r)[0]
            s=r[nz[0]:] if len(nz) else r
            sc.append(np.mean(np.diff(s)**2) if len(s)>1 else 1.0)
        sc=np.array(sc); sc[sc==0]=1
        w=M@dollar; w=w/w.sum()/12
        out.append((M,sc,w))
    return out
def wrmsse(setup,F,Ytrue):
    tot=0
    for M,sc,w in setup:
        e=((M@F-M@Ytrue)**2).mean(1)
        tot+=np.sum(w*np.sqrt(e/sc))
    return tot
def daily_prices(inp,meta,days):
    # days: list of d indices (1-based) -> (N,len) price matrix
    cal=pd.read_csv(os.path.join(inp,'calendar.csv'))
    cal['dn']=cal.d.str[2:].astype(int)
    wk=cal.set_index('dn').wm_yr_wk
    sp=pd.read_csv(os.path.join(inp,'sell_prices.csv'))
    key=meta.store_id+'_'+meta.item_id
    P=sp.pivot_table(index=sp.store_id+'_'+sp.item_id,columns='wm_yr_wk',values='sell_price')
    P=P.reindex(key.values)
    cols=[wk[d] for d in days]
    return P.reindex(columns=cols).values
