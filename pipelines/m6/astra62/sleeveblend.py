import numpy as np
from pathlib import Path
from features import fix
root=Path(__file__).resolve().parent
groups=[
 ('def',['m_switch_1','m_prem_1','l_switch_1']),('def',['l_slow_1','ll_trend_1','m_fast_1']),
 ('macro',['4_mix_inv','9_short_inv','18_med_inv']),('macro',['4_rmix','9_rmix','18_rf']),
 ('dyn',['prec160rob','pca160rob','pcaskip']),('dyn',['pca1600avg','pca520rob','prec1600rob']),
 ('lead',['1_1_smooth_top','1_3_smooth_top','5_5_reg_ridge']),('arb',['peers504_21_1','peers504_63_1','pair504_21_1'])]
def merged(bank,v,c):
    cov=(.94*c+.06*np.eye(len(v)))*np.outer(v,v);sd=lambda w:np.sqrt(max(1e-15,w@cov@w))
    out=[]
    for name,keys in groups:
        w=sum(bank[name][k]/sd(bank[name][k]) for k in keys);out.append(w/sd(w))
    return np.stack(out),sd
def fit(r,ts,t,hl,typ,lag=0):
    # Only fully realized windows are eligible. Estimate incremental mean return
    # beyond the incumbent, in ex ante risk units, and regularize towards no perturbation.
    j=(ts+20<=t-lag)&(ts>=480);n=j.sum();N=r.shape[-1]-1
    if n<14:return np.zeros(N)
    y=r[j];wt=.5**((t-ts[j]-20)/hl);wt/=wt.sum()
    m=np.einsum('n,nlk->k',wt,y)/y.shape[1];mu=m.copy()
    delta=y-m;cv=np.einsum('n,nlk,nlj->kj',wt,delta,delta)/y.shape[1];sd=cv.diagonal().clip(.02)**.5;corr=cv/sd[:,None]/sd[None,:]
    sh=m/sd
    # only ~one independent return per forecast window; conservative priors for the effective sample
    neff=min(n*3/20,1/(wt**2).sum()*3/20)
    shrink=neff/(neff+22)
    sr=(sh[1:]-corr[1:,0]*sh[0])*shrink*16
    sign=1 if typ!='revert' else -1
    if typ=='blend':sr=.55*sr+.45*(.50-corr[1:,0]*.95)
    v0=np.linalg.solve(corr[1:,1:]+np.eye(N)*1.5,np.clip(sr,-1.4,1.4))*sign
    return np.clip(v0,-.55,.55)
def update(p,w,v,c,bank,coef,strength):
    S,sd=merged(bank,v,c);adj=coef@S;ww=w+strength*sd(w)*adj
    return ww*(abs(w).sum()/abs(ww).sum())
def run():
    z=np.load('/tmp/prev6.npz');ts=z['ts'];V=z['V'];C=z['C'];fw=z['fw'];w=z['w'];basep=z['p'];Y=z['Y'];data={};store={};S=[];sd=[];annual=[]
    for name,_ in groups:
        if name in data:continue
        f=np.load('/tmp/'+name+'.npz');W=f['w'];ii=np.searchsorted(f['ts'],ts);data[name]={k:W[ii,j] for j,k in enumerate(f['keys'])}
    for i,t in enumerate(ts):
        b={name:{k:v[i] for k,v in dd.items()} for name,dd in data.items()};u,ss=merged(b,V[i],C[i]);S.append(u);sd.append(ss(w[i]))
    S=np.stack(S);sd=np.stack(sd);r=np.einsum('nod,nkd->nok',fw,np.concatenate([w[:,None,:]/sd[:,None,None],S],axis=1))
    from temporal import ev
    for hl in [160,480,2000]:
        for typ in ['increment','blend','revert']:
            co=np.stack([fit(r,ts,t,hl,typ) for t in ts]);key=f'{typ}{hl}';store[key]=fit(r,ts,int(np.load('/tmp/data.npz')['ts'][-1]),hl,typ)
            adj=np.einsum('nk,nkd->nd',co,S)*sd[:,None];annual.append(adj);results=[]
            for scale in [.25,.6]:
                W=w+scale*adj;W*=abs(w).sum(1,keepdims=True)/abs(W).sum(1,keepdims=True);results.append(ev(basep,W,Y,fw,ts)[1])
            print(key,results,flush=True)
    np.savez('/tmp/meta7.npz',adj=annual,keys=list(store))
    np.savez(root/'sleeve_coef.npz',**store)
if __name__=='__main__':run()
def banknow(hist,t,d):
    from defensive import calc as defensive
    from macro import calc as macro
    from dynamichedge import Dynamic
    from leadlag import calc as lag
    from statarb import construct
    k,x,_=lag(hist,t,d)
    return dict(def_=None,**{'def':defensive(hist,t,d),'macro':macro(hist,t,d),'dyn':Dynamic(hist).weights(t,d),'lead':dict(zip(k,x.T)),'arb':construct(hist,t,d)})
