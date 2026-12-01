import numpy as np
from evaluate import balance
from portfolio import portmap
from pathlib import Path
root=Path(__file__).resolve().parent
def moments():
    a=np.arange(-2.,3);B=np.stack([a,a*a-2,np.sign(a)*(abs(a)==1)-a*.2]);B-=B.mean(1,keepdims=True);return B/np.linalg.norm(B,axis=1,keepdims=True)
def fit(t,p,y,ts):
    B=moments();res=(np.eye(5)[np.nan_to_num(y).astype(int)]-p)@B.T
    ok=np.isfinite(y)&np.isfinite(res[:,:,0]);res=np.nan_to_num(res)
    # count effective independent horizons, ignoring right censored forecasts
    ans=[]
    for hl in (63,252,1000):
        w=2**(-(t-ts-20)/hl)*(ts+20<=t);freq=w@ok+33.
        ans.append(np.einsum('t,tnk,tn->nk',w,res,ok)/freq[:,None])
    return np.stack(ans)
def corrections(a,C,V):
    # separate factor-aligned calibration from asset-specific historical errors
    cov=C*np.outer(V,V);rel=cov-cov.mean(0)-cov.mean(0)[:,None]+cov.mean();sv=rel.diagonal().clip(1e-12)**.5;rc=rel/np.outer(sv,sv)
    e,u=np.linalg.eigh(rc);P=u[:,-6:]@u[:,-6:].T
    sys=np.einsum('ij,hjk->hik',P,a); idio=a-sys
    return sys,idio
def corrected(p,sc):
    return balance(p*np.exp(np.clip(5*sc@moments(),-1.6,1.6)))
def run():
    from temporal import ev
    a=np.load('/tmp/prev9.npz');ts=a['ts'];p=a['p'];y=a['Y'];V=a['V'];C=a['C'];w=a['w'];fw=a['fw']
    out=[];D=[]
    for i,t in enumerate(ts):
        f=fit(t,p,y,ts);s,d=corrections(f,C[i],V[i]);out.append([s,d])
    A=np.array(out);print('baseline',ev(p,w,y,fw,ts),flush=True)
    for ix in range(2):
        for h in range(3):
            for k in range(3):
                sc=np.zeros_like(A[:,ix,h]);sc[:,:,k]=A[:,ix,h,:,k]
                print('test',ix,h,k,ev(corrected(p,sc*.5),w,y,fw,ts)[0],flush=True)
    np.savez('/tmp/bias10.npz',A=A,ts=ts)
if __name__=='__main__':run()
