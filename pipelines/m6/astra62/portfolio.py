import numpy as np
from features import fix,rank
def signals(f,n,d):
    r={k:fix(f[:,i]) for i,k in enumerate(n)}
    c=d['cor'];v=d['v'];N=len(v);sig={}
    def add(k,x): sig[k]=fix(x)+np.zeros(N)
    add('risk',1);add('min',1/np.maximum(.15,v/np.median(v)))
    add('arlog',v*30);add('negvol',-v*30)
    add('beta',r['corm']);add('antibeta',-rank(r['beta']))
    for l in (1,5,10,21,42,63,126,252,504,1260):
        for name in ('z','res','peer','unm'):
            x=r[name+str(l)]
            add(name+str(l),x)
            if name=='z': add('trend'+str(l),np.tanh(x));add('rank'+str(l),rank(x));add('factor'+str(l),x-r['res'+str(l)])
    for l in (21,63,252):
        add('draw'+str(l),rank(r['draw'+str(l)]))
        add('skew'+str(l),rank(r['skew'+str(l)]))
    add('volshift',rank(r['vs10']));add('idvol',rank(r['resvar']))
    add('52wh',rank(r['draw252'])*.7+rank(r['z252'])*.3)
    add('svol',-rank(np.log(v)))
    return sig
def portmap(mu,d,shrink=.25,risk=.0025,cap=4):
    # each column is a candidate standardized mean vector
    v=d['v'];c=d['cor'];e=d['eligible']&(v>0);I=np.eye(len(v))
    corr=c*(1-shrink)+I*shrink; Q=np.linalg.inv(corr);Q[~e,:]=0;Q[:,~e]=0
    x=Q@mu
    x=np.clip(x,-4*(np.abs(x).mean(0)+1e-10),4*(np.abs(x).mean(0)+1e-10))
    w=x/v[:,None]
    a=np.abs(w).sum(0)+1e-14;w/=a
    # cap net notional on a single asset to limit sensitivity
    for _ in range(4):
        w=np.clip(w,-.15,.15)
        w/=np.abs(w).sum(0)+1e-14
    a=w*v[:,None];vol=np.sqrt((a*(corr@a)).sum(0).clip(1e-12))
    return w*np.clip(risk/vol,.25,1.)
def run():
    z=np.load('/tmp/data.npz');ts=z['ts']; lp=z['lp']; prices=np.exp(lp); r=np.expm1(np.diff(lp,axis=0));x=z['X']; ds=z['D'];vs=z['M'];names=z['n']
    allp=[];allw=[];mus=[]
    for j,t in enumerate(ts):
        d=dict(v=vs[j],cor=ds[j],eligible=np.isfinite(lp[t]))
        sig=signals(x[j],names,d); keys=list(sig);mu=np.stack(list(sig.values()),1)
        weights=np.stack([portmap(mu,d,shrink=sh) for sh in [.05,.30,.75]])
        allw.append(weights)
        ret=fix(r[t:t+20]) if t+21<=len(lp) else np.zeros((20,mu.shape[0]))
        allp.append(np.log1p(ret@weights));mus.append(mu)
    np.savez('/tmp/pf.npz',p=allp,w=allw,keys=keys,ts=ts,mu=mus)
if __name__=='__main__':run()
