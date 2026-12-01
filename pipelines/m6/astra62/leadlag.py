import numpy as np
from features import fix,scenario_probs
from portfolio import portmap
def roll(z,l):
    a=np.vstack([np.zeros(z.shape[1]),np.cumsum(z,axis=0)])
    return (a[l:]-a[:-l])/np.sqrt(l)
def calc(hist,t,d,full=True):
    v=d['v'];C=d['cor'];N=len(v);R=hist.r[1:t+1];s=fix(hist.stdret[1:t+1]).clip(-6,6);s-=s.mean(0)
    S={};E={}
    for look,h in [(1,1),(1,3),(1,20),(5,5),(5,20),(20,20),(63,20)]:
        x=roll(s,look);y=roll(s,h)
        y=y[look:];cur=x[-1];x=x[:-h]
        ln=len(x); decay=.5**(np.arange(ln-1,-1,-1)/500);decay/=decay.sum();xc=x-decay@x;yc=y-decay@y;curr=cur-decay@x
        # frequency specific covariance, regularized filtering of canonical lead-lag modes
        A=(xc*decay[:,None]).T@xc;B=(yc*decay[:,None]).T@yc;G=(xc*decay[:,None]).T@yc
        ex,ux=np.linalg.eigh(A);ey,uy=np.linalg.eigh(B); ex=ex.clip(.002);ey=ey.clip(.002)
        # staleness often strongest for leading factor innovations, shrink the less statistically representative PCs
        for k,sh in [('reg',.7),('smooth',3.0)]:
            w_x=(ux*(1/np.sqrt(ex+sh)))@ux.T;w_y=(uy*(1/np.sqrt(ey+.25)))@uy.T
            J=w_x@G@w_y;u,l,vt=np.linalg.svd(J,full_matrices=False);pc=curr@w_x@u;Y=vt@(uy*np.sqrt(ey+.25))@uy.T
            for name,a in [('ridge',l),('top',l*np.exp(-np.arange(N)/5)),('sparse',l*np.maximum(0,1-(.65*l[min(9,N-1)]/l.clip(.00001))**2))]:
                mu=(pc*a)@Y;key=f'{look}_{h}_{k}_{name}';E[key]=mu*np.sqrt(h)
        # diagonal and market lag predictability with shrinkage across assets
        mu1=curr*G.diagonal()/np.maximum(.3,np.diag(A))
        if look==1:
            key=f'auto{h}';E[key]=mu1*np.sqrt(h)
    keys=list(E);mus=np.stack([E[k] for k in keys],1);ws=portmap(mus,d,shrink=.10)
    return keys,ws,E
def run():
    from features import History
    import pandas as pd
    z=np.load('/tmp/data.npz');ts=z['ts'];p=pd.read_csv('/task/prices.csv',index_col=0).ffill();hist=History(p);rr=p.pct_change(fill_method=None).values[1:];cs=z['D'];vs=z['M'];P=[];W=[];M=[]
    for ii,t in enumerate(ts):
        d=dict(v=vs[ii],cor=cs[ii],eligible=np.isfinite(hist.lp[t]));keys,w,mu=calc(hist,t,d);W.append(w.T);M.append(np.stack(list(mu.values())))
        ret=fix(rr[t:t+20]) if t+20<len(p) else np.zeros((20,100));P.append(ret@w)
    np.savez('/tmp/lead.npz',w=W,mu=M,p=P,keys=keys,ts=ts)
if __name__=='__main__':run()
