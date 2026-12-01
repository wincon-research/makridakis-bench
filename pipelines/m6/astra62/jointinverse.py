import numpy as np
from features import fix
from evaluate import balance
def paths(hist,t,v,h=20,B=480):
    z=fix(hist.stdret[max(1,t-900):t+1]).clip(-8,8);cs=np.r_[np.zeros((1,len(v))),z.cumsum(0)];rng=np.random.default_rng(87143)
    a=[]
    for k in (4,20):
        ii=rng.integers(0,len(z)-k+1,size=(B,h//k));s=np.where(rng.random(ii.shape)>.5,1.,-1.);d=np.einsum('ij,ijn->in',s,cs[ii+k]-cs[ii])/np.sqrt(max(1,(h//k)*k))
        a.append(d)
    d=np.concatenate(a);return d
def inverse(hist,t,p,v,c,h=20):
    D=paths(hist,t,v,h);y=np.argsort(np.argsort(D*v,1),1)//20;B=len(y);N=len(v)
    # leverage antisymmetry of the rank code and return to obtain an exactly zero-drift prior
    O=(y-2.)/1.42;K=np.array([-.40,.8,0,-.8,.4]);S=K[y];X=np.concatenate([O,S],1);a=p@(np.arange(5)-2)/1.42;b=p@K;target=np.r_[a,b];G=X.T@X/B
    coeff=np.linalg.solve(G+.42*np.eye(2*N),target);tilt=(X@coeff).clip(-2.5,2.5);mu=tilt@D/B
    # pooled-view posterior projection (basis-induced distribution; shrink only directional component)
    H=np.stack([np.mean(((y==k)*1.-(y==(4-k)))*tilt[:,None],axis=0)*.5 for k in range(5)],1);sym=(p+p[:,::-1])*.5
    # fractional move toward coherent marginal means, preserve positive probabilities
    adj=(H-(p-sym))/sym.clip(.02);cv=c*np.outer(v,v);risk=lambda w:np.sqrt(np.maximum(1e-16,np.sum(w*(cv@w),axis=0)))
    Q=np.linalg.inv(.80*c+.20*np.eye(N));w=Q@mu;u=Q@(mu-mu.mean())
    # observable expected excess growth from daily constant-weight trading, purged common market terms
    rebal=Q@(v-np.mean(v));W=np.stack([w,u,rebal],1);W=np.clip(W,-4*abs(W).mean(0),4*abs(W).mean(0))/v[:,None]
    return W/risk(W),adj
def study():
    from features import History
    import pandas as pd
    hist=History(pd.read_csv('/task/prices.csv',index_col=0).ffill());a=np.load('/tmp/prev10.npz');ts=a['ts'];P=a['p'];W=a['w'];V=a['V'];C=a['C'];D=[];F=[]
    for t,p,v,c in zip(ts,P,V,C):
        w,adj=inverse(hist,t,p,v,c);D.append(w);F.append(adj)
    np.savez('/tmp/joint11.npz',ts=ts,D=D,F=F)
def check():
    from temporal import ev
    a=np.load('/tmp/prev10.npz');ts=a['ts'];P=a['p'];W=a['w'];V=a['V'];C=a['C'];Y=a['Y'];fw=a['fw'];b=np.load('/tmp/joint11.npz');D=b['D'];F=b['F']
    for q in (0,.2,.55,1.):
        p=balance(P*np.exp(np.clip(F*q,-1.6,1.6)));print('P',q,ev(p,W,Y,fw,ts)[0],flush=True)
    for j in range(3):
        for g in (.14,.36):
            WW=W+g*D[:,:,j]*np.sqrt(np.einsum('ti,tij,tj->t',W*V,C,W*V))[:,None];WW*=abs(W).sum(1,keepdims=True)/abs(WW).sum(1,keepdims=True);rr=np.log1p(np.einsum('tij,tj->ti',fw,WW));print('W',j,g,ev(P,WW,Y,fw,ts)[1],np.median([rr[k::7].sum()/rr[k::7].std(ddof=1) for k in range(7)]),flush=True)
if __name__=='__main__':study();check()
