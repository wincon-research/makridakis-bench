import numpy as np
from evaluate import balance
def scores(p,v,c):
    u=np.log(p.clip(.002,1));sym=.5*(u+u[:,::-1]);odd=.5*(u-u[:,::-1]);q=np.arange(5)-2
    cv=c*np.outer(v,v);rs=(cv.diagonal()+cv.mean()-2*cv.mean(0)).clip(1e-10)**.5;beta=cv.mean(0)/cv.mean()
    # Distinguish confidence in central-vs-tail and outer-vs-inner rank direction
    tail=odd[:,4:]*np.array([-1,0,0,0,1]);inner=odd[:,3:4]*np.array([0,-1,0,1,0]);skew=(u@np.array([-.4,.8,0,-.8,.4]))[:,None]*np.array([-.4,.8,0,-.8,.4])
    prior=v*v;drag=((prior-prior.mean())/rs*np.sqrt(20)).clip(-.6,.6)[:,None]*q;d2=(rs/np.median(rs)-1).clip(-.8,2)[:,None]
    return dict(odd=odd,sym=sym-sym.mean(0),skew=skew,drag=drag,inner=inner,tail=tail,volodd=d2*odd)
def run():
    from temporal import ev
    a=np.load('/tmp/prev10.npz');ts=a['ts'];P=a['p'];W=a['w'];V=a['V'];C=a['C'];Y=a['Y'];fw=a['fw'];A=[scores(p,v,c) for p,v,c in zip(P,V,C)];np.savez('/tmp/rel11.npz',**{k:np.stack([d[k] for d in A]) for k in A[-1]})
    for k in A[-1]:
        val=np.stack([d[k] for d in A])
        for q in [-.28,.28]:
            pp=balance(P*np.exp(np.clip(q*val,-1.5,1.5)));print(k,q,ev(pp,W,Y,fw,ts)[0],flush=True)
if __name__=='__main__':run()
