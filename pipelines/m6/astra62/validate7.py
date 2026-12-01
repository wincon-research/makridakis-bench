import numpy as np
from evaluate import balance
def correct(p,s):
    q=np.arange(5)-2
    # Realized upper-semivariance vs lower-semivariance: positive skew moves the typical
    # outcome below the mean; avoid translating mean-return views directly into median rank.
    mu=-.046*s['marketasym']-.020*s['resasym']
    return balance(p*np.exp(mu[...,None]*q-.03*s['markettail'][...,None]*(q*q-2)))
def run():
    from temporal import ev
    a=np.load('/tmp/prev6.npz');z=np.load('/tmp/meta7.npz');K=list(z['keys']);x=z['adj'];ts=a['ts'];w=a['w'];P=correct(a['p'],dict(np.load('/tmp/ju7.npz')));Y=a['Y'];fw=a['fw']
    D=.55*x[K.index('revert480')]+.25*x[K.index('revert160')]+.20*x[K.index('revert2000')];W=w+.34*D;W*=abs(w).sum(1,keepdims=True)/abs(W).sum(1,keepdims=True);rr=np.log1p(np.einsum('tij,tj->ti',fw,W));print(ev(P,W,Y,fw,ts),[round(rr[i::7].sum()/rr[i::7].std(ddof=1),2) for i in range(7)])
    np.savez('/tmp/prev7.npz',p=P,w=W,Y=Y,fw=fw,ts=ts,V=a['V'],C=a['C'])
if __name__=='__main__':run()
