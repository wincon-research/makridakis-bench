"""Scale-free discrete-state adjustment, only when history shows persistent atoms."""
import numpy as np
from numba import njit,prange
@njit(cache=True)
def snap_one(z,p,s,aggr):
    n=len(z);h=len(p);out=p.copy();v=z[-min(400,n):];m=len(v);scale=max(np.mean(np.abs(np.diff(v))),np.std(v)*.080,.0001*abs(z[-1]),.00001);ep=max(.002*scale,.00001)
    # Collect repeated levels in a recent adaptive window; fuzzy grouping tolerates small revisions.
    ar=np.argsort(v);states=np.empty(m);label=np.zeros(m,np.int32);ct=0
    for ii in ar:
        if not ct or v[ii]>states[ct-1]+ep:
            states[ct]=v[ii];ct+=1
        label[ii]=ct-1
    if ct==1:out[:]=out*.15+.85*z[-1];return out
    if ct>.90*m:return out
    weights=np.zeros(ct);rates=np.zeros(ct);wt=.5**((np.arange(m)[::-1])/(2.8*h+3.));prev=label[-1]
    for i in range(m):weights[label[i]]+=wt[i];rates[label[i]]+=1
    rates/=m;weights/=np.sum(weights)
    for j in range(h):
        # empirical conditional state probabilities at the requested horizon
        t=j+1;freq=np.zeros(ct);c=0.;phase=np.zeros(ct);ph=0.
        for k in range(m-t):
            w=wt[k+t]
            if label[k]==prev:
                freq[label[k+t]]+=w;c+=w
            if s>1 and (m-k-1)%s==0:
                phase[label[k+t]]+=w;ph+=w
        prior=.7*weights+.3*rates
        cond=(freq+(8.+.18*c)*prior)/(c+8.+.18*c)
        if ph>0:cond=.75*cond+.25*(phase+5*prior)/(ph+5)
        k=np.searchsorted(states[:ct],p[j]);L=max(0,k-3);R=min(ct,k+3)
        # estimate empirical mass at and around the closest stable state
        bestr=0.;target=p[j]
        for ix in range(L,R):
            dr=abs(p[j]-states[ix])/scale
            if rates[ix]*m<2. and weights[ix]<.5:continue
            a=cond[ix]
            # shrink only if a concentrated point mass lies very near the continuous point forecast
            proximity=max(0,1-dr/(aggr*(.10+1.10*a)))
            gain=proximity**1.0*min(1.,max(0.,(a-.08)/.48))
            if gain>bestr:bestr=gain;target=states[ix]
        out[j]=p[j]+bestr*(target-p[j])
    return out
@njit(cache=True,parallel=True)
def fn(y,n,h,s,off,P,aggr):
 st=n.cumsum()-n;out=P.copy()
 for i in prange(len(n)):out[i]=snap_one(y[st[i]:st[i]+n[i]-off],P[i],s,aggr)
 return out
def snap(d,off,P,aggr):return fn(d['y'].astype('float64'),d['lens'],d['h'],d['s'],off,P,aggr)
if __name__=='__main__':
 from data import cached
 from evalmodels import get,evaluate
 for g in ['YEARLY','QUARTERLY','MONTHLY','DAILY','HOURLY','WEEKLY']:
    d=cached(g);Y,sc=get(g);n=len(Y);idx=np.random.RandomState(177).permutation(n);te=idx[n//2:];p=np.load('/tmp/research/postpred2_'+g+'.npy');b=evaluate(Y[te],p[te],sc[te])
    print(g,'orig',b,flush=True)
    for a in [.6,1.,1.8,3.]:
        pr=snap(d,d['h'],p,a);v=evaluate(Y[te],pr[te],sc[te]);print(g,a,(v-b).round(6),np.mean(pr!=p).round(3),flush=True)
