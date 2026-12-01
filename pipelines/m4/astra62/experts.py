import numpy as np,os
from numba import njit,prange
from stats import stat_one
@njit(cache=True)
def autoreg(y,h,s,P):
    n=len(y)
    # normalized changes forecast from current level, seasonal differences, low-pass features
    scale=max(np.mean(np.abs(np.diff(y))),.0001*np.mean(np.abs(y)),1.e-7)
    z=(y-y[-1])/scale;X=np.ones((n,16))
    for i in range(n):
        for j,k in enumerate((1,2,3,4,max(1,P-1),P,P+1,2*P)):
            X[i,j]=(z[max(0,i-k)]-z[i])
        for j,k in enumerate((3,6,12,P,2*P,max(12,3*h))):
            X[i,8+j]=np.mean(z[max(0,i-k+1):i+1])-z[i]
        X[i,14]=(z[i]-z[:i+1].mean())
    # build direct h output ridge with level/trend priors and lag differences centered to last level
    st=min(max(4,P),max(1,n//4));end=n-h;out=np.zeros((3,h))+y[-1]
    if end<=st+3:return out
    Z=X[st:end].copy();tx=X[n-1].copy();Y=np.empty((end-st,h))
    for i in range(st,end):
        for j in range(h):Y[i-st,j]=z[i+j+1]-z[i]
    # weighted posterior fit; very noisy predictors with near-zero variation penalized
    norm=np.zeros(16)
    for col in range(16):norm[col]=max(1.,np.sqrt(np.mean(Z[:,col]**2)))
    Z/=norm;tx/=norm
    w=.60+.4*np.exp(np.arange(st-end,0)/max(12.,5*h))
    T=Z.T@(Z*w[:,None]);b=Z.T@(Y*w[:,None]);K=end-st
    for k,pen in enumerate((.025,.15,.7)):
        ridge=np.eye(16)*(1+pen*K);ridge[15,15]*=1.1
        coef=np.linalg.solve(T+ridge,b)
        out[k]=y[-1]+scale*(tx@coef)
    return out
@njit(cache=True,parallel=True)
def compute(y,lens,h,s,off):
    ends=np.cumsum(lens);A=np.zeros((len(lens),16,h))
    for i in prange(len(lens)):
        z=y[ends[i]-lens[i]:ends[i]-off];pr,_=stat_one(z,h,s);A[i,:13,:]=pr
        per=s if s>1 else (7 if h==14 else (52 if h==13 else 1))
        A[i,13:,:]=autoreg(z[-max(500,per*16):],h,s,per)
    return A
def exps(d,off=0):return compute(d['y'].astype('float64'),d['lens'],d['h'],d['s'],off)
if __name__=='__main__':
 from data import cached
 from evalmodels import evaluate,get
 for g in ['YEARLY','MONTHLY','QUARTERLY','WEEKLY','DAILY','HOURLY']:
    d=cached(g);p=exps(d,d['h']);np.save('/tmp/research/'+g+'_experts.npy',p.astype('float32'))
    for j in range(p.shape[1]):print(g,j,evaluate(get(g)[0],p[:,j],get(g)[1]).round(4),flush=True)
