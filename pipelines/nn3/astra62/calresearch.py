import datetime,calendar
import numpy as np
from scipy.ndimage import uniform_filter1d
from common import *
def calmat(i,L):
    start=datetime.date(2000+i//12,i%12+1,1)
    mat=[]
    for j in range(L):
        m=(start.month-1+j)%12+1;y=start.year+(start.month-1+j)//12
        dow,nd=calendar.monthrange(y,m)
        mat.append([nd//7+int((k-dow)%7<nd%7) for k in range(7)])
    return np.array(mat,dtype=float)
def adjmat(L,wd=10):
    t=np.arange(L)
    # nuisance design intercept, month effect, slow piecewise linear trend
    X=np.c_[np.eye(12)[t%12],t]+0.
    for u in np.arange(wd,L-wd//2,wd): X=np.c_[X,(t-u).clip(0)]
    return np.eye(L)-X@np.linalg.pinv(X)
def run(mask):
    rs,ys=read()
    Y=np.array([ys[i] for i in mask]).T; y=np.log(Y);L=len(y)
    R=adjmat(L);z=R@y
    z/=np.sqrt(np.mean(z**2,axis=0))+1e-10
    res=[]
    for i in range(28*12):
        C=R@calmat(i,L); s=np.arange(7)
        for wk in [5,7]:
            X=(C[:,:wk].sum(axis=1)[:,None] if wk!=7 else C)
            p=X@np.linalg.lstsq(X,z,rcond=1e-7)[0]
            res.append([np.mean(z*p),i,wk])
    for wk in [5,7]:
        for v,i,_ in sorted([r for r in res if r[2]==wk],reverse=True)[:5]: print(v,2000+i//12,i%12+1,wk)
    return
if __name__=='__main__':
 lens=np.array(list(map(len,read()[1])))
 for n in np.unique(lens):
    if np.sum(lens==n)>=3: print('N',n);run(np.where(lens==n)[0])
