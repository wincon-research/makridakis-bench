import numpy as np
from scipy.cluster.hierarchy import linkage,fcluster
from scipy.spatial.distance import squareform
from features import fix
from premia import unit
def calc(hist,t,d):
    c=d['cor'];v=d['v'];ok=d['eligible'];N=len(v);V=np.roll(hist.v[0:t+1],1,axis=0)[1:];S=fix(hist.r[1:t+1]/V).clip(-8,8);X=fix(hist.r[1:t+1]/v).clip(-10,10);R0=fix(np.expm1(hist.r[1:t+1])/V).clip(-10,10)
    dist=np.sqrt(.5*(1-np.minimum(.99999,abs(c))));np.fill_diagonal(dist,0)
    linked=linkage(squareform(dist,checks=False),method='average')
    wout={};sg=lambda x:np.tanh(x)
    for ncluster in (4,9,18):
        labels=fcluster(linked,ncluster,criterion='maxclust');G=np.unique(labels);L=len(G)
        fac=np.zeros((N,L)); fac2=fac.copy()
        for i,g in enumerate(G):
            ids=np.where((labels==g)&ok)[0]
            if len(ids):
                a=c[np.ix_(ids,ids)];eg,u=np.linalg.eigh(a);u=u[:,-1];u*=np.sign(u.sum()+1e-10)
                fac[ids,i]=u/np.sqrt(max(.05,eg[-1]))
                fac2[ids,i]=abs(u)/np.sqrt(max(.05,eg[-1]))
        # unit risk factors
        H=fac.T@c@fac;vol=H.diagonal().clip(.01)**.5
        dst=(S@fac);r2=R0@fac
        z={}
        for l in (10,21,42,63,126,252,504,2000):
            m=min(l,t);rr=dst[-m:];z[l]=rr.sum(0)/np.maximum(.22,rr.std(0))/np.sqrt(m)
        short=.35*z[10]+.4*z[21]+.25*z[42]
        med=.4*z[42]+.35*z[63]+.25*z[126]
        long=.35*z[126]+.35*z[252]+.3*z[504];mix=.23*short+.45*med+.32*long
        # estimate persistent Sharpe direction and trend-following. Prior favors positively oriented clusters.
        base=(.55+sg(z[2000])*.45)
        ci=np.linalg.inv(.5*H+.50*np.eye(L))
        for nm,s in dict(base=base,short=sg(short),med=sg(med),long=sg(long),mix=sg(mix),
                         blend=.4*base+.6*sg(mix),tact=base*(.50+sg(mix)),
                         dif=sg(.75*med+.4*long-.25*short)).items():
            for adj,coef in [('diag',s),('inv',ci@s)]:
                w=fac@coef/v ; wout[f'{ncluster}_{nm}_{adj}']=unit(w)
        # cross-cluster relative trend and reversal in constituent-specific part
        prj=fac@ci@fac.T@c; fz=(S@fac)@ci@fac.T@c
        res=S-fz
        for name,sc in [('rf',-.4*res[-5:].sum(0)/2.24-.6*res[-21:].sum(0)/4.58),('rslow',res[-126:].sum(0)/11),('rmix',.55*res[-126:].sum(0)/11-.45*res[-10:].sum(0)/3)]:
            w0=(np.eye(N)-prj)@np.tanh(sc)*ok/v; wout[f'{ncluster}_{name}']=unit(w0)
    return wout
def run():
    from features import History
    import pandas as pd
    z=np.load('/tmp/data.npz');ts=z['ts'];lp=z['lp'];rr=np.expm1(np.diff(lp,axis=0));c=z['D'];v=z['M'];hist=History(pd.DataFrame(np.exp(lp)));P=[];W=[]
    for ii,t in enumerate(ts):
        d=dict(v=v[ii],cor=c[ii],eligible=np.isfinite(lp[t]));dic=calc(hist,t,d);w=np.stack(list(dic.values()),axis=1);W.append(w.T);ret=fix(rr[t:t+20]) if t+20<len(lp) else np.zeros((20,100));P.append(ret@w)
    np.savez('/tmp/macro.npz',w=W,p=P,keys=list(dic),ts=ts)
if __name__=='__main__':run()
