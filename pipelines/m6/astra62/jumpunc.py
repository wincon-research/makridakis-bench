import numpy as np
from features import fix
from evaluate import balance
def scores(hist,t,v,c):
    R=hist.r[1:t+1];Z=fix(hist.stdret[1:t+1]).clip(-10,10);e,u=np.linalg.eigh(c);p=u[:,-5:]@u[:,-5:].T
    # Excess returns in the rank-relevant coordinates and idiosyncratic outliers
    ex=(Z*v-(Z*v).mean(1)[:,None]);ex/=ex[-250:].std(0).clip(.0003)
    res=(Z-Z@p);res/=res[-250:].std(0).clip(.12);out={}
    for name,x in [('market',ex),('res',res)]:
        l=min(400,len(x));x=x[-l:];sd=x.std(0).clip(.05)
        y=x/sd
        # Jump concentration and dependence of risk on isolated outliers
        tail=(np.mean(y**2*(abs(y)>2.2),axis=0));skew=np.mean(y.clip(-4,4)**3,axis=0);asym=np.mean(y**2*np.sign(y),axis=0)
        nb=len(x)//20;mb=np.mean(y[-nb*20:].reshape(nb,20,-1)**2,axis=1).clip(.05)
        for nm,val in [('tail',tail),('burst',np.log(mb).std(0)),('skew',skew),('asym',asym)]:
            out[name+nm]=(val-np.median(val)).clip(-2,2)
    return out
def run():
    import pandas as pd
    from temporal import ev
    from features import History
    a=np.load('/tmp/prev6.npz');ts=a['ts'];p=a['p'];w=a['w'];Y=a['Y'];fw=a['fw'];V=a['V'];C=a['C'];hist=History(pd.read_csv('/task/prices.csv',index_col=0).ffill());A=[scores(hist,t,v,c) for t,v,c in zip(ts,V,C)];qt=np.arange(5)-2;S={}
    for k in A[0]:
        val=np.stack([d[k] for d in A]);S[k]=val;f=qt if k.endswith(('skew','asym')) else qt*qt-2
        for co in (-.12,.12):
            pp=balance(p*np.exp(co*val[...,None]*f))
            print(k,co,ev(pp,w,Y,fw,ts)[0])
    np.savez('/tmp/ju7.npz',**S)
if __name__=='__main__':run()
