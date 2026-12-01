import numpy as np
from features import fix
from portfolio import portmap
class Phase:
    def __init__(self,hist,dates):
        self.day=np.array(dates,dtype='datetime64[D]').astype(int)
        n=len(self.day);Z=fix(hist.stdret).clip(-8,8);self.res=np.zeros_like(Z);self.scale=np.zeros_like(Z)
        for t in range(64,n,21):
            a=Z[max(1,t-270):t];cv=a.T@a;v=cv.diagonal().clip(1)**.5;c=cv/v[:,None]/v[None,:];eg,u=np.linalg.eigh(c);f=u[:,-6:]
            e=np.eye(len(c))-f@f.T;res=a@e;sd=res.std(0).clip(.15);self.res[t:t+21]=Z[t:t+21]@e/sd
            self.scale[t:t+21]=sd
        self.valid=np.isfinite(hist.r)
    def calc(self,t,h=20):
        # seasonal harmonics of residual jump intensity, shrink amplitudes that switch sign between years
        D=self.day[64:t+1];z=self.res[64:t+1].clip(-6,6);ok=self.valid[64:t+1];n=len(z);fwd=self.day[t]+np.arange(1,h+1)*1.4
        events=((abs(z)>1.8)*.7+(abs(z)>2.8))*ok
        ener=np.log1p(z*z)*ok
        out={};weights=.5**((D-D[-1])/800)
        for k,per in [('quarter',91.3125),('year',365.25),('month',30.4375)]:
            harm=(1,2,3) if k!='year' else (1,2)
            def basis(x):
                return np.stack([g(i*2*np.pi*x/per) for i in harm for g in (np.cos,np.sin)],axis=-1)
            X=basis(D);xf=basis(fwd).mean(0);state=[]
            for name,yy in [('risk',ener),('jumps',events)]:
                target=yy-yy.mean(1,keepdims=True)
                w=weights/weights.sum();dm=target-w@target
                co=2*(X*w[:,None]).T@dm
                # align predicted future seasonal shift with historical seasonal pattern
                yhat=xf@co; xhat=X@co
                a=(D>D[-1]-365.25*1.5)
                signs=[]
                for mask in [a,~a]:
                    cut=X[mask];dd=dm[mask];signs.append(2*xf@(cut.T@dd)/max(1,len(dd)))
                agree=.5+.5*np.tanh(signs[0]*signs[1]/(.025 if name=='risk' else .013)**2)
                out[k+name]=yhat*(.35+.65*agree)
                if name=='jumps':
                    # Accumulated moves split by high and low event propensity
                    cutoff=np.maximum(0,np.quantile(xhat,.65,axis=0));filter_=1/(1+np.exp(np.clip(-(xhat-cutoff)/.03,-8,8)))
                    j=np.sign(z)*np.maximum(0,abs(z)-1.4)
                    wrecent=.5**(np.arange(n-1,-1,-1)/38);wrecent/=np.sqrt(sum(wrecent**2))
                    out[k+'event']=wrecent@(filter_*j)
                    out[k+'shock']=wrecent@((1-filter_)*j)
        return out
def run():
    from features import History
    import pandas as pd
    p=pd.read_csv('/task/prices.csv',index_col=0).ffill();hist=History(p);phase=Phase(hist,p.index);z=np.load('/tmp/data.npz');ts=z['ts'];S=[]
    for t in ts:S.append(phase.calc(t))
    np.savez('/tmp/events.npz',**{k:np.stack([s[k] for s in S]) for k in S[0]})
if __name__=='__main__':run()
