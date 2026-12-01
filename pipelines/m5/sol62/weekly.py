import argparse
import numpy as np
from scipy.linalg import solve
from data import Data,Score
from aggregate import AggFeatures

class WeekFeatures:
    def __init__(self,d,upto,share_cut=None):
        self.d=d;self.ff=AggFeatures(d,upto,share_cut=share_cut)
        self.Y=self.ff.y;self.aa=self.ff.cs
        self.n=self.ff.n;self.idx=np.arange(self.n)[:,None]
        self.E=d.event
        dt=d.cal.date.dt
        self.yd=dt.dayofyear.values
        self.dm=dt.day.values
        self.cc=np.roll(self.E,1,axis=0)
    def get(self,t,q,small=False):
        t=np.array(t,dtype=int).reshape(1,-1)
        q=np.array(q,dtype=int).reshape(1,-1)
        r=np.arange(self.n)[:,None];sh=(self.n,q.size)
        def avg(w,end=t,i=r):
            end=np.maximum(w,end)
            return (self.aa[i,end]-self.aa[i,end-w])/w
        b=.38*avg(28)+.32*avg(56)+.17*avg(14)+.13*avg(91)
        b=np.maximum(b,.10)
        def rat(x,s=b):
            return np.clip((x+.08)/(s+.08),.30,2.85)
        v=[];pen=[]
        def push(x,a=14):
            v.append(np.broadcast_to(x,sh));pen.append(a)
        push(np.ones(sh),.003)
        for j in [0,1,2,3,5,7]:
            push(rat(avg(7,t-7*j))-1,[8,8,10,14,18,20][[0,1,2,3,5,7].index(j)])
        for k in [7,14,21,28,56,91,182]:
            push(rat(avg(k))-1,12)
        dh=(q-t)/21.
        push(dh,.13)
        push((rat(avg(7))-1)*dh,16)
        for j in [364,728,1092,1456]:
            z=t-j
            pre=.38*avg(28,z)+.32*avg(56,z)+.17*avg(14,z)+.13*avg(91,z)
            for k,off in [(7,7),(21,14),(42,21)]:
                y=avg(k,q-j+off)
                push(np.where(q-j-k>=70,rat(y,pre)-1,0),15+3*j/364)
            push(np.where(t-j>=91,rat(avg(14,z),pre)-1,0),20)
        sn=self.ff.sna
        idx=np.clip(q[:,None,:]+np.arange(7)[:,None],0,len(self.yd)-1)
        vv=sn[r[:,None,:],idx]
        ss=vv.mean(1)
        ws=sn[r[:,None,:],t[:,None,:]-np.arange(1,29)[:,None]].mean(1)
        push(ss-ws,9.)
        push(ss,9.)
        push((vv[:,:2].mean(1)-vv[:,2:5].mean(1)),13.)
        push((vv[:,-2:].mean(1)-vv[:,2:5].mean(1)),13.)
        di=self.dm[idx]
        for j in [3,7,12,16,26,29]:
            c0=(di<=j).mean(1)
            push(c0,13)
        # Event presence and partial coverage of days before and after it.
        for j in [-4,-2,0,2,4]:
            zx=self.E[np.clip(idx+j,0,len(self.yd)-1)].sum(1)
            for k in range(zx.shape[-1]):
                v.append(np.broadcast_to(zx[...,k],sh))
                pen.append(10. if k>=zx.shape[-1]-4 else (2.+.75*abs(j)))
        for j in range(1,5):
            theta=2*np.pi*self.yd[np.minimum(len(self.yd)-1,q+3)]*j/365.25
            push(np.cos(theta),22);push(np.sin(theta),22)
        if not small:
            for k,ix in enumerate(self.ff.parent):
                ii=np.maximum(ix[r],0)
                p28=avg(28,i=ii)
                for j in [7,14,56,91]:
                    push(np.where(ix[r]>=0,rat(avg(j,i=ii),p28)-1,0),20)
        return np.stack(v,axis=-1).astype(np.float32),b.astype(np.float32),np.array(pen,dtype=np.float64)

def ridge(d,cut,c=None,context=None):
    if c is None:c=cut
    w=WeekFeatures(d,max(c,cut),share_cut=cut) if context is None else context
    n=w.n
    total=np.empty((n,4),np.float32)
    q0=np.arange(max(650,cut-1260),cut-6)
    hc=[0,7,14,21]
    for j,off in enumerate(hc):
        qt=q0[off:];tt=qt-off
        X,B,R=w.get(tt,qt,small=True)
        F,Bv,_=w.get([c],[c+off],small=True)
        yoy=np.diff(w.aa[:,qt[0]:qt[-1]+8],n=1,axis=1)
        y=(w.aa[:,qt+7]-w.aa[:,qt])/7.
        wt=np.exp2((qt-cut)/560)
        # modest seasonal attention but preserve learning across the entire calendar.
        md0=w.yd[c+off+3]; dist=np.abs(w.yd[qt+3]-md0);dist=np.minimum(dist,366-dist)
        wt*=.48+.52*np.exp(-.5*(dist/71.)**2)
        reg=(1+j*.10)*np.diag(R)
        for i in range(n):
            m=X[i].T*wt
            t=np.clip(y[i]/np.maximum(.1,B[i]),.2,2.4)-1
            coef=solve(m@X[i]+reg,m@t,assume_a='pos',check_finite=False)
            total[i,j]=Bv[i,0]*(1+F[i,0]@coef)
    return total.clip(.001)

def fit_gbm(d,cut,valid,stem='weekg',rounds=350):
    import lightgbm as lgb
    ctx=WeekFeatures(d,max([cut]+valid),share_cut=cut)
    n=ctx.n
    t=np.arange(max(650,cut-1050),cut-27,2)
    X=[];Y=[];W=[]
    sizes=ctx.ff.node[:,0,None]
    for off in [0,7,14,21]:
        q=t+off
        v,b,p=ctx.get(t,q)
        iq=np.broadcast_to(np.arange(n)[:,None,None],(n,len(t),1))
        node=np.broadcast_to(ctx.ff.node[:,None,:],(n,len(t),ctx.ff.node.shape[-1]))
        v=np.concatenate([iq,node,v],axis=-1).astype(np.float32)
        rhs=(ctx.aa[:,q+7]-ctx.aa[:,q])/7.
        wx=np.exp2((t-cut)/510)*(.72+.28/(1+(sizes/3)**2))
        X.append(v.reshape(-1,v.shape[-1]));Y.append(np.clip(rhs/b,0.,2.85).ravel());W.append(wx.ravel())
    x,y,w=np.concatenate(X),np.concatenate(Y),np.concatenate(W)
    del X,Y,W
    cols=list(range(1+ctx.ff.node.shape[-1]))
    m=lgb.train(dict(objective='regression_l2',num_leaves=47,max_bin=95,num_threads=3,min_data_in_leaf=145,
                     cat_smooth=28,cat_l2=16,lambda_l2=5,force_col_wise=True,learning_rate=.035,feature_fraction=.81,
                     bagging_freq=1,bagging_fraction=.85,verbosity=-1),
                lgb.Dataset(x,label=y,weight=w,categorical_feature=cols),num_boost_round=rounds)
    if cut==d.t:m.save_model(f'/work/{stem}.txt')
    for c in valid:
        p=g_predict(ctx,m,c)
        np.save(f'/tmp/{stem}_{c}.npy',p)

def g_predict(ctx,m,c):
    t=np.full((4,),c);q=c+np.arange(4)*7
    n=ctx.n
    v,b,p=ctx.get(t,q)
    iq=np.broadcast_to(np.arange(n)[:,None,None],(n,4,1))
    node=np.broadcast_to(ctx.ff.node[:,None,:],(n,4,ctx.ff.node.shape[-1]))
    x=np.concatenate([iq,node,v],axis=-1).astype(np.float32)
    out=(m.predict(x.reshape(-1,x.shape[-1]),num_threads=2).reshape(n,4)*b)
    return out.clip(.001).astype(np.float32)

def apply_week(top,weekly,alpha=.35):
    b=top.reshape(-1,4,7)
    by=b.mean(2)
    f=(1-alpha)+alpha*np.clip(weekly/np.maximum(by,.01),.73,1.35)
    return (b*f[:,:,None]).reshape(top.shape)

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--lags',nargs='*',type=int,default=[28,56,84,112,364,392,336,700,728,196,168,140,0])
    ap.add_argument('--gbm',action='store_true');ap.add_argument('--fitlag',type=int,default=84);ap.add_argument('--stem',default='weekg')
    aa=ap.parse_args()
    d=Data('/task',True)
    if aa.gbm:
        fit_gbm(d,d.t-aa.fitlag,[d.t-x for x in aa.lags],aa.stem)
    else:
        for lag in aa.lags:
            c=d.t-lag
            y=ridge(d,c)
            np.save(f'/tmp/weekr_{c}.npy',y)
            print(c,'ridge',flush=True)
