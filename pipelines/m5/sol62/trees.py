import argparse,time
from pathlib import Path
import numpy as np
from data import Data

class Features:
    def __init__(self,d,upto):
        self.d=d; self.y=d.y
        self.s=np.pad(np.cumsum(d.y[:,:upto],axis=1,dtype=np.float32),((0,0),(1,0)))
        self.sz=np.pad(np.cumsum(d.y[:,:upto]>0,axis=1,dtype=np.int16),((0,0),(1,0)))
        # Hierarchical histories for local level and demand shifts.
        self.parents=[]
        for lev in [2,7,8,9,10]:
            lo,hi=d.bounds[lev:lev+2]
            a=d.mat[lo:hi]@d.y[:,:upto]
            p=np.pad(np.cumsum(a,axis=1,dtype=np.float32),((0,0),(1,0)))
            self.parents.append((d.group[lev],p))
        self.age=(d.wprice>0).argmax(1)
        self.prmax=np.maximum.accumulate(d.wprice,axis=1)
        self.ev=np.argmax(d.event,axis=1)+1
        self.ev[d.event.sum(1)==0]=0
        self.et=np.argmax(d.event[:,-4:],axis=1)+1
        self.et[d.event[:,-4:].sum(1)==0]=0
        self.evmap={k:i+1 for i,k in enumerate(d.event_keys)}
        self.ismoving=set(self.evmap[k] for k in ['Easter','Thanksgiving','SuperBowl','MemorialDay','LaborDay',"Mother's day","Father's day"] if k in self.evmap)
        z=np.flatnonzero(d.event[:,:-4].sum(1)>0)
        dist=np.arange(len(d.cal))[:,None]-z[None,:]
        near=z[np.argmin(np.abs(dist)+np.where(dist<0,0,.1),axis=1)]
        self.near_ev=self.ev[near];self.near_dist=np.clip(np.arange(len(d.cal))-near,-10,10)
        self.dom=d.cal.date.dt.day.values
        self.month=d.cal.date.dt.month.values
        self.yd=d.cal.date.dt.dayofyear.values
        self.names=[];self.cat=[]
    def get(self,t,q,sub=None):
        d=self.d
        i=np.arange(d.n) if sub is None else sub
        q=np.broadcast_to(q,i.shape)
        fw=d.week[q];ow=d.week[t-1]
        ff=[];names=[];cats=[]
        def add(n,x,cat=False):
            ff.append(np.broadcast_to(x,i.shape));names.append(n)
            if cat:cats.append(n)
        def win(k,j=t,p=self.s,ii=i):
            return (p[ii,j]-p[ii,j-k])/k
        def frac(a,b):
            return (a+.2)/(b+.2)
        for j,k in enumerate(['item','dept','cat','store','state']):
            add(k,d.codes[i,j],True)
        add('dow',d.wday[q],True); add('dom',self.dom[q]); add('month',self.month[q],True)
        add('yrsin',np.sin(2*np.pi*self.yd[q]/365));add('yrcos',np.cos(2*np.pi*self.yd[q]/365))
        add('h',q-t)
        add('snap',d.snap[d.codes[i,4],q])
        add('snap1',d.snap[d.codes[i,4],q-1]);add('snap_1',d.snap[d.codes[i,4],q+1 if q.max()+1<len(d.cal) else np.minimum(q+1,len(d.cal)-1)])
        for shift in [-2,-1,0,1,2,3]:
            rr=q+shift
            dt=np.clip(rr,0,len(d.cal)-1)
            bm=(rr>=0)&(rr<len(d.cal))
            add(f'e{shift}',self.ev[dt]*bm,True)
            if shift in [-1,0,1]:add(f'et{shift}',self.et[dt]*bm,True)
        add('near_event',np.where(np.abs(self.near_dist[q])<=7,self.near_ev[q],0),True)
        add('near_event_dist',self.near_dist[q])
        pp=d.wprice[i,fw]; po=d.wprice[i,ow]; pm=self.prmax[i,ow]
        add('price',pp);add('pr_ratio',pp/np.maximum(po,.01));add('pr_max',pp/np.maximum(pm,.01))
        add('price_prevweek',pp/np.maximum(d.wprice[i,np.maximum(0,fw-1)],.01))
        add('price_nextweek',pp/np.maximum(d.wprice[i,np.minimum(d.wprice.shape[1]-1,fw+1)],.01))
        add('age',np.clip(fw-self.age[i],-1,250))
        add('recentavail',sum(d.wprice[i,ow-j]>0 for j in range(8)))
        for k in [1,3,7,14,28,56,91,182,364]:
            add(f'm{k}',win(k))
        for k in [7,28,91]:
            add(f'z{k}',win(k,p=self.sz))
        for a,b in [(7,28),(14,56),(28,91),(56,182),(91,364)]:
            add(f'r{a}_{b}',frac(win(a),win(b)))
        for k in [7,28]:
            add(f'p{k}',win(k,t-k))
        dt=q-((q-t)//7+1)*7
        for k in [0,7,14,21]:
            add(f'lag{k}',self.y[i,dt-k])
        for k in [4,8,13,26]:
            wd=sum(self.y[i,dt-j*7] for j in range(k))/k
            add(f'wd{k}',wd)
            if k in [8,13]: add(f'wdr{k}',frac(wd,win(k*7)))
        for yr in [364,728]:
            if q.min()-yr-28>=0:
                qa=q-yr
                add(f'yweek{yr}',win(7,qa+4));add(f'yratio{yr}',frac(win(21,qa+11),win(56,qa)))
                add(f'ywday{yr}',sum(self.y[i,qa+shift] for shift in [-7,0,7])/3)
            else:
                for k in ['yweek','yratio','ywday']:add(f'{k}{yr}',np.nan)
        for j,(idx,p) in enumerate(self.parents):
            gi=idx[i]
            x=win(28,p=p,ii=gi)
            add(f'g{j}m28',x)
            add(f'g{j}r7',frac(win(7,p=p,ii=gi),x))
            add(f'g{j}r91',frac(x,win(91,p=p,ii=gi)))
            add(f'g{j}season',frac(win(21,q-364+11,p,gi),win(56,q-364,p,gi)))
            dw=sum((p[gi,dt-l*7+1]-p[gi,dt-l*7]) for l in range(8))/8
            add(f'g{j}wd',frac(dw,win(56,p=p,ii=gi)))
        self.names=names;self.cat=cats
        return np.asarray(ff,dtype=np.float32).T.copy(order='C'),np.power(.50+.6*win(28)+.4*win(91),.68).astype(np.float32)

def predict_group(ff,model,cut,ix,iters=None):
    n=len(ix); h=ff.d.h
    out=np.empty((n,h),np.float32)
    for q in range(cut,cut+h):
        x,scale=ff.get(cut,q,ix)
        p=model.predict(x,num_iteration=iters,num_threads=2)*scale
        out[:,q-cut]=p*(ff.d.wprice[ix,ff.d.week[q]]>0)
    return out

def predict_group_batched(ff,model,cut,ix,iters=None):
    # Compiled tree prediction on chunks of consecutive days, sharing parallel setup.
    h=ff.d.h;n=len(ix)
    out=np.zeros((n,h),np.float32)
    for low in range(0,h,7):
        hi=min(h,low+7)
        xs=[];scale=[]
        for j in range(low,hi):
            v,a=ff.get(cut,cut+j,ix)
            xs.append(v);scale.append(a)
        raw=model.predict(np.concatenate(xs,axis=0),num_iteration=iters,num_threads=4).reshape(hi-low,n)
        raw*=np.stack(scale)
        price=ff.d.wprice[ix[:,None],ff.d.week[cut+np.arange(low,hi)][None,:]]
        out[:,low:hi]=raw.T*(price>0)
    return out


def train(d,cut,valid,groups,stem,stride=6,rounds=430,lookback=850):
    import lightgbm as lgb
    rng=np.random.default_rng(13021)
    ff=Features(d,max([cut]+valid))
    total={c:np.zeros((d.n,d.h),np.float32) for c in valid}
    feats=len(ff.get(cut,cut)[0][0]); cats=ff.cat
    for g in groups:
        ix=np.flatnonzero(d.codes[:,2]==g)
        origins=np.arange(max(760,cut-lookback),cut-27,stride)
        N=len(origins)*len(ix)
        A=np.empty((N,feats),np.float32);Y=np.empty(N,np.float32);W=np.empty(N,np.float32)
        for j,t in enumerate(origins):
            q=t+rng.integers(0,28,len(ix))
            x,sc=ff.get(t,q,ix)
            sl=slice(j*len(ix),(j+1)*len(ix))
            A[sl]=x; Y[sl]=d.y[ix,q]/sc
            W[sl]=np.sqrt(sc)*np.power(.5,(cut-t)/520)
        ii=A[:,26]>-10000 # availability on known price is filtered below by column name
        ii=A[:,ff.names.index('price')]>0
        ds=lgb.Dataset(A[ii],label=Y[ii],weight=W[ii],feature_name=ff.names,categorical_feature=cats)
        del A,Y,W
        param=dict(objective='tweedie',tweedie_variance_power=1.20,learning_rate=.06,num_leaves=127,min_data_in_leaf=180,max_bin=127,
                   num_threads=6,verbosity=0,feature_fraction=.82,bagging_fraction=.92,bagging_freq=1,cat_smooth=30,
                   cat_l2=20,force_col_wise=True,seed=1234)
        print('start cat',g,N,time.time(),flush=True)
        model=lgb.train(param,ds,num_boost_round=rounds,callbacks=[lambda env:print('iters',env.iteration,flush=True) if (env.iteration+1)%100==0 else None])
        if cut==d.t:model.save_model(f'/work/{stem}{g}.txt')
        for c in valid:
            total[c][ix]=predict_group(ff,model,c,ix)
            np.save(f'/tmp/{stem}g{g}_{c}.npy',total[c][ix])
        print('done cat',g,time.time(),flush=True)
    for c in valid:
        if len(groups)==len(np.unique(d.codes[:,2])):np.save(f'/tmp/{stem}_{c}.npy',total[c])

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--lag',type=int,default=84)
    p.add_argument('--eval',type=int,nargs='+',default=[84,56,28])
    p.add_argument('--groups',type=int,nargs='+',default=[0,1,2])
    p.add_argument('--stem',default='tree')
    p.add_argument('--stride',type=int,default=6)
    p.add_argument('--rounds',type=int,default=430)
    p.add_argument('--lookback',type=int,default=850)
    a=p.parse_args()
    d=Data('/task',research=True)
    train(d,d.t-a.lag,[d.t-l for l in a.eval],a.groups,a.stem,a.stride,a.rounds,a.lookback)
