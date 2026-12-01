"""Compare related frequencies after temporal aggregation, detecting periodic copy phases when present."""
import numpy as np,os,torch
from numba import njit
from data import cached
from analogs import match
@njit(cache=True)
def phasecopy(y):
    # return an offset for a replicated four-observation pattern in seven timestamps. Require strong historical evidence.
    n=len(y);ep=max(.0008*np.abs(np.diff(y)).mean(),.00001);best=0.;ph=-1
    if n<21:return -1
    for k in range(7):
        hits=0;cnt=0
        for t in range(3,n):
            j=(t-k)%7;lag=2 if j==2 else (3 if j==4 or j==6 else 0)
            if lag:
                cnt+=1;hits+=abs(y[t]-y[t-lag])<ep
        sc=hits/max(1,cnt)
        if sc>best:best=sc;ph=k
    if best>.87 and np.mean(np.abs(np.diff(y))>ep)>.40:return ph
    return -1
def split(d,off):
 n=d['lens'];st=n.cumsum()-n;return [d['y'][k:k+l-off] for k,l in zip(st,n)]
def pack(ys,cat,h,s):
 return dict(y=np.concatenate(ys).astype('float32'),lens=np.array([len(y) for y in ys]),cats=np.array(cat).astype(int),h=h,s=s)
def compress(y,phase):
    i=(np.arange(len(y))-phase)%7
    return y[np.isin(i,[0,1,3,5])]
def latent_groups(d,off):
 ys=split(d,off);ii=np.array([j for j,y in enumerate(ys) if phasecopy(y)>=0]);ph=np.array([phasecopy(ys[i]) for i in ii])
 # map future steps onto indices in compressed latent stream, including copy phases referencing observed history
 out=[];lookup=[]
 for i,k in zip(ii,ph):
    z=ys[i];r=(np.arange(len(z)+d['h'])-k)%7
    ids=np.cumsum(np.isin(r,[0,1,3,5]))-1
    for t in range(3,len(ids)):
        if r[t] in (2,4,6):ids[t]=ids[t-(2 if r[t]==2 else 3)]
    short=compress(z,k);out.append(short);lookup.append(ids[len(z):]-len(short))
 return ii,out,np.asarray(lookup,dtype=int)
def xfrequency(data,g,validation=False,only=None):
    d=data[g];h,s=d['h'],d['s'];off=h if validation else 0
    ys=split(d,off)
    if only is not None:ys=[ys[i] for i in only]
    N=len(ys);cats=list(d['cats'] if only is None else d['cats'][only])
    if g=='YEARLY':sources=[('QUARTERLY',4),('MONTHLY',12)]
    elif g=='QUARTERLY':sources=[('MONTHLY',3)]
    elif g=='WEEKLY':sources=[('DAILY',5),('DAILY',7)]
    else:raise KeyError(g)
    for gg,factor in sources:
        if gg not in data:continue
        src=data[gg];srcys=split(src,src['h'] if validation else 0);a=[];cat=[]
        # all phases of end-of-period and rolling-average temporal aggregation.
        for z,c in zip(srcys,src['cats']):
            if len(z)<8*factor:continue
            if g=='QUARTERLY' and gg=='MONTHLY':
                phase=phasecopy(z)
                if phase>=0:a.append(compress(z,phase));cat.append(c)
            ma=(np.cumsum(np.r_[0.,z],dtype=np.float64)[factor:]-np.cumsum(np.r_[0.,z],dtype=np.float64)[:-factor])/factor
            for j in range(factor):
                vz=z[j::factor];av=ma[j::factor]
                if len(vz)>=8:a.append(vz);cat.append(c)
                if len(av)>=8:a.append(av);cat.append(c)
        ys.extend(a);cats.extend(cat)
    dp=pack(ys,cats,h,s)
    if len(ys)==N:return None
    return match(dp,0,g,query_count=N,bank_start=N,lengths={'YEARLY':[10,22],'QUARTERLY':[16,44],'WEEKLY':[28,80]}[g])
def xlat(data,validation=False):
 d=data['MONTHLY'];h=d['h'];off=h if validation else 0;ii,ys,lu=latent_groups(d,off);N=len(ii)
 if not N:return ii,np.zeros((0,h)),np.zeros((0,h)),np.zeros((0,5,h))
 q=data['QUARTERLY'];peers=split(q,q['h'] if validation else 0);allz=ys+peers
 dp=pack(allz,list(d['cats'][ii])+list(q['cats']),max(1,lu.max()+1),4)
 p,cf,dt=match(dp,0,'QUARTERLY',query_count=N,lengths=[12,26,48])
 pr=p[np.arange(N)[:,None],lu.clip(0)];conf=cf[np.arange(N)[:,None],lu.clip(0)]
 det=np.take_along_axis(dt,lu.clip(0)[:,None,:],axis=2)
 for j,z in enumerate(ys):
    m=lu[j]<0;pr[j,m]=z[lu[j,m]];conf[j,m]=0;det[j,:,m]=0
 return ii,pr,conf,det
def crossgate(cf,dt,g):
 thr={'YEARLY':.12,'QUARTERLY':.28,'WEEKLY':.38,'MONTHLY':.35}[g]
 return np.clip(1-(cf/thr)**2,0,1)/(1+.10*dt[:,2]**1.8)
if __name__=='__main__':
 from evalmodels import evaluate,get
 import sys,time
 torch.set_num_threads(1)
 data={g:cached(g) for g in ['YEARLY','QUARTERLY','MONTHLY','WEEKLY','DAILY']}
 for g in sys.argv[1:] or ['MONTHLY','QUARTERLY','YEARLY','WEEKLY']:
    t=time.time();d=data[g]
    if g=='MONTHLY':ii,p,c,dt=xlat(data,True)
    else:p,c,dt=xfrequency(data,g,True);ii=np.arange(len(p))
    base=np.load('/tmp/research/basepred_'+g+'.npy');new=base.copy();w=crossgate(c,dt,g);new[ii]+=w*(p-base[ii])
    np.savez('/tmp/research/'+g+'_cross.npz',idx=ii,pr=p,cf=c,det=dt)
    print(g,len(ii),'t',round(time.time()-t),'w',w.mean(),'cf',np.quantile(c,[0,.01,.1,.5]),'res',evaluate(get(g)[0],new,get(g)[1]),flush=True)
