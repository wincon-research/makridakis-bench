import os
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
import numpy as np
from stat_core import logscale, seasonal, localfit, slope, hubavg, fill
from harness import group

GROUPS=['automotive','pharma-sales','pharma-rx','controls','paper-us','paper-eu','macroeconomic']
MAXH=20
TINY=1e-6

def get_features(y,r):
    h,s=r['horizon'],r['s']
    z,inv,pos=logscale(y)
    if not pos or len(z)<6 or h>MAXH or s>16:return None
    n=len(z)
    se,x,qual=seasonal(z,s,8,2.5,2)
    pb,(_,_,db,v,sig,eb)=localfit(z,s,h,'blend',se,bias=.85)
    pf,(_,_,_,_,_,ef)=localfit(z,s,h,'flat',se,bias=.95)
    pr,(_,_,dr,_,_,er)=localfit(z,s,h,'rw',se,bias=.95)
    pl,(_,_,dl,_,_,el)=localfit(z,s,h,'slow',se,bias=.95)
    ps=pb-.9*v
    qr,(_,_,dq,_,_,eq)=localfit(z,s,h,'quarter',se,bias=.95)
    k=min(n,max(2,round(.45*s)))
    p0=hubavg(z[-k:],np.ones(k))
    pf=.7*pf+.3*pr if s==12 else .5*pr+.5*pf
    ar=[]
    for w in [.25,.5,.75,1,1.5,2,3,5,8]:
        k=min(n,max(2,round(s*w))); a=x[-k:]-ef
        ar.extend([np.mean(a),slope(a)*s,np.std(a),np.median(a),np.quantile(a,.2),np.quantile(a,.8)])
    for z2 in [np.diff(x),x[s:]-x[:-s]]:
        for w in [.5,1,2,4,8]:
            k=min(len(z2),max(2,round(s*w)))
            a=z2[-k:]
            ar.extend([np.median(a),np.std(a),np.mean(a)] if k else [0.,.15,0.])
    for k in [1,2,3,4,6,8,12,18,24,36]:
        ar.extend([z[-k]-ef,x[-k]-ef] if n>=k else [0.,0.])
    ar.extend([np.log(n/s),s/12,qual,np.std(se),v,sig,db*s,dl*s,dr*s,dq*s,eb-ef,er-ef,el-ef,eq-ef,p0-ef])
    ar.extend([float(group(r)==g) for g in GROUPS])
    ar=np.array(ar,dtype='float32')
    anchor=np.exp(pf)
    phase=np.arange(h)%s
    p_snaive=np.resize(z[-s:] if n>=s else np.repeat(z[-1],s),h)
    p_2ago=np.resize(z[-2*s:-s] if n>=2*s else np.repeat(x.mean(),s),h)
    p_3ago=np.resize(z[-3*s:-2*s] if n>=3*s else np.repeat(x.mean(),s),h)
    horizon=(np.arange(h)+1.)/s
    endphase=(np.arange(h)+n-len(r['y'])-h)%s/s*2*np.pi
    info=np.array([pb-pf,pr-pf,pl-pf,ps-pf,qr-pf,p0-pf,p_snaive-pf,p_2ago-pf,p_3ago-pf,se[phase],horizon,np.sin(endphase),np.cos(endphase),np.abs(p_snaive-p_2ago),p_snaive-p_2ago,p_2ago-p_3ago]).T
    info=np.array(info,dtype='float32')
    return ar,info,anchor.astype('float32')

def build(rs,include_final=True):
    A=[]; D=[]; B=[]; Y=[]; I=[]; Age=[]
    for i,r in enumerate(rs):
        y=r['y']; s=r['s']; h=r['horizon']
        for n in range(max(8,s+3),len(y)+int(include_final)):
            v=get_features(y[:n],r)
            if v is None:continue
            a,d,b=v
            p=np.full(MAXH,np.nan,dtype='float32')
            p[:h]=b
            t=np.full(MAXH,np.nan,dtype='float32')
            t[:min(len(y)-n,h)] = y[n:n+h]
            dd=np.zeros((MAXH,d.shape[1]),dtype='float32')
            dd[:h]=d
            A.append(a); D.append(dd); B.append(p); Y.append(t); I.append(i); Age.append(len(y)-n)
    return [np.array(v) for v in (A,D,B,Y,I,Age)]

def get_train(rs,data,m,groups=False):
    A,D,B,Y,I,Age=data
    cutoff=np.array([m if r['s']==12 else m//3 for r in rs])
    future=Age[:,None]-cutoff[I,None]-np.arange(MAXH)[None,:]-1
    valid=(future>=0)&np.isfinite(Y)&(Y>0)&np.isfinite(B)
    rat=np.where(valid, Y/B, 1.).astype('float32')
    per=np.array([len(r['y'])/80 for r in rs])
    half=np.array([32 if r['s']==12 else 16 for r in rs])
    w=(.35+.65*np.exp2(-np.maximum(future,0)/half[I,None]))/np.sqrt(np.maximum(.5,per[I,None]))
    w=(w*valid/np.clip(rat,.3,3)).astype('float32')
    return rat,w

def test_indices(rs,data,m,include_short=False):
    A,D,B,Y,I,Age=data
    age=np.array([m if r['s']==12 else m//3 for r in rs])
    sel=Age==age[I]
    if not include_short:
        sel&=np.array([len(r['y'])>=max(7,r['s']+7)+age[i] for i,r in enumerate(rs)])[I]
    return np.flatnonzero(sel)

if __name__=='__main__':
    from harness import load
    _,rs=load()
    data=build(rs)
    print([x.shape for x in data])
    np.savez_compressed('features_tmp.npz',*data)
