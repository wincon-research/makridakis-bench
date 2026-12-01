import json,sys,os
from pathlib import Path
import numpy as np
from core import H,FN,CN,candidates,BASES
from base import baseline

def read(d='/task'):
    return [json.loads(l) for l in (Path(d)/'train.jsonl').open() if l.strip()]

def norm(y, scale, positive):
    return np.log(np.maximum(y/scale,1e-12)) if positive else np.arcsinh(y/scale)

def positive_inverse(p,scale,pos):
    return np.where(pos,np.exp(np.clip(p,-20,20)),np.sinh(np.clip(p,-20,20)))*scale

def generate(R, all_cuts=False, dense=False):
    meta=[]; F=[]; A=[]; S=[]; G=[]; Y=[]; B=[]
    for i,r in enumerate(R):
        y=np.asarray(r['y'],dtype='d'); n=len(y); h=int(r['horizon']); m=min(12,max(1,int(r.get('season_length',1))))
        f=FN.get(r.get('frequency'),min(2,int(m>1)+int(m>4))); c=CN.get(r.get('category'),8)
        cuts=[n]
        if all_cuts:
            stride=1 if dense else (1,2,3)[f]
            guards={n-h,n-2*h,n-h//2,n-int(h*1.5),n-int(h*2.5),n-int(h*.75),n-int(h*1.25),n-int(h*1.75),n-int(h*3)}
            offs=i%stride
            cuts=sorted({*range(n-1-offs,2,-stride), *(k for k in guards if 2<=k<n)})
        for k in cuts:
            sc,pos,ff,aa,ss,gg=candidates(y[:k],h,m,f,c)
            label=np.full(H,np.nan,dtype=np.float32)
            hh=min(n-k,h,H)
            if hh:label[:hh]=norm(y[k:k+hh],sc,pos)
            meta.append([i,k,n,h,m,f,c,pos,sc]); F.append(ff); A.append(aa); S.append(ss); G.append(gg); Y.append(label)
            B.append(np.pad(norm(baseline(y[:k],h,m),sc,pos),(0,H-h)))
    return {k:np.array(v,dtype=np.float64 if k=='meta' else np.float32) for k,v in zip(('meta','F','A','S','G','Y','B'),(meta,F,A,S,G,Y,B))}

def unpack(d):
    i,k,n,h,m,f,c,pos,sc=d['meta'].T
    return [i.astype(int),k.astype(int),n.astype(int),h.astype(int),m.astype(int),f.astype(int),c.astype(int),pos,sc]

def split(d,fold, minvl=2):
    i,k,n,h,m,f,c,pos,sc=unpack(d)
    Y=d['Y']
    since=(h*float(fold)).astype(int)
    cut=n-since
    val=(k==cut)&(k>=minvl) if fold else np.zeros(len(k),bool)
    hval=(~np.isnan(Y)) & val[:,None]
    fit=(k<cut)&(k>=3)
    hfit=(np.arange(1,H+1)[None,:]<=np.minimum(cut-k,h)[:,None])&fit[:,None]&~np.isnan(Y)
    return hfit,hval

def metrics(p,y,valid,f, name='',raw=False):
    e=np.full_like(y,np.nan)
    e[valid]=abs(np.expm1(np.clip((p-y)[valid],-18,12)))
    byf=[]
    for q in (0,1,2):
        es=e[(f==q) & valid.any(1)]
        nv=np.sum(np.isfinite(es)); byf.append([100*np.nansum(es)/max(nv,1),100*np.nansum(np.minimum(es,1.))/max(nv,1)])
    ae=e[valid]
    r=np.array([np.mean(ae),np.minimum(ae,1.).mean(),np.median(ae)])*100
    if not raw:print(f'{name:20s} {r[0]:8.3f} {r[1]:7.3f} {r[2]:7.3f}  freq '+ ' '.join(f'{u[0]:.3f}/{u[1]:.3f}' for u in byf),flush=True)
    return r,byf

def row_weights(d,fit):
    _,k,n,h,m,f,c,_,_=unpack(d)
    # Origins with longer histories have complementary but more abundant windows.
    # Give near-boundary and shorter histories homogeneous importance.
    cuts=np.max(np.where(fit,np.arange(1,H+1),0),axis=1)+k
    valid=fit.any(1)
    maxcut=np.zeros(int(d['meta'][:,0].max())+1)
    np.maximum.at(maxcut,d['meta'][:,0].astype(int)[valid],cuts[valid])
    t=maxcut[d['meta'][:,0].astype(int)]-k
    return (.2+.8*np.exp(-np.maximum(0,t-h)/np.maximum(1,1.5*h)))*np.clip(3*h/np.maximum(3*h,maxcut[d['meta'][:,0].astype(int)]),.4,1.)*np.take([1.,1.1,.95],f)

if __name__=='__main__':
    d=generate(read(),True)
    np.savez('/tmp/research/data.npz',**d)
    i,k,n,h,m,f,c,pos,sc=unpack(d)
    for fold in [2.,1.5,1.0,.75,.5]:
        tr,va=split(d,fold)
        print(f'FOLD {fold}: {tr.sum()} train {va.sum()} val')
        metrics(d['B'],d['Y'],va,f,'early baseline')
        for j,b in enumerate(BASES):metrics(d['S'][:,:,j],d['Y'],va,f,b)
