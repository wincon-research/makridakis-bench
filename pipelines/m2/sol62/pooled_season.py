"""Estimate shared seasonal shape without imposing equal trends or levels."""
import numpy as np
from harness import group
from adv import decomp, robust_line, wtmedian
from stat_core import hubavg

def shape_params(r):
    s=r['s']; n=len(r['y'])
    if n<1.7*s or np.any(r['y']<=0) or not np.isfinite(r['y']).all():return None
    z=np.log(r['y'])
    ss,x,sm,rel,amp,sc=decomp(z,s,1.9,7)
    u=(np.arange(s)-.5*(s-1))/s
    nt=min(n//s,5)
    blocks=z[-nt*s:].reshape(-1,s)
    periods=x[-nt*s:].reshape(-1,s)
    growth=periods[1:]-periods[:-1] if nt>=2 else x[s:]-x[:-s]
    if len(growth):
        m=np.median(growth[-3:],axis=1) if growth.ndim>1 else growth
        dl=hubavg(m.ravel(),np.ones(m.size))
    else:dl=0.
    trend=np.clip(dl,-.75,.85)
    sep=blocks-trend*u
    sep=sep-np.mean(sep,axis=-1,keepdims=True)
    if len(sep)>1:
        comp=np.corrcoef(sep)[-1,:-1]
        conf=float(np.maximum(0,np.nanmean(comp))) if np.isfinite(comp).any() else 0.
    else:conf=.17
    w=np.exp2(np.arange(-nt+1,1)/1.22)
    recent=(sep*w[:,None]).sum(axis=0)/w.sum()
    output={'s0':ss,'recent':recent,'conf':conf,'z':z,'sc':sc,'amp':amp,'rel':rel,'trend':trend}
    return output

def shape_pool(rs,ps,alpha=.4,scheme='all'):
    records=[shape_params(r) if i in ps else None for i,r in enumerate(rs)]
    P={}
    for i,r in enumerate(rs):
        if i not in ps:continue
        P[i]=p=np.asarray(ps[i])
        f=records[i]
        s=r['s'];h=r['horizon'];g=group(r)
        if s<8 or h<s or f is None or f['sc']>.33 or not np.all(p>0):continue
        if scheme=='sales' and g!='pharma-sales':continue
        if g not in ['pharma-sales','paper-eu','automotive','controls']:continue
        tmpl=[];ww=[]
        z0=f['z']
        for j,r1 in enumerate(rs):
            k=records[j]
            if i==j or k is None or group(r1)!=g or r1['s']!=s or r1['horizon']!=h:continue
            ys=k['z'];ln=min(len(z0),len(ys),4*s)
            if ln<max(s+2,15):continue
            xa=np.diff(z0[-ln:]);xb=np.diff(ys[-ln:])
            xa=np.clip(xa,-2.0,2.0);xb=np.clip(xb,-2.0,2.0)
            c=np.corrcoef(xa,xb)[0,1]
            d=np.corrcoef(f['recent'],k['recent'])[0,1]
            if not np.isfinite(c) or not np.isfinite(d):continue
            v=.65*c+.35*d
            if v>.42:
                # Weight similar, less-sporadic series while allowing for
                # a bounded difference in seasonal amplitude.
                scale=np.clip(np.std(f['recent'])/(np.std(k['recent'])+.015),.55,1.55)
                tmpl.append(scale*k['recent'])
                ww.append((v-.40)**2*(.3+.7*np.clip(k['rel'],0,1)))
        prof=.73*f['recent']+.27*f['s0']
        wsp=np.clip(.42+(.71-f['conf'])*.48,0,.73)
        if tmpl:
            avg=np.average(tmpl,axis=0,weights=ww)
            prof=(1-wsp)*prof+avg*wsp
        conf=.60*np.clip(f['conf'],.15,.98)+.40*f['rel']
        w0=alpha*(.40+.60*conf)
        if g not in ['pharma-sales','paper-eu']:w0*=.7
        if len(tmpl)<1:w0*=.78
        lt=np.log(p)
        nx=min(s,h-s)
        u=(np.arange(s)-(s-1)*.5)/s
        fsupp=.73*np.median(lt[s:s+nx]-lt[:nx])+.27*f['trend'] if nx>0 else f['trend']
        old=lt[:s]-fsupp*u;old-=old.mean()
        diff=np.clip(prof-old,-.40,.40)
        diff-=diff.mean()
        P[i]=p*np.exp(w0*diff[np.arange(h)%s])
    return P
