import argparse,time
import numpy as np
from scipy.ndimage import median_filter,gaussian_filter1d
from scipy.linalg import solve
from data import Data,Score

def analog_predict(d,cut,detail=False):
    H=d.h; n=int(d.bounds[9])
    y=(d.mat[:n]@d.y[:,:cut]).astype(np.float64)
    leng=cut+H
    wd=d.wday[:leng]
    seq=np.arange(leng)
    cal=d.cal.iloc[:leng]
    cday=cal.date.dt.day.values
    dy=cal.date.dt.dayofyear.values
    share=np.eye(d.snap.shape[0])[d.codes[:,-1]]
    shr=d.mat[:n]@(share*d.y[:,max(0,cut-126):cut].sum(1,keepdims=True))
    shr/=np.maximum(shr.sum(1,keepdims=True),1)
    snaps=shr@d.snap[:,:leng]
    w=np.eye(7)[wd][:,:6]
    p=np.stack([cday<3,cday<6,cday<11,cday>=24,cday>=28,(cday>=14)&(cday<=17),np.sin(2*np.pi*(cday-1)/31),np.cos(2*np.pi*(cday-1)/31)],axis=1)
    rr=[.0001]+[.8]*6+[11]*p.shape[1]
    xx=[np.ones((leng,1)),w,p]
    # Calendar-only decomposition leaves annual demand changes to the analogy step.
    # Interactions with season allow weekly and SNAP patterns to drift smoothly.
    for s0 in [np.sin(2*np.pi*dy/365.25),np.cos(2*np.pi*dy/365.25)]:
        xx.append(s0[:,None]*np.hstack([w-w.mean(0),p[:,:3]-p[:,:3].mean(0)]))
        rr.extend([21]*(w.shape[1]+3))
    es=d.event[:leng,:-4]; et=d.event[:leng,-4:]
    pen0=np.array([.45 if q in ['Christmas','Thanksgiving','Easter','MemorialDay','LaborDay','SuperBowl','IndependenceDay','NewYear'] else 1.6 for q in d.event_keys[:-4]])
    for j in range(-6,7):
        raw=seq+j
        ix=np.clip(raw,0,leng-1)
        mask=((raw>=0)&(raw<leng))[:,None]
        xx.append(es[ix]*mask)
        rr.extend(pen0*(1+.65*abs(j)**1.25))
        if abs(j)<4:
            xx.append(et[ix]*mask);rr.extend([10]*et.shape[1])
    X0=np.concatenate(xx,axis=-1)
    # Decompose around a local trend; these symmetric smoothers remain confined to history.
    sig=16
    ss=gaussian_filter1d(median_filter(y,size=(1,7)),sig,axis=1,mode='nearest')
    eps=np.maximum(.02,np.mean(y[:,-330:],axis=1)*.03)
    ss=np.maximum(ss,eps[:,None])
    target=np.clip(y/ss,0,3.5)
    w0=np.exp2((seq[:cut]-cut)/590)
    factor=np.zeros((n,leng),np.float64)
    for i in range(n):
        sn=snaps[i]
        sd=np.stack([sn[np.clip(seq+j,0,leng-1)] for j in [-3,-2,-1,0,1,2,3]],axis=1)
        values=np.hstack([X0,sd,sn[:,None]*w,sn[:,None]*p])
        reg=np.array(rr+[5]*7+[8]*6+[15]*p.shape[-1])
        wt=w0*np.minimum((ss[i]/(5*eps[i]))**.7,1)
        a=values[:cut]
        A=a.T*wt
        b=solve(A@a+np.diag(reg),A@target[i],assume_a='pos',check_finite=False)
        factor[i]=(values@b).clip(.015,3.)
    chrj=d.event_keys.index('Christmas') if 'Christmas' in d.event_keys else -1
    if chrj>=0:
        mask=es[:,chrj]>0
        factor[:,mask]=np.minimum(.018,factor[:,mask])
    z=y/np.maximum(factor[:,:cut],.19)
    if chrj>=0:
        ix=np.flatnonzero(es[:cut,chrj])
        z[:,ix]=.5*(z[:,np.maximum(ix-7,0)]+z[:,np.minimum(ix+7,cut-1)])
    # Fill isolated abnormally high values, not repeated demand changes.
    sz=gaussian_filter1d(median_filter(z,size=(1,5)),12,axis=1,mode='nearest')
    z=np.maximum(.35*sz,np.minimum(1.95*sz,z))
    # Correct a small local weekday drift using the most recent three months after removing broad demand level.
    sc=(z/(sz+.0005)).clip(.4,2.)
    for j in range(7):
        h0=wd[cut-98:cut]==j
        adj=np.clip(np.median(sc[:,cut-98:cut][:,h0],axis=1)-np.median(sc[:,cut-98:cut],axis=1),-.08,.08)
        factor[:,wd==j]*=1+.40*adj[:,None]
        z[:,wd[:cut]==j]/=1+.40*adj[:,None]
    # Historical smoothed analog profiles with a taper for maturity of assortment.
    out=[]
    refs=[364,728,1092,1456]
    n_a=sum(cut>=x+160 for x in refs)
    for k,(sg,half,inc) in enumerate([(8,27.,.90),(13,18.,.80),(5,36.,.96),(10,17.,1.)]):
        yy=gaussian_filter1d(z,sg,axis=1,mode='nearest')
        # Profile based on cumulative demand over days near the same weekday and date in each prior year.
        age=36 if k!=1 else 30
        dt=np.arange(1,age+1)
        ps=[];ww=[];hist=[]
        tw=np.exp2(-dt/half);tw/=tw.sum()
        for j,yr in enumerate(refs[:n_a]):
            hst=np.arange(-age,H)+cut-yr
            ys=yy[:,hst].copy()
            # Local annual growth is better calibrated relative to the prior observed analog weeks.
            base=ys[:,:age]@tw[::-1]
            if j==0:
                hist.append(ys/np.maximum(base[:,None],.02))
            lap=ys/np.maximum(base[:,None],.02)
            lap=np.clip(lap,.65,1.48)
            ps.append(lap)
            ww.append([1,.78,.57,.31][j])
        av=np.average(ps,axis=0,weights=ww)
        # Inflate novelty trend gently in the presence of a sustained shift in the latest local residuals.
        mod=(1+inc*(av-1))
        past_index=cut-np.arange(age,0,-1)
        anch=((z[:,past_index]/np.maximum(mod[:,:age],.2))*tw[::-1]).sum(1)
        if k in [1,3]:
            frac=(1+.36*(mod[:,-H:]-1))
            anc2=(z[:,cut-14:cut]/mod[:,age-14:age]).mean(1)
            anch=.72*anch+.28*anc2
        # Carry forward a damped recent de-seasonalized difference.
        rb=z[:,past_index]/np.maximum(mod[:,:age],.2)
        growth=np.clip((rb[:,-10:].mean(1)-rb[:,-30:-10].mean(1))/np.maximum(anch,.01),-.18,.18)
        val=anch[:,None]*mod[:,age:]*(1+np.clip(growth[:,None]*[.10,.15,.00,.24][k],-.05,.05))
        out.append((val*factor[:,cut:cut+H]).astype(np.float32))
    return out

if __name__=='__main__':
    a=argparse.ArgumentParser()
    a.add_argument('--lags',nargs='*',type=int,default=[28,56,84,112,364,392,336,700,728,196,168,140,0])
    a=a.parse_args()
    d=Data('/task',True)
    for lag in a.lags:
        c=d.t-lag
        preds=analog_predict(d,c)
        for i,p in enumerate(preds):np.save(f'/tmp/an{i}_{c}.npy',p)
        if lag:
            sc=Score(d,c)
            vals=[float((np.sqrt(((p-sc.actual[:len(p)])**2).mean(1))*sc.coeff[:len(p)]).sum()) for p in preds]
            print(c,vals,flush=True)
