import numpy as np
from scipy.ndimage import gaussian_filter1d,median_filter
from data import Data,Score
from combine import normalized_blend

def predict_shapes(d,cut):
    n=int(d.bounds[9]); h=d.h
    hist=max(0,cut-1500)+np.arange(min(1500,cut)); future=cut+np.arange(h)
    allh=np.r_[hist,future]
    y=(d.mat[:n]@d.y[:,hist]).astype(np.float32)
    end=d.cal.date.iloc[allh].dt
    dy=end.dayofyear.values
    dm=end.day.values
    dmd=np.abs(dm[-h:,None]-dm[:-h])
    dmd=np.minimum(dmd,31-dmd)
    yrd=np.abs(dy[-h:,None]-dy[:-h]);yrd=np.minimum(yrd,366-yrd)
    wday=d.wday[allh]
    hw=np.where(wday[-h:,None]==wday[:-h],1.,.012).astype(np.float32)
    hw *= np.where((dm[-h:,None]<6)==(dm[:-h]<6),1,.44).astype(np.float32)
    wt=(d.mat[:n]@(np.eye(d.snap.shape[0])[d.codes[:,4]]*d.y[:,max(0,cut-126):cut].sum(1,keepdims=True))).astype(np.float32)
    wt/=np.maximum(wt.sum(1,keepdims=True),1)
    rec=d.event[:,:-4]
    event=np.where(rec.sum(1)>0,rec.argmax(1)+1,0)
    weak=[d.event_keys.index(x)+1 for x in ['Ramadan starts','NBAFinalsStart','NBAFinalsEnd','LentStart','LentWeek2'] if x in d.event_keys]
    event[np.isin(event,weak)]=0
    all_event=np.flatnonzero(event)
    # Distance and identity of the closest annual special day.
    M=np.abs(np.arange(len(event))[:,None]-all_event[None,:])
    prox=all_event[M.argmin(1)]
    di=np.arange(len(event))-prox
    nx=np.where(np.abs(di)<=2,event[prox],0)
    qx=nx[future]; hx=nx[hist]
    dh=(di[future,None]==di[hist])
    aligned=(qx[:,None]==hx)&(qx[:,None]>0)&dh
    evmask=np.where(hx[None,:]>0,.36,1.)*(np.ones((h,1))+.0)
    evboost=np.where(aligned,4.5,0)
    evol=np.where(np.isin(qx,[d.event_keys.index('Christmas')+1] if 'Christmas' in d.event_keys else []),1.8,1)
    local=gaussian_filter1d(median_filter(y,size=(1,7)),16,axis=1,mode='nearest')
    root=np.median(local[:,-168:],axis=1)*.04
    res=np.clip(y/np.maximum(local,root[:,None]+.01),0,3.0)
    snaps=np.stack([d.snap[:,np.clip(allh+k,0,len(d.cal)-1)] for k in [-2,-1,0,1,2]],axis=0)
    nps=(1+np.abs(dmd)/3.6)**-1.4
    outputs=[]
    for v in range(2):
        adv=np.exp(-.5*(yrd/[49,78][v])**2)*np.exp2((hist-cut)/[490,360][v])
        adv*=hw*nps
        x=adv*evmask
        x=x+evboost*np.exp2((hist-cut)/800)
        ww_out=np.empty((n,h),np.float32)
        for i in range(n):
            s=snaps.transpose(0,2,1)@wt[i]
            z=np.abs(s[:,-h:,None]-s[:,None,:-h])
            ww=x*np.exp(-.5*np.tensordot(np.array([.30,.65,2.5,.45,.18]),z,axes=1))
            ww_out[i]=ww@res[i]/np.maximum(ww.sum(1),.001)
        outputs.append(ww_out)
    return outputs

def apply(top,shapes,alpha=.35,mode=0):
    h=top.shape[1]
    k=top.shape[0]
    shp=np.clip(np.mean(shapes,axis=0),.02,2.8)
    if mode==0:
        p=shp.reshape(k,-1,7)
        b=top.reshape(k,-1,7)
        tgt=(b.mean(2,keepdims=True)*p/np.maximum(p.mean(2,keepdims=True),.1)).reshape(k,h)
    else:
        tgt=top.mean(1,keepdims=True)*shp/np.maximum(shp.mean(1,keepdims=True),.1)
    return (1-alpha)*top+alpha*tgt

if __name__=='__main__':
    import argparse
    from fastcheck import tops
    from compare import getmodels
    ap=argparse.ArgumentParser()
    ap.add_argument('--lags',type=int,nargs='*',default=[28,56,84,112,364,392,336,700,728,196,168,140,0])
    a=ap.parse_args();d=Data('/task',True)
    for lag in a.lags:
        c=d.t-lag
        k=predict_shapes(d,c)
        for j,px in enumerate(k):np.save(f'/tmp/shape{j}_{c}.npy',px)
        if lag:
            m=getmodels(d,c)
            st,cal,an,ag=tops(d,c,m)
            t=normalized_blend([(.44,st),(.24,cal),(.23,an)])
            sc=Score(d,c)
            n=len(t)
            print(c,[round(float((np.sqrt(((p-sc.actual[:n])**2).mean(1))*sc.coeff[:n]).sum()),5) for p in [t,apply(t,k,.35),apply(t,k,.70),apply(t,k,.35,1)]],flush=True)
