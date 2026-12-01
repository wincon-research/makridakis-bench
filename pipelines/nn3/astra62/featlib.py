import numpy as np
from scipy.ndimage import uniform_filter1d
def features(y,h=18,m=12):
    n=len(y);t=np.arange(n);u=np.arange(n,n+h)
    shift=min(0.,np.min(y))-max(np.mean(np.abs(y))*1e-5,1e-8)
    z=np.log(np.maximum(y-shift,1e-8))
    # preliminary detrending by an approximately centered year of observations
    lev=uniform_filter1d(z,m+1,mode='reflect')
    res=z-lev; avg=lambda x:np.array([np.mean(x[t%m==j]) if np.any(t%m==j) else 0 for j in range(m)])
    prof=avg(res); prof-=prof.mean()
    resid=res-prof[t%m]; e=np.mean(abs(resid))*.95 + np.std(resid)*.22+.004
    shrink=(1-.8*(e**2)/(max(1.,n/m-1)*np.mean(prof**2)+1e-8)).clip(0.,1.)
    seas=prof*shrink
    adj=z-seas[t%m]; mid=.4*np.mean(adj[-6:])+.4*np.mean(adj[-12:])+.2*np.median(adj[-8:])
    seasf=seas[u%m]; base=mid+seasf
    sfr=[]
    for j in u:
        mask=np.where(t%m==j%m)[0]; a=res[mask]; l=z[mask]-mid
        if len(a)==0: a=l=np.zeros(1)
        sfr.append([a.mean(),np.median(a),a[-1],np.mean(a[-2:]),np.mean(a[-4:]),l[-1],l[-min(len(l),2)],np.std(a)])
    sf=np.array(sfr).T/e
    glob=[n/100,np.log(e),np.std(z)/(e*3),shrink,np.std(prof)/e]
    for k in [1,2,3,5,8,12,18,24,36,60]:
        glob.extend([(np.mean(adj[-k:])-mid)/e,(np.median(adj[-k:])-mid)/e])
    for k in [1,3,6,12,18,24]:
        if n>k:
            glob.extend([np.mean(np.diff(adj[-k-1:]))/e,(adj[-min(3+k,n):-k].mean()-mid)/e])
        else: glob.extend([0,0])
    for k in [1,2,3,6,12]:
        v=res[:-k];w=res[k:]; glob.append(np.mean(v*w)/(1e-5+np.mean(res**2)) if len(v)>0 else 0.)
    cols=[np.broadcast_to(g,(h,)) for g in glob]
    cols += [np.arange(1,h+1)/12,seasf/e,prof[u%m]/e,prof[(u-1)%m]/e,prof[(u+1)%m]/e]
    cols.extend(sf)
    # series shape for neural model (same t, all horizons), backward normalized history and residuals
    patch=np.pad((z-mid)/e,(max(0,48-n),0),mode='edge')[-48:][::-1]
    patchadj=np.pad((adj-mid)/e,(max(0,24-n),0),mode='edge')[-24:][::-1]
    return np.clip(np.stack(cols,-1),-20,20).astype('float32'),np.r_[patch,patchadj].clip(-16,16).astype('float32'),base,shift,e
