import numpy as np

def analog_blend(p,ps,dist,length,avail,hs,fs,settings=None):
    cfg=settings or {}
    wh=np.arange(p.shape[1])[None,:]
    p=p.copy()
    cand=np.asarray(ps)
    if cand.shape[2]!=p.shape[1]:cand=cand[:,:,:p.shape[1]]
    for k in (1,3,2,0):
        v=dist[:,k]
        hor=avail[:,k].astype(float)
        n=length[:,k]
        if k in (0,2):
            w=np.interp(v,[0.,.035,.065,.09,.13,.17,.21,.25,1.],[.995,.995,.965,.875,.58,.39,.12,0.,0.])
            if k==2:
                w*=.94
        else:
            w=np.interp(v,[0.,.09,.14,.20,.25,1.],[.89,.85,.53,.31,0.,0.])
            w*=np.where(fs==5,1.,.60)
        # Close short-history matches are less conclusive except for near-exact parity.
        w*=np.where((n<21)&(v>.060),.72,1.)
        fac=cfg.get('analog_weight',1.)
        w=np.clip(fac*w,0.,1.)
        stepw=w[:,None]*(wh<hor[:,None])
        valid=(cand[:,k]>0.) & (stepw>0.)
        p=np.where(valid,p*(1-stepw)+cand[:,k]*stepw,p)
    return p

def mix_log(F,P,fs,n,cs,meta,tree,neurs,settings,H=None):
    nse=None
    for j,(key,w) in enumerate(settings.get('neural',{}).items()):
        if key not in neurs:continue
        pp=neurs[key]
        if nse is None:nse=np.zeros_like(pp); ww=np.zeros((len(pp),1),dtype=np.float32)
        w=np.asarray(w,dtype=np.float32)
        weight=np.ones((len(pp),1),dtype=np.float32)*w if w.ndim==0 else w[np.minimum(fs,len(w)-1),None]
        nse+=weight*pp; ww+=weight
    if nse is not None:nse/=np.maximum(ww,1e-7)
    cand={'neural':nse,**meta,**tree}
    out=P[:,22,:].copy()
    for g,wt in settings.get('mix',{}).items():
        grp=fs==int(g)
        if not np.any(grp):continue
        tot=0.
        pm=np.zeros_like(out[grp])
        for tag,a in wt.items():
            pp=P[:,int(tag[1:]),:] if tag[0]=='s' and tag[1:].isdigit() else cand.get(tag,None)
            if pp is not None:
                pm+=a*pp[grp]
                tot+=a
        if tot>0:out[grp]=pm/tot
    if settings.get('calibration') and H is not None:
        from adaptive import calibrated
        out=calibrated(F,P,H,cs,fs,cand,settings['calibration'],fallback=out)
    return out
