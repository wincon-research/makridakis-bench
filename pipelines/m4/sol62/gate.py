import numpy as np

def intersect(a,b,offset=0.0):
    # Prefer the best supported result of two approximate search schemes, by query and source type.
    ma=(b['dist']+offset<a['dist'])
    out={}
    for k in ('P','dist','n','k','dis'):
        if k not in a or k not in b:continue
        st=ma[:,:,None] if k=='P' else ma
        out[k]=np.where(st,b[k],a[k])
    return out

def analog_weights(dist,length,fs,dis=None,setting=None):
    cfg=setting or {}
    w=np.zeros_like(dist)
    for k in range(4):
        v=dist[:,k]
        if k in (0,2):
            val=np.interp(v,[0.,.035,.065,.09,.13,.17,.21,.25,1.],
                            [.996,.996,.973,.90,.62,.36,.105,0.,0.])
            if k==2:val*=.97
        else:
            val=np.interp(v,[0.,.09,.14,.20,.25,1.],[.95,.90,.57,.36,0.,0.])
            val*=np.where(fs==5,.78,.60)
        val*=np.where((length[:,k]<21)&(v>.060),.74,1.)
        val*=np.where((fs==5)&(v>.044),cfg.get('hour',.52),1.)
        if dis is not None:
            val*=np.where(v>.055,1/(1+(np.clip(dis[:,k]-.025,0,1)*3.4)**2),1.)
        w[:,k]=np.minimum(1.,val*cfg.get('analog_weight',1.))
    return w

def new_analog(p,ps,dist,length,avail,hs,fs,dis=None,cross=None,settings=None):
    cfg=settings or {}
    steps=np.arange(p.shape[1])[None,:]
    p=p.copy()
    w=analog_weights(dist,length,fs,dis,cfg)
    if cross is not None:
        xp,xd,xl,xa=cross
        wt0=np.interp(xd,[0.,.045,.070,.084,.102,.118,.135,.160,1.],[.997,.997,.994,.96,.72,.25,.065,0.,0.])
        wt1=np.interp(xd,[0.,.035,.053,.075,.10,.13,.156,.18,1.],[.996,.996,.975,.90,.74,.42,.12,0.,0.])
        wf=np.where(fs==0,wt0,wt1)
        wf*=np.where(fs==0,cfg.get('cross1',1.),cfg.get('cross2',1.))
        wf*=np.where((xd>.066)&(xl<=16),.80,1.)
        w=np.concatenate([w,wf.clip(0,1)[:,None]],1)
        avail=np.column_stack([avail,xa])
        length=np.column_stack([length,xl])
        dist=np.column_stack([dist,xd])
        ps=np.concatenate([ps,xp[:,None,:]],1)
    if cfg.get('match_params') and cfg.get('match_denom') is not None:
        from adaptive_match import learned_weights
        w=learned_weights(p,w,ps,dist,length,avail,hs,fs,dis,cfg['match_denom'],cfg['match_params'])
    # Prefer the most convincing match first; reliability gates are applied only on observed steps.
    order=np.argsort(dist,axis=1)[:,::-1]
    ir=np.arange(len(p))
    dp=np.zeros_like(p)
    for j in range(order.shape[1]):
        k=order[:,j]
        v=ps[ir,k]
        n=avail[ir,k]
        conf=w[ir,k]
        ww=(steps<n[:,None])*conf[:,None]*(v>0.)
        p=np.where(ww>0.,p*(1.-ww)+v*ww,p)
        dp=np.maximum(dp,ww)
    part=cfg.get('extend',0.)
    if part>0.:
        # When a dependable match supplies only early leads, anchor the remainder to
        # the observed partial continuation, without assuming access to later values.
        allowed=(avail>=np.minimum(4,np.maximum(2,hs[:,None]//4))) & (avail<hs[:,None]) & (dist<=cfg.get('extend_dist',.12))
        res=np.where(allowed,w,0.)
        i=np.argmax(res,axis=1)
        confidence=res[ir,i]
        eligible=(confidence>0.)
        lam=cfg.get('extend_decay',1.05)
        A=avail[ir,i]
        ww=confidence[:,None]*part*np.exp(-lam*np.maximum(0.,steps-A[:,None]+1)/hs[:,None])
        ww*=((steps>=A[:,None])&eligible[:,None])*(1.-dp)
        loc=(steps<A[:,None])&(steps>=A[:,None]-3)
        # Last reliable observations are stronger evidence for the future level.
        vp=ps[ir,i]
        num=np.sum(np.log(np.maximum(vp,1e-12)/np.maximum(p,1e-12))*loc,axis=1)
        # The forecast has already been anchored over observed indices; recover a local
        # reference for their expected level from the original parent forecast instead.
        ref=cfg.get('ref_p',None)
        if ref is not None:
            num=np.sum(np.log(np.maximum(vp,1e-12)/np.maximum(ref,1e-12))*loc,axis=1)
        err=np.clip(num/np.maximum(1,np.sum(loc,axis=1)),-.58,.58)
        p*=np.exp(ww*err[:,None])
    return p
