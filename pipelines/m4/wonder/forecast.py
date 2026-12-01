import numpy as np, numba

@numba.njit(cache=False, fastmath=True)
def ets_forecasts(d, h, out):
    n = d.shape[0]
    # diff std for clipping
    if n>2:
        md=0.0
        for i in range(1,n): md+=d[i]-d[i-1]
        md/=(n-1)
        vd=0.0
        for i in range(1,n): vd+=(d[i]-d[i-1]-md)**2
        sd_diff=np.sqrt(vd/(n-1)) if vd>0 else 0.01
    else:
        sd_diff=0.01
    if sd_diff<1e-6: sd_diff=1e-6
    tm=(n-1)/2.0
    ym=0.0
    for i in range(n): ym+=d[i]
    ym/=n
    num=0.0; den=0.0
    for i in range(n):
        num+=(i-tm)*(d[i]-ym); den+=(i-tm)*(i-tm)
    slope_raw = num/den if den>0 else 0.0
    inter = ym - slope_raw*tm
    clip_s = 0.4*sd_diff
    slope = slope_raw
    if slope>clip_s: slope=clip_s
    if slope<-clip_s: slope=-clip_s
    # SES
    best_sse=1e300; best_alpha=0.3; best_level=d[-1]
    alphas = np.array([0.02,0.05,0.1,0.15,0.2,0.3,0.4,0.5,0.65,0.8,0.95], dtype=np.float64)
    for ai in range(alphas.shape[0]):
        a=alphas[ai]; level=d[0]; sse=0.0
        for i in range(1,n):
            err=d[i]-level; sse+=err*err; level=level+a*err
        if sse<best_sse: best_sse=sse; best_alpha=a; best_level=level
    for k in range(h): out[0,k]=best_level
    # Holt restricted, init trend = clipped slope
    best_sse=1e300; bl=d[-1]; bb=0.0
    alphas_h=np.array([0.05,0.1,0.2,0.3,0.5,0.7], dtype=np.float64)
    betas=np.array([0.01,0.03,0.05,0.1,0.2], dtype=np.float64)
    for ai in range(alphas_h.shape[0]):
        a=alphas_h[ai]
        for bi in range(betas.shape[0]):
            b=betas[bi]; level=d[0]; trend=slope; sse=0.0
            for i in range(1,n):
                pred=level+trend; err=d[i]-pred; sse+=err*err
                level=pred+a*err; trend=trend+a*b*err
            if sse<best_sse: best_sse=sse; bl=level; bb=trend
    if bb>clip_s: bb=clip_s
    if bb<-clip_s: bb=-clip_s
    for k in range(h): out[1,k]=bl+bb*(k+1.0)
    # Damped
    best_sse=1e300; bl2=d[-1]; bb2=0.0; bphi=0.9
    phis=np.array([0.85,0.90,0.95,0.98], dtype=np.float64)
    for ai in range(alphas_h.shape[0]):
        a=alphas_h[ai]
        for bi in range(betas.shape[0]):
            b=betas[bi]
            for pi in range(phis.shape[0]):
                phi=phis[pi]; level=d[0]; trend=slope; sse=0.0
                for i in range(1,n):
                    pred=level+phi*trend; err=d[i]-pred; sse+=err*err
                    level=pred+a*err; trend=phi*trend+a*b*err
                if sse<best_sse: best_sse=sse; bl2=level; bb2=trend; bphi=phi
    if bb2>clip_s: bb2=clip_s
    if bb2<-clip_s: bb2=-clip_s
    for k in range(h):
        s=0.0; p=1.0
        for kk in range(k+1): p*=bphi; s+=p
        out[2,k]=bl2+bb2*s
    # Theta anchored: SES + 0.5*slope*step
    for k in range(h): out[3,k]=best_level+0.5*slope*(k+1.0)
    # Drift clipped (drift raw clip to clip_s as slope already-like)
    dr=(d[-1]-d[0])/(n-1) if n>1 else 0.0
    if dr>clip_s: dr=clip_s
    if dr<-clip_s: dr=-clip_s
    for k in range(h): out[4,k]=d[-1]+dr*(k+1.0)
    # Anchored regression trend full slope (clipped)
    for k in range(h): out[5,k]=d[-1]+slope*(k+1.0)
    # Last / Naive2
    for k in range(h): out[6,k]=d[-1]
    # Theta with SES slope factor using 1/alpha offset variant: level +0.5*slope*((k) + 1/alpha?) approx use (k + 0.5/alpha?) keep step-1
    for k in range(h): out[7,k]=best_level+0.5*slope*(float(k))
    # MA level (last min(n, max(6,?)) handled outside? do last 12)
    w = n if n<12 else 12
    ma=0.0
    for i in range(n-w,n): ma+=d[i]
    ma/=w
    for k in range(h): out[8,k]=ma
    # Robust trend: regression forecast but shrunk 0.5 anchored at regression end value
    reg_end=inter+slope_raw*(n-1)
    anchor=0.5*reg_end+0.5*d[-1]
    for k in range(h): out[9,k]=anchor+slope*(k+1.0)*0.5
    # extra theta variants indices 10-13 (allocated in caller)
    slope_end=(d[-1]-d[0])/(n-1) if n>1 else 0.0
    if slope_end>clip_s: slope_end=clip_s
    if slope_end<-clip_s: slope_end=-clip_s
    lag=(1.0-best_alpha)/best_alpha if best_alpha>0.05 else 19.0
    if lag>8.0: lag=8.0
    # recent slope last half
    n2=n//2
    if n-n2>=4:
        tm2=0.0; ym2=0.0
        cnt=n-n2
        for i in range(n2,n): tm2+=i; ym2+=d[i]
        tm2/=cnt; ym2/=cnt
        num2=0.0; den2=0.0
        for i in range(n2,n): num2+=(i-tm2)*(d[i]-ym2); den2+=(i-tm2)*(i-tm2)
        slope_rec=num2/den2 if den2>0 else slope
    else:
        slope_rec=slope
    if slope_rec>clip_s: slope_rec=clip_s
    if slope_rec<-clip_s: slope_rec=-clip_s
    for k in range(h):
        out[10,k]=best_level+0.5*slope*((float(k))+lag)
        out[11,k]=best_level+0.5*slope_end*((float(k))+lag)
        out[12,k]=best_level+0.5*slope_rec*(k+1.0)
        out[13,k]=best_level+0.5*(0.5*slope+0.5*slope_end)*((float(k))+lag)
        out[14,k]=best_level+0.5*slope*((float(k))+lag*0.5)


@numba.njit(cache=False, fastmath=True)
def hw_forecast(ly, h, m, out):
    n=ly.shape[0]
    if m<=1 or n<2*m:
        for k in range(h): out[k]=ly[-1]
        return
    best_sse=1e300; best_level=ly[-1]; best_trend=0.0; best_phi=0.95
    best_seas=np.zeros(m, dtype=np.float64)
    alphas=np.array([0.15,0.4], dtype=np.float64); betas=np.array([0.02,0.08], dtype=np.float64); gammas=np.array([0.05,0.2], dtype=np.float64); phis=np.array([0.92,1.0], dtype=np.float64)
    for ai in range(2):
        a=alphas[ai]
        for bi in range(2):
            b=betas[bi]
            for gi in range(2):
                g=gammas[gi]
                for pi in range(2):
                    phi=phis[pi]
                    # init
                    level=0.0
                    for i in range(m): level+=ly[i]
                    level/=m
                    level2=0.0
                    for i in range(m,2*m): level2+=ly[i]
                    level2/=m
                    trend=(level2-level)/m
                    seas=np.zeros(m, dtype=np.float64)
                    for i in range(m): seas[i]=ly[i]-level
                    sse=0.0; lv=level; tr=trend
                    s_copy=np.zeros(m, dtype=np.float64)
                    for i in range(m): s_copy[i]=seas[i]
                    for tt in range(n):
                        ph=tt % m
                        pred=lv+phi*tr+s_copy[ph]
                        err=ly[tt]-pred
                        sse+=err*err
                        # update
                        new_level=lv+phi*tr+a*err
                        new_trend=phi*tr+a*b*err
                        s_copy[ph]=s_copy[ph]+g*(1.0-a)*err
                        lv=new_level; tr=new_trend
                    if sse<best_sse:
                        best_sse=sse; best_level=lv; best_trend=tr; best_phi=phi
                        for i in range(m): best_seas[i]=s_copy[i]
    for k in range(h):
        s=0.0; pp=1.0
        for kk in range(k+1): pp*=best_phi; s+=pp
        ph=(n+k)%m
        out[k]=best_level+best_trend*s+best_seas[ph]

@numba.njit(cache=False, fastmath=True)
def phase_forecast(ly, h, m, out):
    n=ly.shape[0]
    if m<=1:
        # regression
        tm=(n-1)/2.0; ym=0.0
        for i in range(n): ym+=ly[i]
        ym/=n; num=0.0; den=0.0
        for i in range(n): num+=(i-tm)*(ly[i]-ym); den+=(i-tm)*(i-tm)
        slope=num/den if den>0 else 0.0; inter=ym-slope*tm
        for k in range(h): out[k]=0.5*ly[-1]+0.5*(inter+slope*(n+k))
        return
    for k in range(h):
        tt=n+k; ph=tt % m; jfut=(tt-ph)//m
        # collect phase stats regression over j
        cnt=0; sx=0.0; sy=0.0
        last_val=0.0; last_j=0
        for idx in range(ph, n, m):
            j=(idx-ph)//m; cnt+=1; sx+=j; sy+=ly[idx]; last_val=ly[idx]; last_j=j
        if cnt==0:
            out[k]=ly[-1]; continue
        mx=sx/cnt; my=sy/cnt; num=0.0; den=0.0
        for idx in range(ph, n, m):
            j=(idx-ph)//m; num+=(j-mx)*(ly[idx]-my); den+=(j-mx)*(j-mx)
        slope=num/den if den>0 else 0.0
        # shrink slope 0.5, clip
        slope*=0.5
        if slope>0.05: slope=0.05
        if slope<-0.05: slope=-0.05
        inter=my-slope*mx  # note slope already shrunk, inter approx using shrunk? recompute inter with shrunk around mean: my - slope*mx ok
        reg=inter+slope*jfut
        anchored=last_val+slope*(jfut-last_j)
        out[k]=0.5*reg+0.5*anchored

def seasonal_decomp_log(ly, m, shrink=1.0, mode='cma'):
    n=len(ly)
    if m<=1 or n<2*m:
        return np.zeros(max(m,1)), ly.copy()
    if mode in ('linear','linear_med'):
        tt=np.arange(n,dtype=float); slope,inter=np.polyfit(tt,ly,1)
        detr=ly-(inter+slope*tt); seas=np.zeros(m)
        for ph in range(m): seas[ph]=np.median(detr[ph::m]) if mode=='linear_med' else detr[ph::m].mean()
        seas-=seas.mean(); seas*=shrink
        return seas, ly-seas[np.arange(n)%m]
    trend=np.full(n, np.nan)
    if m%2==0:
        w=np.ones(m+1); w[0]=0.5; w[-1]=0.5; w/=m
        conv=np.convolve(ly, w, mode='valid')
        trend[m//2:m//2+len(conv)]=conv
    else:
        w=np.ones(m)/m
        conv=np.convolve(ly, w, mode='valid')
        trend[m//2:m//2+len(conv)]=conv
    detr=ly-trend
    seas=np.zeros(m)
    for ph in range(m):
        vals=detr[ph::m]; vals=vals[~np.isnan(vals)]
        seas[ph]=vals.mean() if len(vals) else 0.0
    seas-=seas.mean(); seas*=shrink
    d=ly-seas[np.arange(n)%m]
    return seas, d

def pool_forecasts(y, h, m, shrink=0.9, mode='linear'):
    y=np.maximum(np.asarray(y,dtype=np.float64),1e-9)
    ly=np.log(y); n=len(y)
    seas, d = seasonal_decomp_log(ly, m, shrink=shrink, mode=mode)
    out=np.zeros((15,h))
    ets_forecasts(d, h, out)
    if m>1 and len(seas)==m:
        phase=(n+np.arange(h))%m
        out = out + seas[phase][None,:]
    if m>1:
        per=min(m, n)
        sn = ly[-per:][np.arange(h)%per]
    else:
        sn=np.full(h, ly[-1])
    hw=np.zeros(h); hw_forecast(ly, h, m, hw)
    ph=np.zeros(h); phase_forecast(ly, h, m, ph)
    preds_log=np.vstack([out, sn[None,:], hw[None,:], ph[None,:]])
    lo=float(np.min(ly)-1.5); hi=float(np.max(ly)+2.0)
    preds_log=np.clip(preds_log, lo, hi)
    return np.exp(preds_log)

METHODS=["SES","Holt","Damped","ThetaA","Drift","TrendA","Naive2","ThetaA0","MA","RobTrend","ThetaLag","ThetaLagEnd","ThetaRec","ThetaLagAvg","ThetaLagHalf","SN","HW","PhaseTrend"]

def _acf(x,lag):
    if len(x)<=lag or len(x)<3: return 0.0
    x=x-np.mean(x); den=np.dot(x,x)
    return float(np.dot(x[:-lag],x[lag:])/den) if den>0 else 0.0

def make_features(train, m, h, freq, cat, preds=None):
    y=np.maximum(np.asarray(train,float),1e-9); ly=np.log(y); n=len(y)
    seas,d=seasonal_decomp_log(ly,m,shrink=1.0,mode='linear')
    diff=np.diff(d) if n>1 else np.array([0.0])
    sd_diff=float(np.std(diff)) if len(diff)>1 else 0.0
    sd_d=float(np.std(d))+1e-9
    t=np.arange(n,dtype=float); tm=t.mean(); ym=d.mean()
    den=np.dot(t-tm,t-tm); slope=float(np.dot(t-tm,d-ym)/den) if den>0 else 0.0
    def slope_seg(x):
        if len(x)<4: return 0.0
        tt=np.arange(len(x),dtype=float); mm=tt.mean(); yy=x.mean(); dd=np.dot(tt-mm,tt-mm)
        return float(np.dot(tt-mm,x-yy)/dd) if dd>0 else 0.0
    half=n//2
    slope_recent=slope_seg(d[half:]) if half>3 else slope
    slope_first=slope_seg(d[:half]) if half>3 else slope
    seas_strength=float(np.var(seas[np.arange(n)%m])/(np.var(ly)+1e-9)) if m>1 else 0.0
    if len(diff)>3 and sd_diff>0:
        z=(diff-diff.mean())/sd_diff; skew=float(np.mean(z**3)); kurt=float(np.mean(z**4)-3); out_frac=float(np.mean(np.abs(z)>3.5))
    else:
        skew=kurt=out_frac=0.0
    try:
        dd=d-np.mean(d); spec=np.abs(np.fft.rfft(dd))**2
        if spec.sum()>0:
            pp=spec/spec.sum(); spec_ent=float(-np.sum(pp*np.log(pp+1e-12))/np.log(len(pp))) if len(pp)>1 else 0.0
        else: spec_ent=0.0
    except Exception: spec_ent=0.0
    if n>=12:
        blocks=np.array_split(d,6); bmeans=np.array([b.mean() for b in blocks]); bstds=np.array([b.std() for b in blocks])
        stability=float(np.std(bmeans)/sd_d); lump=float(np.std(bstds)/sd_d)
    else: stability=lump=0.0
    w=min(max(m,3), max(1,n//2)); mom_w=float(d[-w:].mean()-d[-2*w:-w].mean()) if n>=2*w else 0.0
    wm=min(m, max(1,n//2)) if m>1 else 1; mom_m=float(d[-wm:].mean()-d[-2*wm:-wm].mean()) if m>1 and n>=2*wm else mom_w
    crossing=float(np.mean((d[:-1]-np.median(d))*(d[1:]-np.median(d))<0)) if n>2 else 0.0
    feats=[np.log(n), h, m, freq, cat, slope, slope*n/(sd_d), sd_diff, sd_d, _acf(d,1), _acf(diff,1), _acf(d,m) if m>1 else 0.0, _acf(d,2),
           seas_strength, float(np.mean(diff)), float(np.median(np.abs(diff))) if len(diff) else 0.0,
           float(d[-1]-d[-min(n,12):].mean()), float((d[-1]-d[0])/max(n,1)), float(np.std(d[-min(n,24):])) if n>2 else 0.0,
           float(np.max(d)-np.min(d)), skew, kurt, out_frac, crossing, spec_ent, stability, lump,
           mom_w, mom_m, float(np.std(y)/np.mean(y)), float(y[-1]/np.mean(y)), _acf(diff,m) if m>1 else 0.0, slope_recent-slope_first, slope_recent]
    if preds is not None:
        lp=np.log(np.maximum(preds,1e-9)); last=np.log(train[-1])
        growth=[float(np.mean(lp[i])-last) for i in [0,2,3,16,15]]
        spread=float(np.std(np.mean(lp[[0,1,2,3,4,6,16]],axis=1)))
        feats=feats+growth+[spread]
    return np.array(feats,float)

FREQ_MAP={'YEARLY':0,'QUARTERLY':1,'MONTHLY':2,'WEEKLY':3,'DAILY':4,'HOURLY':5}
CAT_MAP={'Micro':0,'Macro':1,'Industry':2,'Demographic':3,'Finance':4,'Other':5}
USABLE=[0,1,2,3,4,5,6,7,10,11,12,13,14,15,16,17]
PERFREQ_W={'QUARTERLY':(0.2,0.4,0.4),'MONTHLY':(0.3,0.6,0.1),'YEARLY':(0.5,0.5,0.0),'HOURLY':(0.1,0.9,0.0),'WEEKLY':(0.2,0.2,0.6)}  # (Direct, FFORMA, Damped) weights
PERFREQ_CS={'QUARTERLY':1.25,'MONTHLY':1.25,'YEARLY':1.25,'HOURLY':2.2,'WEEKLY':1.55}  # Direct log-correction scale

def main():
    import argparse, json, os
    ap=argparse.ArgumentParser(); ap.add_argument('--input', required=True); ap.add_argument('--output', required=True); args=ap.parse_args()
    inp=args.input
    path=os.path.join(inp,'train.jsonl') if os.path.isdir(inp) else inp
    origin="origin_0"
    try:
        with open(os.path.join(inp,'task.json')) as f: origin=json.load(f).get('origin_id','origin_0')
    except Exception: pass
    base=os.path.dirname(os.path.abspath(__file__))
    booster=None; direct_booster=None; classes=USABLE
    try:
        import lightgbm as lgb
        mpath=os.path.join(base,'fforma.txt')
        if os.path.exists(mpath): booster=lgb.Booster(model_file=mpath)
        dpath=os.path.join(base,'direct.txt')
        if os.path.exists(dpath): direct_booster=lgb.Booster(model_file=dpath)
        cpath=os.path.join(base,'fforma_classes.json')
        if os.path.exists(cpath):
            with open(cpath) as f: classes=json.load(f)['classes']
    except Exception:
        booster=None; direct_booster=None
    NM=len(METHODS)
    all_preds=[]; feats_list=[]; meta=[]
    with open(path) as f:
        for line in f:
            if not line.strip(): continue
            r=json.loads(line)
            y=np.asarray(r['y'],dtype=np.float64); h=int(r['horizon']); m=int(r.get('season_length',1) or 1)
            preds=pool_forecasts(y,h,m)
            feats=make_features(y,m,h,FREQ_MAP.get(r.get('frequency',''),0),CAT_MAP.get(r.get('category',''),0),preds)
            all_preds.append(preds.astype(np.float32)); feats_list.append(feats); meta.append((r['series_id'],h,int(m),r.get('frequency','')))
    X=np.stack(feats_list) if feats_list else np.zeros((0,40))
    weights=np.zeros((len(meta), NM))
    if booster is not None and len(meta):
        try:
            proba=np.asarray(booster.predict(X))
            if proba.ndim==1: proba=proba.reshape(len(meta),-1)
            if proba.shape[1]==len(classes):
                for k,c in enumerate(classes): weights[:,int(c)]=proba[:,k]
            elif proba.shape[1]>=NM:
                weights[:,:]=proba[:,:NM]
            else:
                weights[:,2]=1.0
        except Exception:
            weights[:,:]=0.0; weights[:,2]=1.0
    else:
        weights[:,2]=1.0
    weights=0.85*weights; weights[:,2]+=0.15
    zero=np.where(weights.sum(axis=1)<=0)[0]
    if len(zero): weights[zero,2]=1.0
    with open(args.output,'w') as out:
        out.write("origin_id,series_id,step,prediction\n")
        for i,(sid,h,m,freq_name) in enumerate(meta):
            preds=all_preds[i].astype(np.float64)
            fforma=np.tensordot(weights[i], preds, axes=1)
            pred=fforma
            if direct_booster is not None:
                try:
                    lp=np.log(np.maximum(preds,1e-9)); basev=lp[6]
                    Xs=np.empty((h,63),dtype=np.float32)
                    Xs[:,:40]=feats_list[i][None,:]
                    k=np.arange(h); Xs[:,40]=k+1; Xs[:,41]=(k+1)/h; Xs[:,42]=k%max(m,1)
                    Xs[:,43:43+NM]=(lp-basev[None,:]).T; Xs[:,61]=np.mean(lp,axis=0)-basev; Xs[:,62]=np.std(lp,axis=0)
                    corr=np.clip(np.asarray(direct_booster.predict(Xs)),-0.7,0.7)
                    direct=np.exp(basev+PERFREQ_CS.get(str(freq_name).upper(),1.1)*corr)
                    w_direct,w_fforma,w_damped=PERFREQ_W.get(str(freq_name).upper(),(0.6,0.4,0.0))
                    pred=w_direct*direct+w_fforma*fforma+w_damped*preds[2]
                    if str(freq_name).upper()=='DAILY':
                        # Daily series validated as best forecast by Naive2 (last value)
                        pred=preds[6].copy()
                except Exception:
                    pred=fforma
            pred=np.maximum(np.nan_to_num(pred, nan=1.0, posinf=1e9, neginf=1e-6), 1e-6)
            for kk,p in enumerate(pred, start=1):
                out.write(f"{origin},{sid},{kk},{float(p):.7f}\n")

if __name__=='__main__':
    main()
