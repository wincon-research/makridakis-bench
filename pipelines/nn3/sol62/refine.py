import numpy as np
from shape_mix import components
from annually import annual_predict
from empirical import bias_one

PRIOR_WEIGHTS=np.array([[.34,.24,.20,0.,.16,.03,.03],[.08,.28,.25,.10,.06,.08,.15]])
TARGET_WEIGHTS=np.array([
    [[.34,.20,.17,0.,.20,.055,.035],[.065,.21,.28,.105,.075,.100,.165]],
    [[.31,.28,.17,0.,.17,.035,.035],[.11,.27,.23,.085,.055,.10,.15]],
    [[.34,.27,.18,0.,.15,.035,.025],[.06,.37,.245,.075,.045,.07,.135]],
])
SHAPE_WEIGHTS=.25*PRIOR_WEIGHTS[None]+.75*TARGET_WEIGHTS
ANNUAL_CFG=(dict(tr=.85,local=.5,trend=.2,offdiag=.75),dict(tr=1.,local=.5,trend=.2,offdiag=.75))
ANN_WEIGHT=.19
CALIB_CFG=(
    dict(w=.35,type=0,risk=.12,based=1,vol=2,phase=0),
    dict(w=.44,type=2,risk=.12,based=1,vol=2,phase=0),
)
def combine(x,m,h,g,ps,ks):
    wt=SHAPE_WEIGHTS[:,g,ks].copy()
    # Give robust ETS scale estimation more influence on noisier histories;
    # smoother Gaussian-process dynamics take precedence on quiet series.
    if np.min(x)>0 and 2 in ks:
        vol=max(np.std(np.log(x[-min(len(x),3*m):])),.035)
        strength=np.clip((np.log(vol)+1.70)/.9,-1.,1.)
        wt[:,list(ks).index(2)]*=np.exp(strength*np.array([.92,.32,.30]))
    wt=wt/np.maximum(wt.sum(1,keepdims=True),1e-10)
    if np.min(ps)<=0:
        return wt[0]@ps
    P=np.log(ps).T
    p=components(P[None],m)
    log_f=p[0][0]@wt[0]+p[1][0]@wt[1]+(p[2][0]+p[3][0])@wt[2]
    if g==1 and len(x)>=max(3*m,24) and np.min(x)>0:
        A=np.stack([annual_predict(x,h,m,c) for c in ANNUAL_CFG])
        if np.min(A)>0 and np.all(np.isfinite(A)):
            log_f=(1-ANN_WEIGHT)*log_f+ANN_WEIGHT*np.mean(np.log(A),axis=0)
    pred=np.exp(log_f)
    delta=bias_one(x,pred,m,CALIB_CFG[g])
    if g==1:
        # Between-model dispersion is a modest retransformation correction.
        # The cap protects against a single unusually divergent member.
        for_variance=(p[0][0],p[1][0],p[2][0]+p[3][0])
        variance=np.zeros(h)
        for vv,ww in zip(for_variance,wt):
            center=vv@ww
            variance+=((vv-center[:,None])**2)@ww
        delta+=np.minimum(.55*variance,.16)
    return pred*np.exp(delta)
