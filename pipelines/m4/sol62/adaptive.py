import numpy as np

def features(F,P,H,c):
    rd=np.exp(F[:,3]).clip(0,3)
    s1=np.abs(P[:,0,0]-P[:,22,0])
    vol=(.003+rd*.55+.3*s1+.18*F[:,4].clip(0,2)*np.sqrt(H)).clip(.004,.65)
    j=np.minimum(H-1,P.shape[-1]-1)
    z=(P[np.arange(len(P)),22,j]-P[:,0,0])/vol
    return np.stack([(F[:,0]-4)*.48,(F[:,3]+3.3)*.55,F[:,14]*1.4-0.45,z*.35,
       (F[:,15]/vol).clip(0.,4.)*.48-.35, ((F[:,5]+.0004)/(F[:,4]+.0004)).clip(.0,3)-.7,
       ((P[:,0,0]-P[:,7,0])/vol).clip(-3.,3.)*.4,
       (c==1).astype(float)-.22,(c==4).astype(float)-.08,(c==2).astype(float)-.17],1).clip(-3,3),vol

def calibrated(F,P,H,C,G,candidates,blend,fallback=None):
    xf,si=features(F,P,H,C)
    ans=fallback.copy() if fallback is not None else P[:,22].copy()
    for gs,entry in blend.items():
        g=int(gs); ok=G==g
        if not np.any(ok):continue
        cc=entry['keys']; a=np.array(entry['logits']); b=np.array(entry['bias'])
        used={}
        for k in cc:
            if k[:1]=='s' and k[1:].isdigit():
                used[k]=P[:,int(k[1:])]
            elif candidates.get(k,None) is not None:
                used[k]=candidates[k]
        take=np.array([k in used for k in cc])
        if not np.any(take):continue
        fm=np.hstack((np.ones((ok.sum(),1)),xf[ok]))[:,:len(a)]
        w=(fm@a)[:,take];w-=w.max(1,keepdims=True);w=np.exp(w)
        w/=w.sum(1,keepdims=True)
        pred=np.stack([used[k][ok] for k in cc if k in used],axis=1)
        tp=np.minimum(1.,np.arange(pred.shape[2])/H[ok,None])
        ans[ok]=(pred*w[:,:,None]).sum(1)+(b[0]+b[1]*tp)*si[ok,None]
    return ans
