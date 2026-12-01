import numpy as np
from scipy.linalg import solve
from collections import defaultdict
from adv import decomp,robust_line
from harness import group,cut,load,OFFSETS,export,bench
MVAR_NAMES=['var','var_near','var_own','var_peers','var_damp','var_trend']
def mvar(rows,yys=None):
    ys=[r['y'] for r in rows] if yys is None else yys
    d=defaultdict(list)
    for i,r in enumerate(rows):
        if r['s']!=4:continue
        if len(ys[i])>=26 and np.all(ys[i]>0):
            d[(r['s'],group(r))].append(i)
    out={}
    for (s,g),inds in d.items():
        if len(inds)<2:continue
        n=min(len(ys[i]) for i in inds)
        Z=np.log(np.array([ys[i][-n:] for i in inds]))
        D=[decomp(z,s,5.) for z in Z]
        X=np.array([o[1] for o in D])
        E=np.array([o[-1] for o in D])
        N=len(inds); w0=np.arange(n)
        Delta=np.diff(X,axis=-1)
        sc=np.minimum(.85,np.maximum(.003,np.std(Delta,axis=-1)))
        logs=Delta / sc[:,None]
        ds=np.arange(11,n)
        # Fit lagged growth and recent detrended displacements, with heavy
        # shrinkage on lagged effects from peer series.
        for j,i in enumerate(inds):
            h=rows[i]['horizon']
            wind=[1,2,3,4,6,8]
            features=[(X[:,ds]-X[:,ds-k])/sc[:,None]/np.sqrt(k) for k in wind]
            mat=np.column_stack([u.T for u in features])
            se=D[j][0][np.arange(h)%s]
            p_i={name:np.zeros(h) for name in MVAR_NAMES}
            for hi in range(h):
                known=ds+hi+1<n
                Y=(X[j,ds[known]+hi+1]-X[j,ds[known]]) / sc[j]
                xx=mat[known]
                for name in MVAR_NAMES:
                    decay={'var':38,'var_near':21,'var_own':48,'var_peers':40,'var_damp':40,'var_trend':28}[name]
                    W=np.exp2((ds[known]-n+1)/decay)
                    own=np.tile(np.arange(N)==j,len(wind))
                    pen=np.where(own,9.,26.)
                    if name=='var_own':pen=np.where(own,5.5,3000.)
                    if name=='var_peers':pen=np.where(own,9.,16.)
                    if name=='var_damp':pen=np.where(own,16.,38.)
                    tm=max(10,round(decay*.7))
                    med=(np.average(Y,weights=W)*.58 +np.mean(logs[j,-tm:])*(hi+1)*.42)
                    x0=np.average(xx,axis=0,weights=W)
                    if name=='var_trend':
                        t=np.arange(-min(n,14)+1,1)
                        a,b,_=robust_line(X[j,-len(t):],np.exp2(t/9))
                        med=.58*med+.42*b*(hi+1)/sc[j]
                    b=solve((xx-x0).T@(W[:,None]*(xx-x0))+np.diag(pen),
                            (xx-x0).T@(W*(Y-med)),assume_a='pos',check_finite=False)
                    pred=med+(mat[-1]-x0)@b
                    err=(Y-med-(xx-x0)@b)*sc[j]
                    vv=np.average(np.minimum(err**2,.24),weights=W)
                    base=X[j,-1]
                    if E[j]> .044:base=.65*base+.35*np.mean(X[j,-3:])
                    pp=base+pred*sc[j]+se[hi]-.81*vv
                    p_i[name][hi]=np.exp(pp)
            out[i]=p_i
    return out
if __name__=='__main__':
    _,rs=load(); d=defaultdict(dict)
    for a in OFFSETS:
        v=mvar(rs,[cut(r,a)[0] for r in rs])
        for i,z in v.items():
            for n,p in z.items():d[n][i,a]=p
    export('cv_var.pkl',dict(d));bench(rs,d,print_detail=True)
