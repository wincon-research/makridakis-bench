import numpy as np
from biasfit import corrected,corrections,fit,root
def score(s,d):
    # transitory systematic and idiosyncratic errors: reverse long-run directional surprises, calibrate symmetric dispersion
    q=-.17*(.65*s[2]+.35*s[1])-.12*(.5*d[2]+.5*d[1]);q[:,1]=.35*(.5*s[2,:,1]+.5*d[0,:,1]);q[:,2]=0
    return q
def dirs(p,v,c,q):
    from scipy.special import ndtri
    cov=c*np.outer(v,v);rs=(cov.diagonal()+cov.mean()-2*cov.mean(0)).clip(1e-12)**.5
    # CDF inversion: conditional normal or latent probit scale shift relative to a symmetric distribution
    cdf=np.cumsum(p,axis=1)[:,:4].clip(.001,.999);z=ndtri(cdf)
    skew=-(z+z[:,::-1])/2
    sig=np.stack([skew[:,1]*rs/v,skew[:,0]*rs/v,q[:,0]*rs/v],1)
    sig-=sig.mean(0);w=np.linalg.solve(.75*c+.25*np.eye(len(v)),sig)
    w=np.clip(w,-4*np.abs(w).mean(0),4*np.abs(w).mean(0))/v[:,None]
    return w
def blend(w,v,c,sw,a):
    cv=(.94*c+.06*np.eye(len(v)))*np.outer(v,v);risk=lambda x:np.maximum(1e-15,np.sum(x*(cv@x),axis=0))**.5
    delta=(sw/risk(sw))@a;ww=w+risk(w)*delta
    return ww*abs(w).sum()/abs(ww).sum()
def test():
    from temporal import ev
    a=np.load('/tmp/prev9.npz');ts=a['ts'];p=a['p'];y=a['Y'];V=a['V'];C=a['C'];w=a['w'];fw=a['fw'];f=np.load('/tmp/bias10.npz')['A'];pnew=[];sw=[];alt=[]
    for i,t in enumerate(ts):
        q=score(*f[i]);pnew.append(corrected(p[i],q));sw.append(dirs(pnew[-1],V[i],C[i],q));alt.append(q)
    sw=np.stack(sw);pnew=np.stack(pnew)
    for g in [[0,0,0],[.15,0,0],[0,.15,0],[0,0,.15],[.06,.06,.08],[-.06,-.06,.08]]:
        W=np.stack([blend(ww,v,c,m,g) for ww,v,c,m in zip(w,V,C,sw)]);rr=np.log1p(np.einsum('tij,tj->ti',fw,W))
        print(g,ev(pnew,W,y,fw,ts),[round(rr[i::7].sum()/rr[i::7].std(ddof=1),2) for i in range(7)],flush=True)
if __name__=='__main__':test()
