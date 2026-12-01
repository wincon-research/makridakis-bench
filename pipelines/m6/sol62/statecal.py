import numpy as np
from validate import H, balance, vol,base_probability,report_prob
from policy import local_multiples

REG=.00045
HALF=750
BLEND=.55
STATE=('mvr','stress','narrow','dd','reldisp','vol')

def corrections(ens,hist,d,ix):
    even=.5*(ens+ens[...,::-1]); odd=ens-even
    evenh=.5*(hist+hist[...,::-1]); oddh=hist-evenh
    st=local_multiples(d,ix)
    z=lambda k:np.nan_to_num(st[k])[:,None,None]
    return np.stack([odd,even-.2,evenh-even,(even-.2)*z('reldisp'),(even-.2)*z('mvr'),oddh-odd,*[odd*z(k) for k in STATE]],axis=-1)
def moments(ens,hist,d,ix):
    oc=corrections(ens,hist,d,ix)
    x=oc.cumsum(-2)[...,:4,:]
    cls=d['c'][ix]
    tgt=(cls[...,None]<=np.arange(4))-ens.cumsum(-1)[...,:4]
    phi=(x*(cls>=0)[:,:,None,None]).reshape(len(ix),-1,x.shape[-1])
    yy=tgt.reshape(len(ix),-1)
    return (np.einsum('tnk,tnl->tkl',phi,phi)/phi.shape[1],
            np.einsum('tnk,tn->tk',phi,yy)/phi.shape[1])
def estimate(X,Y,ix,cut,half=HALF,reg=REG):
    ok=ix+H<=cut
    if ok.sum()<125:return np.zeros(Y.shape[-1])
    w=2.**((ix[ok]-cut)/half)
    D=np.einsum('t,tkl->kl',w,X[ok])/w.sum()
    q=np.einsum('t,tk->k',w,Y[ok])/w.sum()
    pen=np.r_[.75,np.ones(len(q)-1)]
    pen[-len(STATE):]*=1.8
    return np.linalg.solve(D+reg*np.diag(pen),q).clip(-.5,.5)
def calibrated(ens,hist,d,ix,coef):
    ed=corrections(ens,hist,d,ix)
    return balance(np.maximum(ens+BLEND*np.einsum('taqk,...k->taq',ed,coef),1e-7))

if __name__=='__main__':
    from active import trailing_probs
    from ordinal_knn import cautious_update
    d=dict(np.load('/tmp/panel0.npz'))
    tr=np.load('/tmp/tree_vol.npz'); ix=tr['ix']; nn=np.load('/tmp/nn_vol.npz'); s=np.load('/tmp/sim.npz')
    v=vol(d,ix,'blend'); b=base_probability(v*0,v)
    hist=s['emp1100_0.2']
    p0=balance(.72*(.28*b+.30*hist+.23*tr['50']+.19*nn['10'])+.28*trailing_probs(d,ix,b))
    p0=cautious_update(d,ix,b,hist,p0)
    x,y=moments(p0,hist,d,ix)
    val=np.stack([estimate(x,y,ix,t) for t in ix])
    correction=np.einsum('tnqk,tk->tnq',corrections(p0,hist,d,ix),val)
    report_prob(d,ix,p0,'Before residual calibration')
    report_prob(d,ix,balance(np.maximum(p0+BLEND*correction,1e-7)),'Purged online calibrator')
    coef=estimate(x,y,ix,len(d['logp'])-1)
    print('Final coefficients:',np.round(coef,4))
    np.save('state_coefs.npy',coef)
