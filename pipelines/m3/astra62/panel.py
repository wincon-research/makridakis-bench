from common import *
from experts import decomp,one_transform,slope
from numba import njit
from scipy.linalg import svd
import sys,time
def groups(rs):
    keys={}
    for i,r in enumerate(rs):
        k=(r['frequency'],r['category'],r['horizon'],r['season_length']);keys.setdefault(k,[]).append(i)
    for k,ids in keys.items():
        ids=sorted(ids,key=lambda i:len(rs[i]['y']))
        # group near-equal spans as a proxy for comparable cohorts
        ss=[];last=0
        for i in ids:
            n=len(rs[i]['y'])
            if ss and (n-last>max(2,min(5,.065*n)) or n>len(rs[ss[0]]['y'])*1.33+2):
                yield ss;ss=[]
            ss.append(i);last=n
        if ss:yield ss
def table(z,h,m):
    p,fx=one_transform(z,m,h)
    return .22*p[:,4]+.27*p[:,12]+.16*p[:,21]+.15*p[:,14]+.20*p[:,5]
def batch_stat(V,h,m):
    return np.stack([table(z,h,m) for z in V])
def dynamic(F,p0,h,m,reg=2):
    # reduced-rank VAR, regularized in normalized coordinates
    k,T=F.shape;d=np.diff(F,axis=1);sd=(np.mean(d*d,axis=1)+1e-6)**.5
    z=(F-F[:,-1:])/sd[:,None]
    def feat(t):
        out=[np.ones(1)]
        for b in sorted(set([1,2,min(h,4),h,max(m,2*h)])):
            lag=min(b,t)
            out.append((z[:,t]-np.mean(z[:,t-lag:t],axis=1))/(lag**.5))
        if m>1 and T>2*m:out.append((z[:,max(0,t-m+1)]-z[:,t])/m**.5)
        return np.concatenate(out)
    X=np.stack([feat(t) for t in range(2,T)]);res=[]
    for l in range(1,h+1):
        if T<l+6:res.append(p0[:,l-1]);continue
        xx=X[:-l];yy=(z[:,2+l:]-z[:,2:-l]).T/l**.65
        coef=np.linalg.solve(xx.T@xx+np.diag([reg]+[reg*2]*(xx.shape[1]-1))*max(1.,k)*2,xx.T@yy)
        pr=F[:,-1]+(X[-1]@coef)*sd*l**.65
        res.append(pr)
    return np.stack(res,1)
def factor_pred(Y,h,m):
    N,T=Y.shape
    # GP-inspired mixing of local and mean-reverting residual extrapolations
    ys=Y-Y[:,-1:];s=np.maximum(.003,np.mean(np.abs(np.diff(ys)),axis=1)*.85+.1*np.std(ys,axis=1));z=ys/s[:,None]
    base=batch_stat(z,h,m)
    allp=[]
    for des in [0,1]:
        if des and m>1:
            S=np.stack([decomp(row,m)[0] for row in z])
            zs=z-S[:,np.arange(T)%m];fseas=S[:,(T+np.arange(h))%m]
        else:zs=z.copy();fseas=0.
        for diff in [0,1]:
            zz=np.diff(zs,axis=1) if diff else zs
            mu=zz.mean(1,keepdims=True) if not diff else zz.mean(1,keepdims=True)*.5
            zz=zz-mu
            U,b,Vt=np.linalg.svd(zz,full_matrices=False)
            if diff:
                Vt=np.column_stack([np.zeros(len(b)),np.cumsum(Vt,axis=1)])
            for sk in [1,3]:
                rank=min(len(b),max(1,int((b>np.median(b)*(1.6 if sk==3 else 2.6)).sum())),sk)
                A=(U*b)[:,:rank];F=Vt[:rank].copy()
                R=zs-A@F
                fm=1 if des else m
                f0=batch_stat(F,h,fm)
                f1=dynamic(F,f0,h,fm)
                rp=batch_stat(R,h,fm)
                # average of stationary-spread correction and forecast
                md=np.mean(R[:,-min(T,2*h):],1,keepdims=True)
                damp=.85**(np.arange(h)+1)
                rstat=damp*rp+(1-damp)*md
                allp.extend([A@f0+rp+fseas,A@(.6*f1+.4*f0)+.5*(rp+rstat)+fseas,A@f0+rstat+fseas])
    return np.stack([Y[:,-1,None]+s[:,None]*x for x in allp]+[Y[:,-1,None]+s[:,None]*base],axis=1)
@njit(cache=True)
def regfeatures(z,m,h):
    # shape-adaptive, direct multiscale regression from historical windows
    n=len(z)
    s,sf,_=decomp(z,m);ds=z-s[np.arange(n)%m]
    delta=np.diff(ds)
    sc=max(.018,np.mean(np.abs(delta))*.7+np.std(ds[-min(n,2*h):])*.45) if n>1 else .04
    ix=(n+np.arange(h))%m
    fc=one_transform(z,m,h)[0]
    bs=(.3*fc[:,4]+.28*fc[:,12]+.22*fc[:,21]+.2*fc[:,3])
    rr=np.zeros((h,34))
    for k in range(h):
        q=(k+1.)/h; rr[k,0]=1.;rr[k,1]=q**.7
        rr[k,2]=s[ix[k]]/sc;rr[k,3]=(sf[ix[k]]-s[ix[k]])/sc
        rr[k,4]=(fc[k,1]-bs[k])/sc;rr[k,5]=(fc[k,3]-bs[k])/sc
        rr[k,6]=(fc[k,12]-bs[k])/sc;rr[k,7]=(fc[k,7]-bs[k])/sc
        for j,b in enumerate((1,2,4,h,2*h)):
            v=(ds[-1]-np.mean(ds[-min(b+1,n):]))/sc
            rr[k,8+2*j]=v;rr[k,9+2*j]=v*q**.75
        rr[k,18]=(ds[-1]-np.mean(ds))/sc; rr[k,19]=rr[k,18]*q
        rr[k,20]=slope(ds)*h/sc*q
        rr[k,21]=np.mean(ds[:max(1,n//2)])-np.mean(ds[-max(1,n//2):])
        rr[k,22]=np.log(sc)+2.
        rr[k,23]=rr[k,22]*q
        rr[k,24]=(z[-1]-8.4);rr[k,25]=rr[k,24]*q
        rr[k,26]=(z[0]-8.1);rr[k,27]=rr[k,26]*q
        rr[k,28]=(ds[-1]-ds[0]);rr[k,29]=rr[k,28]*q
        rr[k,30]=slope(ds[-min(n,h):])*h/sc*q
        if n>m:
            rr[k,31]=((z[n-m+k%m]-np.mean(z[-m:]))-s[ix[k]])/sc
        rr[k,32]=(np.mean(ds)-ds[-1])/sc*q
        rr[k,33]=q*q
    return np.minimum(8.,np.maximum(-8.,rr)),bs,sc
def ridge_panel(rs,ids):
    h=rs[ids[0]]['horizon'];m=rs[ids[0]]['season_length']
    xx=[];ty=[];w=[];ev=[];bs=[];sc=[];within=[]
    for i in ids:
        z=np.log(np.maximum(rs[i]['y'],1e-5));n=len(z);start=len(xx)
        for t in range(3,n,2):
            x,b,s=regfeatures(z[:t],m,h);y=z[t:t+h];q=len(y)
            xx.append(x[:q]);ty.append(((y-b[:q])/s).clip(-8.,8.));w.append(np.ones(q)*(.6+.4*t/n))
        x,b,s=regfeatures(z,m,h);ev.append(x);sc.append(s);bs.append(b);within.append((start,len(xx)))
    ev=np.array(ev);bs=np.array(bs);sc=np.array(sc)
    if not xx:return np.repeat(bs[:,None,:],4,axis=1)
    xx=np.concatenate(xx);ty=np.concatenate(ty);w=np.concatenate(w)
    # shrink toward zero corrections and penalize more speculative level-dependent regressors
    p=xx.shape[1];pen=np.ones(p);pen[18:]=1.6
    beta=[]
    for reg in [.05,.3,1.2]:
        wt=w.copy()
        for _ in range(3):
            ww=wt[:,None]*xx
            regmat=reg*max(240,len(xx)**.8)*np.diag(pen)
            b=np.linalg.solve(ww.T@xx+regmat,ww.T@ty)
            wt=w/np.sqrt(1+(ty-xx@b)**2/.4**2)
        beta.append(bs+(ev@b)*sc[:,None])
    return np.stack(beta+[bs],axis=1)
def panel_predict(rs):
    N=len(rs);H=max(r['horizon'] for r in rs)
    preds=np.full((N,29,H),np.nan)
    for ids in groups(rs):
        r=rs[ids[0]];h=r['horizon'];m=r['season_length'];T=min(len(rs[i]['y']) for i in ids)
        Y=np.stack([np.log(np.maximum(rs[i]['y'][-T:],1e-5)) for i in ids]);p=factor_pred(Y,h,m) if T>=4 else np.tile(Y[:,-1,None,None],(1,25,h))
        rp=ridge_panel(rs,ids)
        preds[ids,:,:h]=np.exp(np.clip(np.concatenate([p,rp],axis=1),Y[:,-1,None,None]-1.5,Y[:,-1,None,None]+1.5))
    return preds
if __name__=='__main__':
    rs=load();fold=int(sys.argv[1]);t=time.time();p=panel_predict(split(rs,fold));print('runtime',time.time()-t)
    np.save(f'dev/panel_{fold}.npy',p)
    for i in range(p.shape[1]):print(i,scores(rs,p[:,i],fold))
