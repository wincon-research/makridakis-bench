from common import *
from calibrate import fit
def shape(rs,d,p):
    X,P,Y,S,A,W=d
    lp=np.log(np.maximum(.01,np.nan_to_num(p,nan=1.))/A[:,None]);sc=S[:,None];m=X[:,2]
    seas=(P[:,:,25]-P[:,:,22])-(P[:,:,25]-P[:,:,22]).mean(1,keepdims=True)
    smoo=(P[:,:,25]-seas)
    gain=(lp-P[:,:,25])/sc
    t=np.minimum(1.,np.arange(1,19)[None,:]/X[:,1,None])
    curves=np.stack([(seas/sc).clip(-2,2),gain.clip(-3,3),(-smoo/sc).clip(-2,2),((P[:,:,26]-P[:,:,25])/sc).clip(-2,2),((P[:,:,34]-P[:,:,25])/sc).clip(-2,2)],2)
    vol=np.clip(np.log(S)+2.5,-2,2)
    cat=np.eye(6)[X[:,4].astype(int)];freq=np.eye(4)[X[:,3].astype(int)]
    fac=np.column_stack([np.ones(len(rs)),freq,cat*.45,vol*.55,(X[:,5]-.4)*.7])
    v=(curves[:,:,:,None]*fac[:,None,None,:]).reshape(len(rs),18,-1)
    return (np.concatenate([v,curves*(t-.5)[:,:,None]],2)*sc[:,:,None]).astype(np.float32)
if __name__=='__main__':
    from dataset import data
    import json
    rs=load();N=len(rs);folds=[2,1,-1];ds=[data(rs,f,'val') for f in folds];p=[np.load(f'dev/stackp_{f}.npy') for f in folds];ys=[truth(rs,f) for f in folds];xs=[shape(split(rs,f),d,pp) for f,d,pp in zip(folds,ds,p)];sp=np.random.default_rng(42).uniform(size=N)>=.65
    X=np.concatenate(xs);P=np.concatenate(p);Y=np.concatenate(ys)
    for reg in [3.,.8]:
        for m in [np.arange(3*N)<N,np.tile(~sp,3),np.ones(3*N,bool)]:
            b=fit(X,P,Y,m,reg);out=[]
            for f,x,y,pp in zip(folds,xs,ys,p):
                err=smape(pp*np.exp((x@b).clip(-.2,.2)),y)-smape(pp,y)
                freq=np.array([r['frequency'] for r in rs]);out.append([round(err.mean(),3)]+[round(err[freq==ff].mean(),3) for ff in FREQ])
            print(reg,m.sum(),np.round(out,3),flush=True)
            if m.all():json.dump(b.tolist(),open(f'dev/shape{reg}.json','w'))
