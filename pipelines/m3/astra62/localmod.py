import torch
import torch.nn.functional as F
from dataset import *
from gpnet import reform
import time,sys,itertools
def additional(rs,kind,spacing):
    E=[]
    for i,r in enumerate(rs):
        y=r['y'];n=len(y);v0=np.log(max(1e-4,abs(y[0])))
        for t in list(range(n-1,2,-spacing))[::-1] if kind!='val' else [n]:
            z=np.log(np.maximum(1e-4,np.abs(y[:t])))
            E.append([n,i,v0,z.mean(),z.min(),z.max(),z[-min(len(z),1+r['horizon'])],np.std(np.diff(z)) if len(z)>1 else 0.,t])
    return np.asarray(E,np.float32)
def matrices(d,E,dev):
    X,P,Y,S,A,W=d; C=lambda a:torch.as_tensor(a,device=dev).float()
    x=C(X);p=(C(P)/C(S)[:,None,None]).clip(-10,10);y=C(Y)/C(S)[:,None];e=C(E);sc=C(S).log()
    anchor=C(A).clamp_min(.01).log();f=x[:,3].long();cat=x[:,4].long()
    # coordinates for localized fitting; magnitude, trend, seasonality, observed starting scale
    fs=[x[:,5],x[:,15+38]/C(S),x[:,17+38]/C(S),x[:,18+38],x[:,24+38]/C(S),x[:,26+38]/C(S)]
    lag=x[:,84:95];fix=torch.cat([torch.stack(fs,dim=1).clip(-4,4)*torch.tensor([.55,.32,.28,.55,.2,.1],device=dev),lag[:,[0,2,5,9]].clip(-3,3)*.18],1)
    k=torch.arange(1,19,device=dev)[None,:];t=(k/x[:,1:2]).clamp_max(1)
    base=p[:,:,[3,4,12,21,25,26,34,43]].mean(2)
    # locally linear deviations from structural prior, with shared slope across horizons
    cp=(p[:,:,[0,1,2,3,4,6,7,9,12,14,15,18,22,25,26,28,29,34,36,38,41]]-base[:,:,None]).clip(-6,6)
    static=torch.stack([torch.ones_like(sc), (sc+2.5)*.75,anchor-8.35,e[:,2]-8.15,(anchor-e[:,3]),x[:,18+38]-.5,x[:,5]-.5,
                        (x[:,15+38]/C(S)).clamp(-3,3),(x[:,17+38]/C(S)).clamp(-3,3),lag[:,0].clip(-3,3),lag[:,5].clip(-3,3),e[:,7].clip(0,1)*2],1)
    phi=torch.cat([cp,static[:,None,:].expand(-1,18,-1),static[:,None,:]*t[:,:,None]],dim=2).contiguous()
    return dict(phi=phi,base=base,tar=(y-base).nan_to_num().clip(-16,16),mask=y.isfinite().float(),fix=fix,cat=cat,f=f,sc=sc,e=e,abs=anchor,t=t,w=C(W),s=C(S),a=C(A),off=x[:,82],n=x[:,0])
def embed(d,style):
    E=d['e'];z=d['abs'];fix=d['fix']
    def col(x):return x[:,None]
    # increasing style emphasizes covariate-based locality vs source cohort locality
    dyn=[.8,1.,.65,1.3][style];gr=[.3,.85,1.4,.55][style];aw=[.3,.7,.55,1.0][style]
    cov=[fix*dyn,col(d['sc'])*.44,col(z)*aw,col(E[:,2])*aw*.55,col(E[:,3])*aw*.6,col(E[:,7].clamp_max(.8))*.4,F.one_hot(d['cat'],6).float()*gr,col(E[:,0].log())*.5*gr,col(d['n'].clamp_max(35).log())*.2]
    return torch.cat(cov,1)
def get_source(rs,dval=None,fold=None,dev='cuda',spacing=2):
    src=generate(rs,True,spacing=spacing) if fold is None else data(load(),fold,'tr',spacing)
    if dval is None:dval=generate(rs)
    return matrices(src,additional(rs,'tr',spacing),dev),matrices(dval,additional(rs,'val',spacing),dev)
def pred_from(rs,src,tar,pars,dev):
    torch.set_float32_matmul_precision('high');out=[np.full((len(rs),18),np.nan) for _ in pars]
    for f in torch.unique(tar['f']):
        i0=torch.where(src['f']==f)[0];it=torch.where(tar['f']==f)[0]
        if not len(i0):continue
        yy=src['tar'][i0];xx=src['phi'][i0];mm=src['mask'][i0]
        ws=src['w'][i0]**.65*src['s'][i0]**.35;ws/=ws.mean()
        for style in sorted(set(t[0] for t in pars)):
            emb=embed(src,style)[i0];q=embed(tar,style)[it]
            ne=max(kn for sty,kn,reg,cwt in pars if sty==style);ne=min(ne,len(emb))
            for j in range(0,len(q),14):
                ij=it[j:j+14];dist=torch.cdist(q[j:j+14],emb).square()
                if style==2:
                    grp=(tar['e'][ij,:1]-src['e'][i0,0]).abs()
                    dist+=.4*(1-torch.exp(-grp/3))
                v,I=torch.topk(dist,ne,largest=False);B=len(I);D=xx.shape[2];eye=torch.eye(D,device=dev)[None,:,:]
                for ix,(sty,kn,reg,cwt) in enumerate(pars):
                    if style!=sty:continue
                    K=min(kn,ne)
                    ids=I[:,:K];X=xx[ids].view(B,-1,D);Y=yy[ids].view(B,-1,1)
                    dv=v[:,:K];w=(.16+dv)**(-1.35)*ws[ids]
                    # regularisation accounts for autocorrelated examples from identical histories
                    if cwt:
                        same=(src['e'][i0[ids],1]==tar['e'][ij,1:2])
                        w*=1+cwt*same
                    wt=(w[:,:,None]*mm[ids]).reshape(B,-1,1)
                    wt/=wt.sum(1,keepdim=True).clamp_min(1.e-7)
                    rob=wt
                    for l in range(3):
                        Xtw=(X*rob).transpose(1,2)
                        A=Xtw@X+reg*eye;b=Xtw@Y
                        beta=torch.linalg.solve(A,b)
                        if l<2:rob=wt/((Y-X@beta).square()+.24).sqrt()
                    yh=tar['base'][ij]+(tar['phi'][ij]@beta).squeeze(2).clip(-12,12)
                    z=(yh*tar['s'][ij,None]+tar['off'][ij,None]).clip(-6.5,6.5)
                    out[ix][ij.cpu().numpy()]=(torch.sinh(z)*tar['a'][ij,None]*.075).cpu().numpy()
    return out
def local_predict(rs,dval,pars,dev='cuda',fold=None,spacing=2):
    src,tar=get_source(rs,dval,fold,dev,spacing)
    return pred_from(rs,src,tar,pars,dev)
if __name__=='__main__':
    rs=load();fold=int(sys.argv[1]);torch.set_num_threads(1)
    pars=[(sty,kn,rg,1.) for sty in [0,1,2,3] for kn in [260,1200] for rg in [.018,.095]]
    # regenerate from prefixes; no output caches used in inference
    pp=local_predict(split(rs,fold),data(rs,fold,'val'),pars,fold=None)
    for v,(sty,kn,rg,cw) in zip(pp,pars):
        tag=f'loc{sty}k{kn}r{rg}';print(tag,scores(rs,v,fold),flush=True);np.save(f'dev/{tag}_{fold}.npy',v)
