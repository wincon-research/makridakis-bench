from collections import defaultdict
import numpy as np
from adv import decomp,predictor,empirical,robust_line,wtmedian
from stat_core import fill,hubavg,logscale,statistics
from harness import group,cut,iterrows,OFFSETS,load,export,bench

PANEL_NAMES=['panel','panel_local','panel_drift','panel_strong','panel_rw','panel_pool','panel_reg','panel_season','panel_fast','panel_slow']
def safecor(a,b):
    return np.corrcoef(a,b)[0,1] if len(a)>5 and np.std(a)>1e-7 and np.std(b)>1e-7 else 0.
def outlier_clipped(a):
    a=np.array(a);med=np.median(a)
    q=1.4826*np.median(abs(a-med))+.006
    return np.clip(a,med-3.35*q,med+3.35*q)
def validpeer(r,t):
    return group(r) not in ('UNSPECIFIED','other','unknown') and r['s']==t['s'] and r['horizon']%r['s']==t['horizon']%t['s'] and group(r)==group(t)
def panel(rows, ys=None, names=PANEL_NAMES):
    ys=[fill(r['y']) for r in rows] if ys is None else [fill(y) for y in ys]
    ns=[len(y) for y in ys]
    results={}
    se_ds=[]
    for y,r in zip(ys,rows):
        if len(y)<7 or np.any(y<=0):
            se_ds.append(None)
            continue
        z=np.log(y)
        se_ds.append(decomp(z,r['s']))
    for i,(r,y) in enumerate(zip(rows,ys)):
        n,s,h=len(y),r['s'],r['horizon']
        if len(y)<7:continue
        z,inv,pos=logscale(y)
        if not pos:continue
        sea,x,sm,rel,amag,sig=di=se_ds[i]
        candidates={}
        peer_se=[]
        for j,(rj,yj) in enumerate(zip(rows,ys)):
            if not validpeer(r,rj) or i==j or se_ds[j] is None:continue
            k=min(n,len(yj),6*s)
            if k<max(8,s-1):continue
            zj=np.log(yj[-k:]);zi=z[-k:]
            sej,xj,smj,rj_,amj,sj=se_ds[j]
            d1=outlier_clipped(np.diff(zi));d2=outlier_clipped(np.diff(zj))
            c1=safecor(d1,d2)
            c2=safecor(outlier_clipped(np.diff(x[-k:])),outlier_clipped(np.diff(xj[-k:])))
            c3=safecor(sea,sej)
            c4=safecor(outlier_clipped(x[-k:][s:]-x[-k:][:-s]),outlier_clipped(xj[-k:][s:]-xj[-k:][:-s])) if k>s+5 else c2
            relx=max(0.,.40*c1+.30*c2+.22*c4+.08*c3)
            if relx>.22:
                beta=np.std(d1)/(np.std(d2)+.015)*max(.22,c1)
                beta=np.clip(beta,.28,2.5)
                ixcomp=np.mean(zj[-min(s,k):])
                candidates[j]=[relx,beta,ixcomp]
                peer_se.append((sej,relx,c3,beta,rj_))
        cond=empirical(z,s,h,'condf',di)
        pp=predictor(z,s,h,di,'level_flat')
        pp2=predictor(z,s,h,di,'level')
        pa=.60*cond+.40*pp
        out={k:np.exp(pa if k!='panel_drift' else .50*cond+.50*pp2) for k in names}
        if not candidates:
            results[i]=out;continue
        # Information from very similar siblings receives the largest weight.
        cs=np.array(list(candidates.values()))
        keys=list(candidates)
        k=min([n]+[ns[j] for ca,j in zip(cs,keys) if ca[0]>=max(.34,cs[:,0].max()*.77)])
        if k < 7:
            results[i]=out;continue
        use=[j for j in keys if ns[j]>=k and candidates[j][0]>=max(.24,cs[:,0].max()*.68)]
        if not len(use):
            results[i]=out;continue
        ca=np.array([candidates[j] for j in use])
        cor=ca[:,0]
        w=np.maximum(.001,cor-.15)**3
        jf=np.array([np.log(ys[j][-k:]) for j in use])-ca[:,2,None]
        f=np.average(jf,axis=0,weights=w)
        fs,fx,fsm,fre,famp,fsig=df=decomp(f,s)
        fbeta=1. if k<9 else np.clip(safecor(outlier_clipped(np.diff(z[-k:])),outlier_clipped(np.diff(f)))*np.std(outlier_clipped(np.diff(z[-k:])))/(np.std(outlier_clipped(np.diff(f)))+.01),.24,2.35)
        ratio=z[-k:]-fbeta*f
        dr=decomp(ratio,s)
        gmax=ca[:,0].max()
        factor_f=empirical(f,s,h,'condf',df)
        factor_s=predictor(f,s,h,df,'level')
        factor_l=predictor(f,s,h,df,'level_flat')
        hs=np.arange(1,h+1)
        p_rat=empirical(ratio,s,h,'condf',dr)
        s_rat=predictor(ratio,s,h,dr,'level')
        f_rat=predictor(ratio,s,h,dr,'level_flat')
        q_rat={a:np.log(v) for a,v in statistics(np.exp(ratio),s,h,['rw','flat','slow']).items()} if 'panel_rw' in names else {}
        ww=np.clip((gmax-.32)/.63,.06,.91)
        if n<2.8*s:ww=min(.90,ww*1.25)
        if s<=4:ww*=.60
        rr={
         'panel':(pa, fbeta*(.65*factor_f+.35*factor_l)+.62*p_rat+.38*f_rat,ww),
         'panel_local':(pa, fbeta*factor_f+p_rat,ww),
         'panel_drift':(.44*cond+.56*pp2, fbeta*(.58*factor_s+.42*factor_l)+.6*s_rat+.4*p_rat,ww),
         'panel_strong':(pa,fbeta*factor_l+f_rat,min(.97,1.30*ww)),
         'panel_rw':(pa,fbeta*(.5*factor_f+.5*factor_s)+q_rat.get('rw',f_rat),ww),
         'panel_pool':(pa,fbeta*(.48*factor_s+.52*factor_f)+.65*f_rat+.35*s_rat,.78*ww),
        }
        shares=outlier_clipped(ratio-dr[0][np.arange(-k,0)%s])
        ka=min(k,max(2,s//2));kb=min(k,2*s)
        if ka>=2:
            v=shares[-ka:]; u=shares[-kb:]
            a=.65*hubavg(v,np.exp2(np.arange(-ka+1,1)/(s*.6)))+.35*hubavg(u,np.exp2(np.arange(-kb+1,1)/(s*.85)))
            e,b,sigma=robust_line(shares[-kb:])
            adj=np.clip(b,-.40/s,.40/s)*hs/(1+hs/(.62*s))
            e2=.64*a+.36*e
            f_regs=fbeta*(.60*factor_l+.40*factor_s)+e2+adj*.68+dr[0][np.arange(h)%s]-.75*dr[5]**2
            rr['panel_reg']=(pa,f_regs,ww)
        sj=np.average(np.array([a[0] for a in peer_se])*fbeta,axis=0,weights=[max(.02,a[1]-.12)**3 for a in peer_se])
        change=(sj-sea)[np.arange(h)%s]
        rr['panel_season']=(pa,pa+change,min(.68,ww))
        rr['panel_fast']=(pa,fbeta*factor_f+f_rat,np.clip(ww+.09,0,.94))
        rr['panel_slow']=(pa,fbeta*factor_s+f_rat,ww*.85)
        for name in names:
            l0,l1,w0=rr[name]
            l1=np.clip(l1,l0-np.maximum(.22,2*sig),l0+np.maximum(.22,2*sig))
            out[name]=np.exp(l0*(1-w0)+l1*w0)
        results[i]=out
    return results

def fold(m):
    return m,panel(RS,[cut(r,m)[0] for r in RS])
if __name__=='__main__':
    from concurrent.futures import ProcessPoolExecutor
    _,RS=load()
    dic=defaultdict(dict)
    with ProcessPoolExecutor(2) as pool:
        for m,res in pool.map(fold, OFFSETS):
            for i,pr in res.items():
                for n,p in pr.items():dic[n][i,m]=p
    export('cv_panel.pkl',dict(dic))
    bench(RS,dic,print_detail=True)
