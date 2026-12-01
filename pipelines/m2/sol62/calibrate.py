import numpy as np
from scipy.optimize import minimize
from adv import decomp
from harness import *
from stat_core import logscale

K=['gp','bare','arima','local','learn','panel','growth','robust','xlearn']
PR={
'other':[.29,.10,.12,.16,.20,.07,.06,0,0],
'automotive':[.36,.09,.04,.22,.15,.09,.025,.025,0],
'pharma-sales':[.12,.11,.09,.11,.13,.25,.19,0,0],
'pharma-rx':[.26,.10,.05,.14,.20,.03,.22,0,0],
'controls':[.24,.11,.12,.16,.16,.07,.07,.07,0],
'paper-eu':[.17,.10,.10,.26,.13,.11,.095,.035,0],
'paper-us':[.18,.26,.03,.06,.27,.03,.17,0,0],
'macroeconomic':[.20,.20,.35,.02,.055,.015,.135,.025,0],
}
BASE=np.array([.40,0.,.064,.28,.256,0.,0.,0.,0.])

def quality(y,r):
    z,_,pos=logscale(y)
    if not pos or len(y)<7:return np.zeros(5)
    s=r['s']
    se,x,sm,rl,amp,sc=decomp(z,s)
    d=x[s:]-x[:-s]
    scale=.50*np.median(abs(np.diff(x)))+.50*np.std(np.diff(x))
    late=np.std(x[-min(len(x),max(s,8)):])
    half=np.abs(np.median(d[-s:])) if len(d) else 0.
    return np.array([sc,scale,late,half,rl])

def priors(Q,r,variant='prior'):
    p0=np.array(PR.get(group(r),PR['other']),dtype=float)
    if variant=='global':p0=np.array(PR['other'])
    sc,scale,late,drift,rel=Q
    s=r['s']
    # High unexplained volatility limits reliance on unconstrained drift.
    odd=np.clip((sc-(.044 if s==4 else .24))/(.09 if s==4 else .35),0,1)
    if variant in ['risk','riskx'] and odd>0.:
        mu=min(.69,(.29 if s==4 else .64)*odd)
        select=np.array([.13,0,.33,.07,.03,0,0,.44,0]) if s==4 else np.array([.06,0,.19,.06,.025,0,0,.665,0])
        p0=(1-mu)*p0+mu*select
    if variant in ['riskx','priorx']:
        p0=.84*p0+.16*np.eye(len(K))[-1]
    if variant=='lite':p0=.70*p0+.30*BASE
    if group(r)=='pharma-sales' and len(r['y'])<3*s:
        p0=.73*p0+.27*np.array([.04,.03,.05,.34,.11,.37,.06,0,0])
    return p0/p0.sum()

def collapse(raw,r):
    # Same composition at a historical origin and at replay.
    g=group(r)
    gp= .74*raw['gp_s'] + .26*raw['gp_equal']
    bare=raw['gp_no']
    arima=raw['autoarima'] if g!='macroeconomic' else .75*raw['autoarima']+.25*raw['arima_noseas']
    local=.74*raw['condf']+.26*raw['level_flat'] if g!='paper-eu' else .5*raw['condf']+.35*raw['cond']+.15*raw['ar_median']
    learn=.55*raw['tabflat_shr']+.45*raw['nn_shr']
    pp=.55*raw['panel_pool']+.45*raw['panel_slow']
    growth=(.56*raw['hw']+.44*raw['level_pers']) if r['s']>4 else .53*raw['hw']+.47*raw['dampedets']
    robust=.51*raw.get('cp',raw['ar_median'])+.18*raw.get('hmmlocal',raw['ar_median'])+.31*raw.get('rob_shrink',raw['iidshort'])
    if r['s']==4:
        robust=.36*raw.get('hmm2',raw['ar_median'])+.29*raw.get('cp',raw['ar_median'])+.35*raw['ar_median']
    exp_=raw.get('exp_anchor',.64*gp+.36*local)
    xlearn=.55*exp_+.18*raw.get('xnn_shr',exp_)+.15*raw.get('xtab_shr',exp_)+.12*raw.get('kn_own',learn)
    return np.stack([gp,bare,arima,local,learn,pp,growth,robust,xlearn],axis=-1)

def get_all():
    d={}
    for f in ['fast','ext','arima','tab','nn','adv','gp','panel','block','analog','rob','xtab','xnn']:
        try:d.update(read(f'cv_{f}.pkl'))
        except FileNotFoundError:pass
    return d

def precalc(rs,d):
    dat={}
    ck=set(d['tabflat_shr'])&set(d['nn_shr'])
    for k,r,y,t in iterrows(rs):
        if k not in ck:continue
        raw={n:v[k] for n,v in d.items() if k in v}
        rr=r.copy();rr['y']=y
        p=collapse(raw,rr)
        q=quality(y,rr)
        dat[k]=p,q,rr,t
    return dat

def fit_one(X,W,p0,lam,biaslam,biaslim=.16,ap=.025):
    if not len(X) or not W.sum():return p0
    W=W/W.sum()
    p0=p0/p0.sum()
    C=np.log(np.arange(len(p0))+1)*0+1
    def obj(p):
        d=p-p0
        bias=p.sum()-1.
        e=X@p-1.
        y=np.sqrt(e*e+ap*ap)
        reg=lam*(d@d)
        obj=(W@y)+reg+biaslam*bias**2
        grad=(W*e/y)@X+2*lam*d+2*biaslam*bias
        return obj,grad
    con={'type':'ineq','fun':lambda x:np.array([x.sum()-(1-biaslim),1+biaslim-x.sum()]),
         'jac':lambda x:np.array([C,-C])}
    p=minimize(obj,p0,method='SLSQP',jac=True,bounds=[(0.,.87)]*len(p0),constraints=con,options={'maxiter':45,'ftol':1.e-9}).x
    return p if np.isfinite(p).all() else p0

def fit_weights(dat,rs,m,variant,lam=.09,bl=3.,ind=.0,cal='all',window=38):
    combos={}
    full=[]
    sg=defaultdict(list)
    si=defaultdict(list)
    rec=defaultdict(list)
    Wsum=defaultdict(float)
    for (i,a),(p,q,r,t) in dat.items():
        age=(a-m) if r['s']==12 else (a-m)//3
        if age<=0:continue
        L=min(len(t),age)
        v=np.isfinite(t[:L])&(t[:L]!=0)
        if not any(v):continue
        x=p[:L][v]/t[:L][v,None]
        if len(t)<r['horizon']:q0=.8
        else:q0=1.
        timing=(a-m)
        w=q0*np.exp2(-timing/(window if len(rs[i]['y'])<=100 else window*1.5))
        w*=.76 if a%12!=0 else 1.0
        if len(r['y'])<2*r['s']:w*=.50
        w*=np.ones(len(x))/r['horizon']
        rec[i].append((x,w,q,r,timing))
        Wsum[i]+=w.sum()
    for i,records in rec.items():
        for X,W,q,r,tm in records:
            W=W/Wsum[i]
            if len(records)<3:W*=.60
            full.append((X,W))
            sg[group(r)].append((X,W))
            si[i].append((X,W))
    def f(data,p0,la,cal):
        if not data:return p0
        X=np.concatenate([x for x,w in data]); W=np.concatenate([w for x,w in data])
        return fit_one(X,W,p0,la,cal)
    prior=priors(np.zeros(5),{'s':12,'y':np.zeros(100),'group':'other'},variant)
    g0=f(full,prior,lam,bl)
    for cluster in list(dict.fromkeys(group(r) for r in rs)):
        r=next(r for r in rs if group(r)==cluster)
        pg=priors(np.zeros(5),r,variant)
        pa=.80*pg+.20*g0/g0.sum()
        gg=f(sg[cluster],pa,lam*1.6,bl*1.45)
        if cal=='bias':
            gg=(gg.sum())*pa
        combos[cluster]=gg
    seriescoef={}
    if ind:
        for i,r in enumerate(rs):
            g=group(r)
            if not si[i]:continue
            f1=f(si[i],combos[g]/combos[g].sum(),lam*3.3,bl*2.2)
            seriescoef[i]=f1
    return combos,seriescoef

def compose(trained,Q,r,variant='prior',ind=0.,i=None,shrink=.68):
    w=priors(Q,r,variant)
    if trained is None:return w
    basew=priors(np.zeros(5),r,variant)
    G,I=trained;g=group(r)
    if g not in G:return w
    a=G[g]
    if i is not None and i in I:a=(1-ind)*a+ind*I[i]
    w1=np.maximum(0.,w+shrink*(a/a.sum()-basew))
    w1/=w1.sum()
    mul=1.+shrink*(a.sum()-1.)
    return w1*mul

if __name__=='__main__':
    _,rs=load()
    d=get_all()
    d['v1']=blend((.5,d['tabflat_shr']),(.3,d['nn_shr']),(.2,d['autoarima']))
    d['v2']=blend((.32,d['v1']),(.40,d['gp_s']),(.28,d['condf']))
    dat=precalc(rs,d)
    for va in ['global','prior','risk','riskx','priorx','lite']:
        d[va]={k:p@priors(q,r,va) for k,(p,q,r,t) in dat.items()}
    for va in ['prior','risk','riskx']:
        for la,bl,ind,s,cl in [(0.09,3.,0.,.68,'all'),(.09,2.2,.28,.62,'all'),(.18,7.,.28,.68,'all'),(.04,1.8,.40,.75,'all'),(.12,2.5,.4,.65,'bias')]:
            name=f'{va}_stack_{la}_{ind}_{cl}'
            d[name]={}
            for m in OFFSETS:
                model=fit_weights(dat,rs,m,va,la,bl,ind,cl)
                for k,(p,q,r,t) in dat.items():
                    if k[1]!=m:continue
                    w=compose(model,q,r,va,ind,k[0],s)
                    d[name][k]=p@w
    cand=[n for n in d if ('stack' in n or n in ['baseline','v1','v2','prior','risk','riskx','priorx','global','lite'])]
    bench(rs,d,cand,True)
    for name in ['v2','risk','risk_stack_0.09_0.0_all','risk_stack_0.12_0.4_bias']:
        z=bench(rs,d,[name])
        print(name, 'series',[(r['series_id'][-2:],round(z[name][1][i],2)) for i,r in enumerate(rs) if i in z[name][1]])
    export('cv_cal.pkl',{n:d[n] for n in cand})
