import numpy as np
from scipy.ndimage import median_filter
from adv import decomp, wtmedian, robust_line
from stat_core import logscale, hubavg

S_NAMES=['shape','shape_fast','shape_still','shape_pers','shape_dec','shape_long','shape_bank','shape_hi','shape_quant','shape_taper','shape_new','shape_year']
B_NAMES=['burst','burst_rob','burst_slow','burst_fast','burst_trend','burst_guard','burst_low','burst0','burst_shift']

def projection(y,s,h,names=S_NAMES):
    z,inv,pos=logscale(y)
    n=len(z)
    if n<max(8,s+1):return {nm:np.repeat(y[-1],h) for nm in names}
    se,x,sm,rel,am,sc=decomp(z,s,2.1,8)
    t=np.arange(-n+1,1)
    phase=(t-1)%s
    years=(t-1)//s
    uniq=np.unique(years)
    ph=np.arange(h)%s
    from0=z[-s:]
    wx=np.exp2(t/(s*2.1))
    dlast=z[s:]-z[:-s]
    wnd=min(len(dlast),s);d0=dlast[-wnd:]
    yy=hubavg(d0,np.exp2(np.arange(-wnd+1,1)/(s*1.3))) if wnd else 0.
    asig=max(.018,1.4826*np.median(abs(d0-np.median(d0))),.55*np.std(d0))
    d2=dlast[-2*s:-s]
    older=hubavg(d2,np.ones(len(d2))) if len(d2)>2 else yy
    d3=dlast[-min(len(dlast),5*s):]
    long=hubavg(d3,np.exp2(np.arange(-len(d3)+1,1)/(s*2.5)))
    mloc=min(n,max(6,int(s*1.35)))
    a0,b0,no=robust_line(x[-mloc:],np.exp2(t[-mloc:]/(s*.82)))
    a1,b1,n1=robust_line(x[-min(n,4*s):])
    shape_drv=.64*yy+.21*b0*s+.15*long
    se_c=[]
    for sea_kind in ['default','sharp','rec','smooth']:
        lam={'default':1.65,'sharp':2.10,'rec':.85,'smooth':4.}[sea_kind]
        yy0=shape_drv if sea_kind!='sharp' else (.65*shape_drv+.35*long)
        wshape=np.exp2(t/(s*lam))
        s0=se.copy()
        for _ in range(4):
            ilv=np.zeros(len(uniq))
            for j,u in enumerate(uniq):
                jj=years==u
                rr=z[jj]-s0[phase[jj]]-yy0*((phase[jj]-(s-1)*.5)/s)
                ilv[j]=hubavg(rr,np.ones(len(rr))) if len(rr)>=5 else rr.mean()
            adj=z-ilv[years-uniq[0]]-yy0*((phase-(s-1)*.5)/s)
            vals=[]
            for j in range(s):
                ok=phase==j
                a=adj[ok]
                w=wshape[ok]
                z0=hubavg(a,w) if len(a)>2 else np.average(a,weights=w)
                med=wtmedian(a,w)
                if sea_kind=='sharp':
                    v=wtmedian(a,w*np.exp(-.55*np.clip(a-med,-2.0,2.0)))
                else:v=.65*z0+.35*med
                vals.append(v)
            s0=np.array(vals);s0-=s0.mean()
            amp=np.clip(.32+.66*rel,0.,.98) if sea_kind!='sharp' else np.clip(.45+.57*rel,0.,1.)
            s0=amp*s0+(1-amp)*se
        se_c.append((s0,adj,s0[phase],ilv))
    out={}
    for nm in names:
        q={'shape_hi':1,'shape_new':2,'shape_long':3,'shape_still':3,'shape_bank':1,'shape_quant':1,'shape_year':2}.get(nm,0)
        s0,adj,desea,byyr=se_c[q]
        xx=z-desea
        rec=xx[-min(n,max(3,round(.46*s))):]
        aq,bq,sq=robust_line(xx[-min(n,round(s*1.16)):],np.exp2(t[-min(n,round(s*1.16)):]/(s*.72)))
        aq2,bq2,sq2=robust_line(xx[-min(n,round(s*2.0)):],np.exp2(t[-min(n,round(s*2.0)):]/(s*1.25)))
        med_q=hubavg(rec,np.exp2(np.arange(-len(rec)+1,1)/(s*.40))) if len(rec)>=3 else rec.mean()
        dz=xx[s:]-xx[:-s]
        short=hubavg(dz[-max(2,s//2):],np.ones(min(len(dz),max(2,s//2)))) if len(dz) else bq*s
        ds_t=.47*yy+.21*bq*s+.15*bq2*s+.10*older+.07*long
        if nm in ['shape_still','shape_bank']:ds_t*=.23 if nm=='shape_still' else .41
        if nm=='shape_pers':ds_t=.6*yy+.20*bq*s+.10*bq2*s+.10*long
        if nm=='shape_fast':ds_t=.36*short+.26*bq*s+.27*yy+.11*bq2*s
        if nm=='shape_dec':
            dec=np.clip(1.0 - max(0.,older-yy)/(.14+max(abs(older),.045)),.21,1.0)
            ds_t=ds_t*dec
        if nm=='shape_taper':ds_t=.42*yy+.26*short+.18*bq*s+.14*bq2*s
        if nm=='shape_quant':ds_t=.54*yy+.22*short+.16*bq*s+.08*long
        if s<=4:
            ds_t=.67*ds_t+.33*bq*s
        ds_t=np.clip(ds_t,-.78,.8)
        level0=hubavg(xx[-s:]-ds_t*t[-s:]/s,np.exp2(t[-s:]/(s*.94)))
        last_block=byyr[-1]+ds_t*.42
        center=.32*level0+.40*med_q+.16*aq+.12*aq2
        if nm=='shape_fast':center=.62*med_q+.15*aq+.23*level0
        if nm in ['shape_still','shape_bank']: center=.58*med_q+.28*level0+.14*aq2
        if nm=='shape_pers':center=.38*level0+.25*med_q+.14*aq+.23*last_block
        if nm=='shape_year':center=.64*last_block+.26*level0+.10*med_q
        tstep=np.arange(1,h+1)/s
        hl=.75 if nm not in ['shape_pers','shape_year'] else 1.6
        ph0=s0[ph]
        err=adj-s0[phase]
        for j in range(h):
            ok=(phase==ph[j])
            if ok.sum()>1:
                r=err[ok]
                g=np.exp2(t[ok]/(s*.95))
                vr=np.average(np.minimum((r-np.average(r,weights=g))**2,.6),weights=g)
                drp=r[-1]*.55+np.average(r,weights=g)*.45
                wc={'shape_quant':.36,'shape_new':.43,'shape_hi':.37,'shape_year':.34}.get(nm,.18)
                # Only the repeatable part of an annual shape is carried over.
                ph0[j]+=wc*np.clip((.36+.64*rel)*drp,-.24,.24)
                ph0[j]-=.35*vr if nm!='shape_quant' else .8*vr
        tilt=.8 if nm!='shape_quant' else 1.2
        p=center+ds_t*hl*(1-np.exp2(-tstep/hl))/np.log(2.)+ph0-(tilt*sc**2 if pos else 0)
        out[nm]=inv(p)
    return out

def sporadic(y,s,h,names=B_NAMES):
    z,inv,pos=logscale(y)
    n=len(z);t=np.arange(-n+1,1)
    ss,x,sm,rel,ast,sc=decomp(z,s,3.0)
    k=min(n,max(4,int(s*.66)))
    y0=x[-k:]
    old=x[-min(4*s,n):-k]
    med0=np.median(y0)
    med1=np.median(old) if len(old)>3 else med0
    recent=1.48*np.median(abs(y0-med0))
    gl=max(.035,1.48*np.median(abs(x-np.median(x))),.55*np.std(x))
    dd=np.diff(x[-min(n,2*s):])
    relat=max(.02,1.48*np.median(abs(dd-np.median(dd)))) if len(dd) else .08
    if n>2*s:
        lag=x[s:]-x[:-s]
        g=np.median(lag[-s:])
    else:g=0.
    out={}
    for name in names:
        hl={'burst':.68,'burst_rob':.75,'burst_slow':1.62,'burst_fast':.30,'burst_trend':.57,'burst_guard':.92,'burst_low':.71,'burst0':.80,'burst_shift':.49}[name]
        w0=np.exp2(t/(s*hl))
        tilt=.91 if name not in ['burst_slow','burst_low','burst0','burst_rob'] else {'burst_slow':.91,'burst_low':1.33,'burst0':.0,'burst_rob':.72}[name]
        r=x-np.median(x)
        if name in ['burst_guard','burst_rob','burst_shift']:
            # Extreme relative errors rarely imply steady hazards; taper
            # isolated shocks further in the historical, lower-weight tail.
            w0*=np.where(np.abs(r)>2.7*gl,.42,1.)
        if name=='burst_shift':
            mn0=np.median(x[-min(n,s):])
            sig0=max(.08,1.48*np.median(abs(x[-min(n,s):]-mn0)))
            w0*=np.exp(-.30*np.minimum(10.,((x-mn0)/(sig0+recent+.07))**2))
        phase=(t-1)%s
        wt=w0*np.exp(-tilt*np.clip(r,-2.1,2.1))
        m0=wtmedian(x,wt)
        f=0.
        if name in ['burst_trend','burst_shift','burst_fast']:
            f=np.clip(.33*(med0-med1)+.14*g,-.37,.31)
        if name=='burst_guard':f=np.clip(.25*(med0-med1),-.22,.1)
        # Scale seasonal information with repeatability and preserve enough
        # mass on the unconditional level for intermittent-order series.
        sh=.22+.28*rel
        if name=='burst_rob':sh=.19+.42*rel
        p=[]
        for j in range(h):
            exp_r=m0+f*(1-np.exp2(-(j+1)/(s*.88)))
            p_m=wtmedian(x,wt*(1+rel*1.8*(phase==j%s)))
            a=sh*ss[j%s]+.48*(p_m-m0)
            p.append(exp_r+a)
        out[name]=inv(np.array(p))
    return out

if __name__=='__main__':
    from concurrent.futures import ProcessPoolExecutor
    from collections import defaultdict
    from harness import *
    def worker(case):
        k,r,y,t=case
        return k,{**projection(y,r['s'],r['horizon']), **sporadic(y,r['s'],r['horizon'])}
    _,rs=load();D=defaultdict(dict)
    with ProcessPoolExecutor(3) as pool:
        for k,t in pool.map(worker,iterrows(rs),chunksize=10):
            for name,p in t.items():D[name][k]=p
    export('cv_shape.pkl',dict(D));bench(rs,D,print_detail=True)
