import numpy as np
from harness import group
from pooled_season import shape_params

def shift_shapes(rs,ps,strength=.28,scheme='sales'):
    P={}
    hist={}
    for i,r in enumerate(rs):
        if i not in ps or r['s']!=12:continue
        g=group(r)
        if g!='pharma-sales' and (scheme=='sales' or g not in ['paper-eu','controls','automotive']):continue
        s=r['s']; y=r['y'];n=min(len(y)//s,5)
        if n<3 or np.any(y<=0) or not np.isfinite(y).all():continue
        X=np.log(y[-n*s:]).reshape(n,s)
        # Separate secular trend from phase drift.
        u=(np.arange(s)-.5*(s-1))/s
        gr=np.median(X[-1]-X[-2])
        X=X-u*np.clip(gr,-.55,.65)
        W=X-np.mean(X,axis=1,keepdims=True)
        l=W[-1];late=W[-2];old=np.mean(W[:-2],axis=0)
        delta=l-.66*late-.34*old
        older=late-old
        if np.std(l)<.04 or np.std(l)>1.5:continue
        hist[i]=(l,delta,older,gr,float(np.corrcoef(l,late)[0,1]),g)
    for i,p in ps.items():
        P[i]=p
        if i not in hist:continue
        x,d,o,g0,re,g=hist[i]
        if not np.isfinite(re) or re<.27 or not np.all(p>0):continue
        h=len(p);s=len(x)
        ng=min(s,h-s)
        t=np.log(p[:s])
        sl=(.8*np.median(np.log(p[s:s+ng]/p[:ng]))+.2*g0) if ng>0 else g0*.8
        u=(np.arange(s)-.5*(s-1))/s
        t=t-u*sl;t=t-t.mean()
        cand=[];w=[];old=[]
        for j,(a,b,c,_,oth,g1) in hist.items():
            if i==j or g1!=g or not np.isfinite(oth):continue
            co=np.corrcoef(a,x)[0,1]
            if co>.60:
                cand.append(b);w.append((co-.55)**2*(.4+.6*max(0,oth)));old.append(c)
        avg=np.average(cand,axis=0,weights=w) if len(cand) else d
        avg0=np.average(old,axis=0,weights=w) if len(old) else o
        w0=.27+.73*(d*avg>0)
        if len(cand)<1:w0*=.65
        raw=.69*(x-t)+.31*(.55*d+.45*avg)
        raw*=w0*(.64+.36*(avg*avg0>0))
        raw=np.clip(raw,-.26,.26)
        raw=raw-raw.mean()
        P[i]=p*np.exp(strength*raw[np.arange(h)%s]*np.clip(.6+.4*re,.6,.97))
    return P

if __name__=='__main__':
    from harness import *
    _,rs=load();b=read('cv_mixturefinal.pkl')['deployed']
    d={'v7':b}
    for sc in ['sales','all']:
        for w in [.18,.32,.50,.66]:
            q={}
            for m in OFFSETS:
                rs0=[dict(r,y=cut(r,m)[0]) for r in rs]
                ps={i:p for (i,a),p in b.items() if a==m}
                for i,p in shift_shapes(rs0,ps,w,sc).items():q[i,m]=p
            d[f'{sc}_{w}']=q
    bench(rs,d,print_detail=True);export('cv_shift.pkl',d)
