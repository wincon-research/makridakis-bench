import numpy as np
from scipy.linalg import solve
from statmodel import top_forecast,reconcile
from calstat import predict as calendar_forecast

def normalized_blend(items):
    z=sum(w for w,p in items if p is not None)
    return sum((w/z)*p for w,p in items if p is not None)

def soft_reconcile(d,b,top,weight=1.,groups=None,expo=.83,scheme=0,correlation=None,row_scale=None):
    n=top.shape[0]
    A=d.mat[:n]
    marg=A@b
    t=np.clip(top,.31*marg,2.25*marg+1.)
    if groups is None:
        if scheme==0: groups=[.60,.58,.55,.40,.66,.35,.33,.30,.46]
        elif scheme==1: groups=[.80,.72,.72,.44,.65,.40,.40,.34,.30]
        elif scheme==2: groups=[.70,.56,.52,.35,.85,.36,.72,.31,.55]
        elif scheme==3: groups=[.40,.34,.27,.32,.72,.40,.69,.48,.75]
        elif scheme==4: groups=[.90,.60,.75,.35,.50,.33,.41,.62,.47]
    down=np.array([groups[j] for j in range(9) for _ in range(d.bounds[j],d.bounds[j+1])],np.float64)/max(weight,1e-6)
    D=(np.maximum(b.mean(1),.015)**expo).astype(np.float64)
    # Do not allocate corrections to entirely inactive bottom series.
    D *= b.mean(1)>0
    scaled=A.multiply(D)
    AD=A@D
    C=(scaled @ A.T).toarray()
    uncertainty=np.maximum(AD*down,.0001)
    if row_scale is not None:
        uncertainty*=row_scale
    if correlation is None:
        C[np.diag_indices(len(C))]+=uncertainty
    else:
        su=uncertainty**.5
        C+=correlation*su[:,None]*su[None,:]
    grad=solve(C,(t-marg).astype(np.float64),assume_a='pos',check_finite=False)
    out=b+(A.T@grad)*D[:,None]
    out=np.minimum(2.75*b+.02,np.maximum(.15*b,out))
    # Clipping has negligible effect in aggregates, but enforce real availability from the original bottom forecast.
    return np.where(b>0,out,0).astype(np.float32)

def combine_top(d,models,setting=0):
    if setting==0:
        weights={'top1':.43,'top2':.08,'cs0':.10,'cs1':.08,'cs2':.03,'cs3':.13,'agg':.15}
    elif setting==1:
        weights={'top1':.42,'top2':.11,'cs0':.14,'cs1':.09,'cs2':.05,'cs3':.19}
    elif setting==2:
        weights={'top1':.22,'top2':.06,'cs0':.12,'cs1':.11,'cs2':.08,'cs3':.16,'agg':.25}
    elif setting==3:
        weights={'top1':.55,'top2':.14,'cs0':.08,'cs1':.06,'cs2':.02,'cs3':.04,'agg':.11}
    else:
        weights={'top1':.12,'top2':.04,'cs0':.22,'cs1':.15,'cs2':.10,'cs3':.17,'agg':.20}
    return normalized_blend([(w,models.get(name)) for name,w in weights.items()])

def load_top(d,c,setting=0,agg=None):
    p1,p2=top_forecast(d,c,d.h)
    models=dict(top1=p1,top2=p2,agg=agg)
    for k in range(4):models['cs'+str(k)]=calendar_forecast(d,c,k)
    return combine_top(d,models,setting)

def sku_adjust(d,bottom,sku,weights=(.30,.30),restore=7.0):
    """Shrink item and region-item totals toward independently trained SKU forecasts."""
    out=bottom.copy()
    rhs=[]
    for j,alpha in zip([9,10],weights):
        if alpha<=0:continue
        l,u=d.bounds[j:j+2]
        a=d.mat[l:u]
        q0=a@bottom
        px=sku[l-d.bounds[9]:u-d.bounds[9]]
        p=np.clip(px,.30*q0,2.05*q0+.12)
        q=q0+alpha*(p-q0)
        rhs.append((a,q,d.group[j]))
    for _ in range(2):
        for a,q,g in reversed(rhs):
            rt=(q/np.maximum(.001,a@out)).clip(.38,2.08)
            out*=rt[g]**.68
    upper=d.mat[:d.bounds[9]]@bottom
    return soft_reconcile(d,out,upper,weight=restore)

def component_blend(top,ws_l,ws_s,period,reference=None):
    if reference is None:reference=top['v1']
    n,h=reference.shape
    period=int(period) if period and h%int(period)==0 else h
    def get(name):
        return top.get(name,reference).reshape(n,h//period,period)
    mu=normalized_blend([(w,get(k).mean(-1,keepdims=True)) for k,w in ws_l.items()])
    sh=[]
    for k,w in ws_s.items():
        p=get(k)
        sh.append((w,p/np.maximum(.0001,p.mean(-1,keepdims=True))))
    return (mu*normalized_blend(sh)).reshape(n,h)
