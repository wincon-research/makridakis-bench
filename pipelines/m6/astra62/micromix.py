import numpy as np
from evaluate import balance
def mix(p,w,v,c,wr,wg,mode=0):
    cv=(.94*c+.06*np.eye(len(v)))*np.outer(v,v);risk=lambda x:max(1e-15,x@cv@x)**.5
    g=wg/risk(wg);r=wr/risk(wr)
    if mode==0:sw=g*.75+r*.25
    elif mode==1:sw=g-.55*r
    elif mode==2:sw=(g*.70+r*.30)*(.35+.65*(g*r>0))
    elif mode==3:sw=g-r*(g@cv@r)
    sw/=risk(sw);v1=cv@sw;rs=(cv.diagonal()+cv.mean()-2*cv.mean(1)).clip(1e-9)**.5
    view=(v1-v1.mean())/rs
    wx=w+.11*risk(w)*sw
    return balance(p*np.exp(np.arange(-2,3)*.055*view[:,None])),wx*abs(w).sum()/abs(wx).sum()
def run():
    from temporal import ev
    import pandas as pd
    a=np.load('/tmp/prev8.npz');ts=a['ts'];p=a['p'];w=a['w'];fw=a['fw'];Y=a['Y'];V=a['V'];C=a['C'];s=np.load('/tmp/micro9.npz');D=s['w'][np.searchsorted(s['ts'],ts)];d=pd.read_csv('/task/prices.csv',index_col=0).index;F=pd.DatetimeIndex(d[ts]).dayofweek==4
    for mode in range(4):
        O=[];P=[]
        for i in range(len(ts)):
            pp,ww=mix(p[i],w[i],V[i],C[i],D[i,0],D[i,2],mode);O.append(ww);P.append(pp)
        rr=np.log1p(np.einsum('tij,tj->ti',fw,np.stack(O)));print(mode,ev(np.stack(P),np.stack(O),Y,fw,ts),'Friday SR',rr[F].mean()/rr[F].std()*16,'IR',[round(rr[j::7].sum()/rr[j::7].std(ddof=1),2) for j in range(7)])
if __name__=='__main__':run()
