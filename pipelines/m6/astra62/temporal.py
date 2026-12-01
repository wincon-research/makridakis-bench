import numpy as np
from evaluate import balance,rps
def pool(p,w,ph,wh,v,c,ap=.3,aw=.3):
    # log probability pooling. Interpolate the previous signal after normalizing to today's risk budget
    norm=lambda x:x/np.sum(abs(x)).clip(1e-10)
    cv=(.94*c+.06*np.eye(len(c)))*np.outer(v,v);sd=lambda x:max(1e-12,x@cv@x)**.5
    wx=w*(1-aw)+wh*(aw*sd(w)/sd(wh));wx=norm(wx)*abs(w).sum()
    P=balance(np.exp((1-ap)*np.log(p.clip(.001,1))+ap*np.log(ph.clip(.001,1))))
    return P,wx
def ev(P,W,Y,fw,ts):
    p=balance(np.where(np.isfinite(Y)[...,None],P,np.nan));rr=np.log1p(np.einsum('tod,td->to',fw,W));e=[(ts>=l)&(ts<h) for l,h in [(480,690),(690,900),(900,1080),(1080,9999),(480,9999)]]
    return [round(rps(p[j],Y[j]),6) for j in e],[round(q.mean()/q.std()*16,3) for j in e for q in [rr[j]]]
def run():
    z=np.load('/tmp/prev4.npz');ts=z['ts'];p=z['p'];w=z['w'];N=len(w);Y=z['Y'];V=z['V'];C=z['C'];fw=z['fw']
    for k in (1,3,7):
        for a in (-.25,.25,.5,1):
            P=[];W=[]
            for i in range(N):
                j=max(0,i-k);pp,ww=pool(p[i],w[i],p[j],w[j],V[i],C[i],a,a);P.append(pp);W.append(ww)
            print(k,a,*ev(np.stack(P),np.stack(W),Y,fw,ts),flush=True)
if __name__=='__main__':run()
