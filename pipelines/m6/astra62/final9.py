import numpy as np
from evaluate import balance
def premium(p,s):
    get=lambda k:.58*s[k[0]+'42'+k[1:]]+.42*s[k[0]+'126'+k[1:]]
    m=-.037*get('mskew')+.02*get('mcross')-.018*get('mbreadth')+.012*get('bco_trend')
    return balance(p*np.exp(m[...,None]*(np.arange(5)-2)))
def run():
    from micromix import mix
    from temporal import ev
    a=np.load('/tmp/prev8.npz');ts=a['ts'];p=a['p'];w=a['w'];fw=a['fw'];Y=a['Y'];V=a['V'];C=a['C'];s=np.load('/tmp/micro9.npz');D=s['w'][np.searchsorted(s['ts'],ts)];idx=np.searchsorted(np.load('/tmp/data.npz')['ts'],ts);sec={k:v[idx] for k,v in np.load('/tmp/reg9.npz').items()};P=[];W=[]
    for i in range(len(ts)):
        pp,ww=mix(p[i],w[i],V[i],C[i],D[i,0],D[i,2],0);P.append(pp);W.append(ww)
    P=premium(np.stack(P),sec);W=np.stack(W);print(ev(P,W,Y,fw,ts),len(ts));rr=np.log1p(np.einsum('tij,tj->ti',fw,W));print([round(rr[i::7].sum()/rr[i::7].std(ddof=1),2) for i in range(7)])
    np.savez('/tmp/prev9.npz',p=P,w=W,Y=Y,ts=ts,fw=fw,V=V,C=C)
if __name__=='__main__':run()
