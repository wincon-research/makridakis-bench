import numpy as np
from evaluate import balance
from reliability11 import scores
from agreement11 import confidence
from jointinverse import inverse
def update(p,w,v,c,s,g,D):
    pp=balance(p*np.exp((-.12*s['drag']-.17*s['skew']-.15*g[...,None]*s['odd']).clip(-1,1)))
    r=np.sqrt(max(1e-15,(w*v)@c@(w*v)));ww=w+r*(D@np.array([.14,.085,.09]))
    return pp,ww*abs(w).sum()/abs(ww).sum()
def forecast(hist,t,h,p,w,v,c):
    s=scores(p,v,c);g=confidence(hist,t,p,v,c);D,_=inverse(hist,t,p,v,c,h)
    return update(p,w,v,c,s,g,D)
def run():
    import json
    from temporal import ev
    a=np.load('/tmp/prev10.npz');ts=a['ts'];P=a['p'];W=a['w'];V=a['V'];C=a['C'];Y=a['Y'];fw=a['fw'];b=np.load('/tmp/joint11.npz');D=b['D'];G=np.load('/tmp/agr11.npy');s=dict(np.load('/tmp/rel11.npz'));A=[];B=[]
    for i in range(len(ts)):
        pp,ww=update(P[i],W[i],V[i],C[i],{k:v[i] for k,v in s.items()},G[i],D[i]);A.append(pp);B.append(ww)
    E=ev(np.stack(A),np.stack(B),Y,fw,ts);rr=np.log1p(np.einsum('tij,tj->ti',fw,np.stack(B)));ir=np.array([rr[k::7].sum()/rr[k::7].std(ddof=1) for k in range(7)]);print(E,ir)
    d=json.load(open('method.json'));d['origin_11_update']='Regularized inversion of simulated joint cross-asset ordinal outcomes into conditional payoff views. Added a small risk allocation to these views and to the arithmetic-versus-geometric return adjustment. Tempered the nonmonotone component of directional log odds. Rejected a fitted RPS recalibration layer that degraded walk-forward scores.';d['validation'].update(approx_rps=float(E[0][-1]),annualized_sharpe_staggered=float(E[1][-1]),nonoverlapping_ir_median=round(float(np.median(ir)),2),nonoverlapping_ir_range=[round(float(i),2) for i in (ir.min(),ir.max())]);json.dump(d,open('method.json','w'),indent=2)
if __name__=='__main__':run()
