import numpy as np
from validate import *
from active import trailing_probs

def knn_features(d, ix):
    v=vol(d,ix,'blend')
    a=np.log(v/np.median(v,axis=1,keepdims=True))
    sd1=fill_cs(columns(d,['erv10'],ix)[...,0])
    sd2=fill_cs(columns(d,['erv90'],ix)[...,0])
    rv=np.log(np.maximum(1e-5,sd1)/np.maximum(1e-5,sd2))
    z=np.nan_to_num(columns(d,['beta120_q','b_orth_sd120_q','p60_q','rmom20_q','con_q','mvr','mbr','market20','market60','mstd60','ddm'],ix))
    s=(z[...,9]*np.sqrt(30)+.009)
    fa=np.stack([a*3,rv*2,z[...,0],z[...,1],z[...,2],z[...,3],z[...,4]],axis=-1)
    fb=np.stack([(z[...,7]/s).clip(-2.5,2.5),(z[...,8]/s*.7).clip(-2.5,2.5), (z[...,10]/s).clip(-2.,0), np.log(np.maximum(z[...,5],.1))*2, 4*(z[...,6]-.5)],axis=-1).mean(1)
    return fa,fb

def rank_knn(d,ix,base,ax,rx,hw=550,pars=None):
    if pars is None:pars=([.5,.20,.2,.2,0,0,0],[0,0,0,0,0])
    a,b=pars
    a=np.array(a);b=np.array(b)
    ans=[]
    for t,p in zip(ix,base):
        j=np.arange(max(60,t-1300),t-H+1)
        k=d['c'][j]
        w=2.**((j-j[-1])/hw)
        m1=((ax[j]-ax[t])**2@a)*.5
        m2=((rx[j]-rx[t])**2@b)*.5
        ka=.2+.8*np.exp(-m1)
        kb=.22+.78*np.exp(-m2)
        w=w[:,None]*ka*kb[:,None]
        ct=np.stack([np.sum(w*(k==i),axis=0) for i in range(5)],axis=-1)
        ff=(ct+p*14)/(ct.sum(-1,keepdims=True)+14)
        ans.append(ff)
    return balance(np.stack(ans))

if __name__=='__main__':
    d=dict(np.load('/tmp/panel0.npz'));T=len(d['x'])
    ix=np.concatenate([va for _,va in datesplits(T)]); x,y=knn_features(d,np.arange(T))
    v=vol(d,ix,'blend');base=base_probability(0*v,v)
    s=np.load('/tmp/sim.npz');nn=np.load('/tmp/nn_vol.npz');tr=np.load('/tmp/tree_vol.npz')
    ens=.72*(.28*base+.30*s['emp1100_0.2']+.23*tr['50']+.19*nn['10'])+.28*trailing_probs(d,ix,base)
    aux=[([0]*7,[0]*5,750),
         ([.55,.23,.2,.2,0,0,.1],[0]*5,750),
         ([.55,.23,.2,.2,0,0,.1],[.25,.25,.2,.1,.22],750),
         ([.35,.28,.15,.15,.18,.09,.15],[.25,.23,.2,.18,.22],730),
         ([.25,.2,.2,.2,.1,.10,.15],[.6,.35,.32,.3,.32],640),
         ([.35,.28,.15,.15,.18,.09,.15],[.25,.23,.2,.18,.22],150),
         ([.35,.28,.15,.15,.18,.09,.15],[.25,.23,.2,.18,.22],450),
         ([.35,.28,.15,.15,.18,.09,.15],[.25,.23,.2,.18,.22],2200),
         ([.05,0,0,0,0,0,0],[.4,.4,.12,.3,.32],950),
         ([.11,.11,.06,.06,.03,.03,.03],[.09,.09,.05,.05,.07],750)]
    report_prob(d,ix,ens,'Inc')
    out={}
    for i,(a,b,hw) in enumerate(aux):
        q=rank_knn(d,ix,base,x,y,hw,(a,b))
        out[str(i)]=q
        report_prob(d,ix,q,f'KNN {i}')
        for z in (.18,.38,.56):
            report_prob(d,ix,(1-z)*ens+z*q,f'KNN E {i} {z}')
            sym=.5*(q+q[...,::-1])
            sym0=.5*(ens+ens[...,::-1])
            pg=balance(np.maximum((1-z)*sym0+z*sym+ens-sym0,1e-6))
            report_prob(d,ix,pg,f'KNN sym {i} {z}')
    np.savez('/tmp/ordinal_knn.npz',ix=ix,**out)

def cautious_update(d, ix, base, hist, ensemble):
    xx,yy=knn_features(d,np.arange(len(d['logp'])))
    sym=.50*(ensemble+ensemble[...,::-1])
    asym=.50*(ensemble-ensemble[...,::-1])
    k1=rank_knn(d,ix,base,xx,yy,750,([.55,.23,.2,.2,0,0,.1],[0.]*5))
    k2=rank_knn(d,ix,base,xx,yy,750,([.55,.23,.2,.2,0,0,.1],[.25,.25,.2,.1,.22]))
    q=.5*(k1+k2)
    new_sym=.50*(q+q[...,::-1])
    hist_asym=.5*(hist-hist[...,::-1])
    return balance(np.maximum(.75*sym+.25*new_sym+.87*asym+.13*hist_asym,1e-7))
