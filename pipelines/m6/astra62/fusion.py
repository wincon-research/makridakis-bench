import numpy as np
from pathlib import Path
from learn import inputs,treeformat
from evaluate import balance
from portfolio import signals,portmap
from scipy.special import softmax,expit
ROOT=Path(__file__).resolve().parent
def fitted(f,n,d):
    import lightgbm as lgb
    X=inputs(f,n)
    tree=treeformat(np.stack([lgb.Booster(model_file=str(ROOT/('tree%d.txt'%k))).predict(X,num_iteration=65,num_threads=1) for k in range(4)],-1))
    z=np.load(ROOT/'mlp.npz');u=np.clip((X-z['mean'])/z['st'],-4,4);prior=(d['mc']+d['hist'])/2;net=[]
    for seed in (3,22,41):
        get=lambda k:z[str(seed)+k];h=u@get('1.weight').T+get('1.bias')
        h=(h-h.mean(1,keepdims=True))/np.sqrt(h.var(1,keepdims=True)+1e-5)*get('2.weight')+get('2.bias')
        net.append(softmax(np.log(prior.clip(.004,1))+(h*expit(h))@get('5.weight').T+get('5.bias'),-1))
    return tree,np.mean(net,0)
def alloc(f,n,d):
    s=signals(f,n,d); cf=dict(arlog=.26,risk=.35,unm1260=.14,z126=.27,peer10=-.28,factor21=.22,res1=-.13)
    a=np.stack([s[k] for k in cf],1)
    w=np.mean([portmap(a,d,shrink=sh) for sh in [.05,.3,.75]],axis=0)@np.array(list(cf.values()))
    return w*np.clip(.55/np.abs(w).sum(),.25/np.abs(w).sum(),1/np.abs(w).sum())
def _core_forecast(p,h,details=False):
    import lightgbm as lgb
    from features import History
    from augmented import Xb
    from structural import sims
    from statarb import construct
    from premia import calc as pr
    from macro import calc as mac
    from mixval import mixed,norm
    hist=History(p);t=len(p)-1; f,n,d=hist.slice(t,h);tree,net=fitted(f,n,d)
    q=sims(hist,t,f,n,d,h,rep=1536)
    b=.88*(q['b5pri']+q['gpri'])/2+.12*d['hist']
    xx=Xb(f,n,b,'reduced');aug=treeformat(b.cumsum(-1)[:,:4]+np.stack([lgb.Booster(model_file=str(ROOT/f'augtree{k}.lgb')).predict(xx,num_threads=1) for k in range(4)],-1))
    prob=.18*d['hist']+.16*net+.12*tree+.08*aug+.12*q['gpri']+.24*q['b5pri']+.1*q['b20pri']
    arb=construct(hist,t,d);prm=pr(hist,t,d);macro=mac(hist,t,d)
    mix=lambda a,ks:np.mean([norm(a[k]) for k in ks],0)
    s=dict(orig=alloc(f,n,d),pairs=mix(arb,['peers504_21_1','peers504_63_1','pair504_21_1']),
           carry=mix(prm,['blend0.04','man0.25','risk2000_3']),trend=mix(prm,['eigen63_2','risk63_2','peers63_3']),
           macro=mix(macro,['4_base_inv','9_base_inv','4_tact_inv','9_short_inv']),par=mix(prm,['risk0.25','risk0.04']))
    from leadlag import calc as leadcalc
    lk,lw,lmu=leadcalc(hist,t,d)
    s['lead']=mix(dict(zip(lk,lw.T)),['1_1_smooth_top','1_1_reg_top','1_3_smooth_top','5_5_reg_ridge'])
    cf=dict(orig=.25,pairs=.20,carry=.16,trend=.14,macro=.17,par=.08,lead=.25)
    from evidence import tilt
    from factorboot import samples
    from relative import Relative
    lead=np.mean([lmu[k] for k in ('1_1_smooth_top','1_1_reg_top','1_3_smooth_top')],0)
    from adaptmix import adapt
    from jumpalpha import calc as breadthcalc
    jk,jw=breadthcalc(hist,t,d)
    s['breadth']=mix(dict(zip(jk,jw.T)),['rel126cnt','rel252smooth','raw63cnt','rel126smooth','raw126cnt','rel63cnt','rel252cnt','raw126smooth'])
    cf['breadth']=.16
    w=adapt(s,cf,d['v'],d['cor'],hist,t,lead,'corr')
    views=tilt({k:v for k,v in s.items() if k!='breadth'},d['v'],d['cor'],lead,h)
    factor=samples(hist,t,{**d,'tilts':views},h,rep=2304)
    factor2=samples(hist,t,d,h,rep=1536)
    rel=Relative(hist,'mean').forecast(t,d,h,rep=1024)['history']
    prob=.24*prob+.36*factor['both']+.16*factor['BLstrong']+.10*factor2['5prem']+.08*factor2['1rev']+.06*rel
    from pathsignal import overlay
    pp,ww=overlay(hist,t,d,prob,w)
    from factorcap import control
    ww=control(hist,t,d['v'],d['cor'],ww,.32)
    from conditional import conditional
    pp,ww=conditional(hist,t,d,pp,ww,h)
    from variancelearn import inferred
    from score3 import cal
    vf=inferred(hist,t,d)
    pp=cal(pp,vf,.45)
    volshift=np.nanmedian(f[:,list(n).index('vs10')])
    confidence=np.mean(np.abs(pp@(np.arange(5)-2)))
    gross=np.abs(ww).sum()
    mult=np.clip(.92-.43*np.tanh(2*volshift)+.14*np.tanh(8*(confidence-.13)),.25/gross,1/gross)
    from dynamichedge import Dynamic
    from peererror import Peers
    from lastoverlay import last
    pp,ww=last(pp,ww*mult,d['v'],d['cor'],Dynamic(hist).weights(t,d),Peers(hist,h).score(t))
    return (pp,ww,hist,d) if details else (pp,ww)
def forecast(p,h):
    from eventphase import Phase
    from final5 import top
    from breadthguard import state
    pp,w,hist,d=_core_forecast(p,h,True)
    _,oldw=_core_forecast(p.iloc[:-3],h)
    t=len(p)-1;sc=Phase(hist,p.index).calc(t,h);st=state(hist,t,d)
    pp,w=top(pp,w,oldw,sc,d['v'],d['cor'],st,True)
    from tailhedge import hedge
    g=hedge(hist,t,d['v'],d['cor'],w)
    ww=w+.085*(g['1gain']-g['1loss'])
    ww*=abs(w).sum()/abs(ww).sum()
    from riskpremium import views
    from validate6 import update
    pp=update(pp,views(hist,t,d['v'],d['cor']))
    from sleeveblend import update as mix_sleeves, banknow
    from jumpunc import scores
    from validate7 import correct
    bank=banknow(hist,t,d);co=np.load(ROOT/'sleeve_coef.npz')
    m=.55*co['revert480']+.25*co['revert160']+.20*co['revert2000']
    ww=mix_sleeves(pp,ww,d['v'],d['cor'],bank,m,.34)
    pp=correct(pp,scores(hist,t,d['v'],d['cor']))
    from timereversal import candidates
    from flowmix import delta
    k,cw,cm=candidates(hist,t,d)
    ww,_,_=delta(pp,ww,d['v'],d['cor'],k,cw,np.stack([cm[x] for x in k]))
    from pairorder import Pair,correct as paircorrect
    pp=paircorrect(pp,Pair(hist,h).calc(hist,t,d['v'],d['cor'],h))
    from microalpha import inference
    from micromix import mix
    from regimeprior import calc as regime
    from final9 import premium
    wr,wg=inference(hist,t)
    pp,ww=mix(pp,ww,d['v'],d['cor'],wr,wg)
    from final10 import update as reconcile
    pp,ww=reconcile(premium(pp,regime(hist,t,d['v'],d['cor'])),ww,d['v'],d['cor'])
    from final11 import forecast as joint
    return joint(hist,t,h,pp,ww,d['v'],d['cor'])
