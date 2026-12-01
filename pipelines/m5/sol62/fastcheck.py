import numpy as np
from data import Data,Score
from compare import load,getmodels
from combine import normalized_blend,soft_reconcile
from statmodel import reconcile

def tops(d,c,m):
    stat=normalized_blend([(.75,m.get('top1')),(.25,m.get('top2'))])
    cal=normalized_blend([(.5,m.get('cs1')),(.5,m.get('cs3'))])
    a=normalized_blend([(.3,load('an0',c)),(.45,load('an1',c)),(.25,load('an3',c))])
    return stat,cal,a,m.get('agg')

def tests(d,c):
    m=getmodels(d,c)
    baseline=m['baseline']
    use=[]
    b=normalized_blend([(.10,baseline),(.28,m.get('tree')),(.62,m.get('ema'))])
    bx=normalized_blend([(.10,baseline),(.25,m.get('tree')),(.35,m.get('ema')),(.30,m.get('nn'))])
    by=normalized_blend([(1.,m.get('tree')),(.8,m.get('gn')),(.9,m.get('ema')),(.75,m.get('ret')),(.25,m.get('bay')),(.03,baseline)])
    stat,cal,a,ag=tops(d,c,m)
    tt=normalized_blend([(.44,stat),(.24,cal),(.23,a),(.09,ag)])
    tx=normalized_blend([(.31,stat),(.23,cal),(.37,a),(.09,ag)])
    ty=normalized_blend([(.30,stat),(.17,cal),(.22,a),(.31,ag)])
    sc=Score(d,c)
    for x in [m.get('stat'),b,bx,by,soft_reconcile(d,b,tt,1.0),soft_reconcile(d,bx,tt,1.0),soft_reconcile(d,by,tt,1.0),
              soft_reconcile(d,b,tx,1.15),soft_reconcile(d,b,ty,1.00),soft_reconcile(d,b,tt,1.6),soft_reconcile(d,b,tt,.60)]:
        use.append(round(float(sc(x)),5) if x is not None else None)
    print(c,use,flush=True)
if __name__=='__main__':
    d=Data('/task',True)
    for lag in [28,56,84,112,364]:tests(d,d.t-lag)
