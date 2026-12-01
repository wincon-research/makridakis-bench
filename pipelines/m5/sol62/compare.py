import numpy as np
from pathlib import Path
from data import Data,Score
from baseline import baseline
from combine import normalized_blend,combine_top,soft_reconcile
from statmodel import reconcile
import argparse
def load(name,c):
    path=Path('/tmp')/f'{name}_{c}.npy'
    return np.load(path) if path.exists() else None

def getmodels(d,c):
    ms={}
    ms['baseline']=baseline(d.y[:,:c],d.h)
    for name in ['tree','treeO','ret','retO','rec','cat2','catO','stat','top1','top2','cs0','cs1','cs2','cs3','agg','aggOld','tn','bay','bay2','factor','decomp','topx']:
        a=load(name,c)
        if a is not None:ms[name]=a
    for stem,steps in [('ema',[1300,3000,4500,6000]),('nn',[1300,3000,3600]),('eh',[650,1300,2100,2400]),('gn',[2350,4000,5500]),('gnOld',[2350,4000,5000]),('g2',[2350,4000,5500]),('sub',[2350,4000,5000]),('scal',[0])]:
        ps=[load(f'{stem}_{s}',c) for s in steps]
        if any(p is not None for p in ps):
            ms[stem]=normalized_blend([(1,p) for p in ps])
    if 'agg' not in ms and 'aggOld' in ms:ms['agg']=ms['aggOld']
    if 'tree' not in ms and 'treeO' in ms:ms['tree']=ms['treeO']
    if 'ret' not in ms and 'retO' in ms:ms['ret']=ms['retO']
    if 'gn' not in ms and 'gnOld' in ms:ms['gn']=ms['gnOld']
    return ms

def summary(d,lag,compact):
    c=d.t-lag
    ms=getmodels(d,c)
    sc=Score(d,c)
    out={}
    raw={}
    for name,x in ms.items():
        if len(x)==d.n:
            a,b=sc(x,True);raw[name]=(a,np.mean(b[9:]));out[name]=a
        else:
            a=np.sqrt(((x-sc.actual[:len(x)])**2).mean(1))*sc.coeff[:len(x)]
            raw[name]=(a.sum(),0)
    stat=normalized_blend([(.75,ms.get('top1')),(.25,ms.get('top2'))])
    lst=[
        {'baseline':1},
        {'tree':1},
        {'ema':1},
        {'nn':.4,'ema':.6},
        {'baseline':.15,'tree':.33,'ema':.52},
        {'tree':.35,'ema':.5,'nn':.15},
        {'tree':.25,'ema':.40,'gn':.35},
        {'tree':.20,'ret':.21,'gn':.35,'ema':.24},
        {'ret':.25,'gn':.35,'ema':.20,'g2':.20},
    ]
    best=[]
    full={}
    if not compact:print('raw',raw,flush=True)
    for j,w in enumerate(lst):
        if j in [1,2] and next(iter(w)) not in ms:continue
        b=normalized_blend([(v,ms.get(k)) for k,v in w.items() if k in ms] or [(1,ms['baseline'])])
        out['old_'+str(j)]=sc(reconcile(d,b,stat,.85,.78))
        for k in range(5):
            top=combine_top(d,ms,k)
            for ex in [.45,.75,1.20]:
                for sm in [0,1,3]:
                    p=soft_reconcile(d,b,top,ex,scheme=sm)
                    ss=sc(p)
                    name=(j,k,ex,sm)
                    best.append((ss,name))
                    full[name]=ss
    print(c,'raw',[(k,tuple(round(float(a),4) for a in v)) for k,v in raw.items()],flush=True)
    print('old',[(k,round(float(v),4)) for k,v in sorted(out.items(),key=lambda w:w[1])[:8]],flush=True)
    print('best',[(round(float(s),5),k) for s,k in sorted(best)[:10]],flush=True)
    return full

if __name__=='__main__':
    a=argparse.ArgumentParser()
    a.add_argument('--lags',nargs='*',type=int,default=[28,56,84,112,364])
    a.add_argument('--compact',action='store_true')
    ar=a.parse_args();d=Data('/task',True)
    allres=[]
    for lag in ar.lags:allres.append(summary(d,lag,ar.compact))
    common=set.intersection(*[set(r) for r in allres])
    sq=[(sum(r[k] for r in allres)/len(allres),k,[round(float(r[k]),5) for r in allres]) for k in common]
    print('Common:',sorted(sq)[:25])
