import json,hashlib
from pathlib import Path
import numpy as np
from baseline import baseline
from combine import normalized_blend,soft_reconcile
from statmodel import top_forecast
from calstat import predict as cal_predict
from analog import analog_predict
from data import KEYS

def categories_signature(d):
    sig=json.dumps([sorted(d.info[k].astype(str).unique()) for k in KEYS],separators=(',',':')).encode()
    return hashlib.sha256(sig).hexdigest()

def run(d,root):
    c=d.t
    cfg_path=root/'models.json'
    cfg=json.loads(cfg_path.read_text()) if cfg_path.exists() else {}
    eligible=(cfg.get('fit_end','9999-99-99')<=str(d.cal.date.iloc[c-1].date()) and cfg.get('keys')==categories_signature(d))
    H=d.h
    active=d.pr(slice(c,c+H))>0
    base=baseline(d.y,H,int(d.info.season_length.iloc[0]))*active
    bot={'base':base}
    top={}
    sku=None
    if eligible:
        import lightgbm as lgb
        if cfg.get('tree') and all((root/f).exists() for f in cfg['tree']):
            from trees import Features,predict_group_batched
            ff=Features(d,c)
            pred=np.zeros_like(base)
            for j,name in enumerate(cfg['tree']):
                ix=np.flatnonzero(d.codes[:,2]==j)
                m=lgb.Booster(model_file=str(root/name))
                pred[ix]=predict_group_batched(ff,m,c,ix)
            bot['tree']=pred
        if cfg.get('retail') and all((root/f).exists() for f in cfg['retail']):
            from tabular2 import RetailFeatures
            from trees import predict_group_batched
            ff=RetailFeatures(d,c); pred=np.zeros_like(base)
            for j,name in enumerate(cfg['retail']):
                ix=np.flatnonzero(d.codes[:,cfg.get('retail_dim',3)]==j)
                m=lgb.Booster(model_file=str(root/name))
                pred[ix]=predict_group_batched(ff,m,c,ix)
            bot[cfg.get('retail_key','ret')]=pred
        if H==28:
            import torch
            from neural import GPUD,eval_snapshot_blends
            torch.set_num_threads(1)
            device='cuda' if torch.cuda.is_available() else 'cpu'
            def state(path):
                return torch.load(root/path,map_location=device,weights_only=True)
            nnpaths={key:[nm for nm in cfg.get(field,[]) if (root/nm).exists()]
                     for key,field in [('ema','neural'),('em2','neural2')]}
            if any(nnpaths.values()):
                g=GPUD(d,device=device)
                group_models={}
                for key,p in nnpaths.items():
                    if not p:continue
                    group_models[key]=[]
                    for path in p:
                        wf=state(path);m=g.build(wf['mode'],wf['width']);m.load_state_dict(wf['state'])
                        group_models[key].append(m)
                bot.update(eval_snapshot_blends(g,group_models,c))
                del g,group_models
                if device=='cuda':torch.cuda.empty_cache()
            group=[nm for nm in cfg.get('groupneural',[]) if (root/nm).exists()]
            if group:
                from grouped import GroupD,build,predict
                w=state(group[0])
                g=GroupD(d,device=device,ex=w['ex'])
                pp=[]
                for path in group:
                    wf=state(path);m=build(d,g,wf['width'],wf['attention']);m.load_state_dict(wf['state'])
                    pp.append(predict(d,g,m,c))
                bot['gn']=np.mean(pp,axis=0);del g
            patch=[nm for nm in cfg.get('patchneural',[]) if (root/nm).exists()]
            if patch:
                from temporal import TemporalContext,predict
                g=TemporalContext(d,device=device);pp=[]
                for path in patch:
                    wf=state(path);m=g.build(wf['width'],wf['depth']);m.load_state_dict(wf['state'])
                    pp.append(predict(g,m,c))
                bot['patch']=np.mean(pp,axis=0);del g
            skus=[nm for nm in cfg.get('skuneural',[]) if (root/nm).exists()]
            if skus:
                from sku import SkuData,build,predict
                g=SkuData(d,device=device);pp=[]
                for path in skus:
                    wf=state(path);m=build(g,wf['width']);m.load_state_dict(wf['state'])
                    pp.append(predict(g,m,c))
                sku=np.mean(pp,axis=0);del g
            tops=[nm for nm in cfg.get('topneural',[]) if (root/nm).exists()]
            if tops:
                from topnet import TopContext
                ctx=TopContext(d,c,c,device=device);pp=[]
                for path in tops:
                    wf=state(path);m=ctx.build(wf['width']);m.load_state_dict(wf['state'])
                    pp.append(ctx.predict(m,c))
                top['nn']=np.mean(pp,axis=0);del ctx

    bw=cfg.get('bottom_weights',{'base':.10,'tree':.28,'ema':.62})
    bottom=np.maximum(0,normalized_blend([(w,bot.get(k)) for k,w in bw.items()]))
    p1,p2=top_forecast(d,c,H)
    top['stat']=.75*p1+.25*p2
    top['calendar']=.50*(cal_predict(d,c,1)+cal_predict(d,c,3))
    a0,a1,a2,a3=analog_predict(d,c)
    top['analog']=.30*a0+.45*a1+.25*a3
    core=normalized_blend([(.44,top['stat']),(.24,top['calendar']),(.23,top['analog'])])
    top['v1']=core
    tw=cfg.get('top_weights',{'stat':.44,'calendar':.24,'analog':.23})
    component=cfg.get('component')
    if ((not component and tw.get('week',0)>0) or component and any(q.get('week',0)>0 for q in (component['level'],component['shape']))) and H==28:
        from weekly import ridge,apply_week
        top['week']=apply_week(core,ridge(d,c),.67)
    if ((not component and tw.get('shape',0)>0) or component and any(q.get('shape',0)>0 for q in (component['level'],component['shape']))) and H%7==0:
        from shape import predict_shapes,apply
        top['shape']=apply(core,predict_shapes(d,c),.50)
    if eligible and cfg.get('aggtree') and (root/cfg['aggtree']).exists():
        from aggregate import AggFeatures,predict
        import lightgbm as lgb
        ff=AggFeatures(d,c)
        m=lgb.Booster(model_file=str(root/cfg['aggtree']))
        top['tree']=predict(ff,m,c)
    if component:
        from combine import component_blend
        target=component_blend(top,component['level'],component['shape'],component['period'])
    else:
        target=normalized_blend([(w,top.get(k,core)) for k,w in tw.items()])
    dispersion=None
    weight=cfg.get('row_spread',0.)
    if weight>0:
        upper=np.stack([top.get(k,core) for k in ['stat','calendar','analog','nn']])
        relative=np.std(upper,axis=0).mean(1)/np.maximum(np.mean(upper,axis=(0,2)),1.)
        dispersion=1-weight+weight*np.clip(relative/.052,.35,2.15)
    out=soft_reconcile(d,bottom,target,weight=cfg.get('rec',1.),scheme=cfg.get('scheme',0),row_scale=dispersion)
    if sku is not None:
        from combine import sku_adjust
        out=sku_adjust(d,out,sku,cfg.get('sku_weights',[.30,.30]))
    return out
