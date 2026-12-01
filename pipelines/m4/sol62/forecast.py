import os
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['OMP_NUM_THREADS']='1'
os.environ.setdefault('NUMBA_NUM_THREADS','5')
os.environ['MKL_NUM_THREADS']='1'
import argparse,csv,json
from pathlib import Path
import numpy as np
from common import read_records,pack
from statmod import make
from ensemble import mix_log,analog_blend
from baseline import basic

def forecast(recs,root,config=None):
    nser=len(recs)
    if not nser:return []
    cfgpath=root/'settings.json'
    cfg=config if config is not None else (json.loads(cfgpath.read_text()) if cfgpath.exists() else {})
    w=min(1152,max(640,max(len(row['y']) for row in recs)))
    d=pack(recs,width=w)
    yy,ns,hh,mm,ff,cc=d
    supported=(hh>0)&(hh<=48)&(ns>=3)&(mm>=1)
    ispos=np.min(yy,axis=1)>=0
    # Inputs in this task are positive; signed and ultra-short series use a general fallback.
    ix=np.flatnonzero(supported & ispos)
    if not len(ix):
        return [basic(r['y'],r['horizon'],r['season_length']) if r['y'] else np.ones(r['horizon']) for r in recs]
    from compute import core
    f=ff[ix]; h=hh[ix]
    p,denom=core(d,ix,cfg,root,with_denom=True)
    if cfg.get('analog'):
        if cfg['analog']=='expanded':
            from analogex import analogext
            pa,dist,ln,av,_,dis=analogext(d,ix,types=cfg.get('analog_types',11))
        else:
            from analog import analog
            pa,dist,ln,av,_=analog(d,ix,types=cfg.get('analog_types',4))
            dis=None
        if cfg.get('analog_gate'):
            from gate import new_analog
            cc=None
            if cfg.get('cross'):
                from crossfreq import cross
                xx=cross(d,ix,scope='012')
                cc=xx[:4]
            initial=p
            p=new_analog(initial,pa,dist,ln,av,h,f,dis,cc,{**cfg,'ref_p':initial,'match_denom':denom})
            if cc is not None and cfg.get('partial'):
                from partial import extend
                p,_=extend(p,d,ix,pa,dist,ln,av,dis,cc,cfg,root)
            if cc is not None and cfg.get('cross_future'):
                from crossfuture import forecast_cross,merge_future
                pos=np.zeros((len(recs),48),np.float32)
                pos[ix]=new_analog(initial,pa,dist,ln,av,h,f,dis,None,{**cfg,'extend':.15,'ref_p':initial,'match_denom':denom})
                ext=forecast_cross(d,ix,pos)
                p=merge_future(p,cc,ext,h,f,dist,av,strength=cfg['cross_future'])
        else:
            p=analog_blend(p,pa,dist,ln,av,h,f,cfg)
    out=[None]*len(recs)
    for j,i in enumerate(ix):
        pj=p[j,:h[j]]
        if np.all(np.isfinite(pj)):out[i]=pj
    for i,row in enumerate(recs):
        if out[i] is None:
            out[i]=basic(row['y'],row['horizon'],row['season_length']) if row['y'] else np.ones(row['horizon'])
    return out

def main():
    a=argparse.ArgumentParser()
    a.add_argument('--input',type=Path,required=True)
    a.add_argument('--output',type=Path,required=True)
    args=a.parse_args()
    root=Path(__file__).resolve().parent
    origin=json.loads((args.input/'task.json').read_text())['origin_id']
    recs=read_records(args.input)
    predictions=forecast(recs,root)
    fields=['origin_id','series_id','step','prediction']
    tmp=args.output.with_name(args.output.name+'.tmp')
    with tmp.open('w',newline='') as fo:
        writer=csv.writer(fo)
        writer.writerow(fields)
        for row,p in zip(recs,predictions):
            rid=row['series_id']
            writer.writerows((origin,rid,step,format(value,'.10g')) for step,value in enumerate(p,1))
    os.replace(tmp,args.output)
if __name__=='__main__':
    main()
