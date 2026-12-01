import json,os,numpy as np
from base import baseline
def packet(path='/task'):
    rows=[json.loads(l) for l in open(os.path.join(path,'train.jsonl'))]
    groups=json.load(open(os.path.join(path,'context.json')))['groups']
    desc={k:(g['sector'],v) for g in groups for k,v in g['series'].items()}
    for r in rows:r['sector'],r['descr']=desc.get(r['series_id'],('unknown','unknown'));r['y']=np.asarray(r['y'],float)
    return rows
def samples(rows, include_full=True):
    for i,r in enumerate(rows):
        n=len(r['y']);h=r['horizon'];s=r['season_length']
        cuts=[n] if include_full else []; cuts+=list(range(n-h,max(s+1,n-h-8*s),-max(1,s//2)))
        for c in cuts:yield i,c
def mape(p,v):
    v=np.array(v);m=(v!=0)&np.isfinite(v);return np.mean(abs(p[m]/v[m]-1))
