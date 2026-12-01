import os, json,numpy as np
from collections import defaultdict
CATEGORIES=['Demographic','Finance','Industry','Macro','Micro','Other']
def load_data(inputdir):
    groups=defaultdict(lambda:[[],[],[],[],[],[]])
    for l in open(os.path.join(inputdir,'train.jsonl')):
        r=json.loads(l);key=r['frequency']
        if key in groups and (groups[key][4]!=r['horizon'] or groups[key][5]!=r['season_length']):
            key=f"{key}:{r['horizon']}:{r['season_length']}"
        g=groups[key];v=np.asarray(r['y'],dtype=np.float32)
        g[0].append(v);g[1].append(len(v));g[2].append(CATEGORIES.index(r['category']) if r['category'] in CATEGORIES else 5);g[3].append(r['series_id']);g[4]=r['horizon'];g[5]=r['season_length']
    return {k:dict(y=np.concatenate(v[0]),lens=np.array(v[1]),cats=np.array(v[2]),ids=v[3],h=v[4],s=v[5]) for k,v in groups.items()}
def cached(group):
    d=dict(np.load('/tmp/research/'+group+'.npz'));d['h']=int(d['h']);d['s']=int(d['s']);return d
if __name__=='__main__':
    for k,d in load_data('/task').items():np.savez('/tmp/research/'+k+'.npz',**{v:u for v,u in d.items() if v!='ids'})
