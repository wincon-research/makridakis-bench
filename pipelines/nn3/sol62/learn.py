from pathlib import Path
from hashlib import sha256
import json, numpy as np
from features import examples

def signature(rows):
    layout=[(r['series_id'],len(r['y']),r['horizon'],max(1,r.get('season_length',1))) for r in rows]
    return sha256(json.dumps(layout,separators=(',',':')).encode()).hexdigest()

def load_and_forecast(rows,hist,hs,ms,g,path):
    path=Path(path)
    sig=path/'panel_meta.json'
    if not sig.exists() or sig.read_text().strip()!=signature(rows):return {}
    fi=list(examples(hist,ms,hs,g,train=False))
    if len(set(hs))!=1 or len(set(ms))!=1:return {}
    xv=np.stack([it[3][0] for it in fi])
    bs=np.stack([it[3][1] for it in fi])
    sd=np.array([it[3][2] for it in fi])[:,None]
    sc=np.array([it[3][3] for it in fi])[:,None]
    pos=np.array([it[3][4] for it in fi])
    seq=np.stack([it[3][5] for it in fi])
    def rescale(q):
        pr=np.exp(np.clip(bs+np.clip(q,-5,5)*sd,-14,14))*sc
        if not np.all(pos):pr[~pos]=np.nan
        return pr
    ret={}
    lgbfiles=[path/f'panel_lgb{i}.txt' for i in range(2)]
    if all(x.exists() for x in lgbfiles):
        from lightgbm import Booster
        vals=[Booster(model_file=str(x)).predict(xv.reshape(-1,xv.shape[-1]),num_threads=1).reshape(bs.shape) for x in lgbfiles]
        ret['LGB']=rescale(.35*vals[0]+.65*vals[1])
    tfs={[0,1,2][j]:[path/f'panel_nn{j}_{k}.pt' for k in range(2)] for j in range(3)}
    if all(x.exists() for t in tfs.values() for x in t):
        import torch
        from gpu import Net
        torch.set_num_threads(1)
        xt=torch.from_numpy(xv); qt=torch.from_numpy(seq)
        masks=np.asarray(g)==0
        nn=np.zeros(bs.shape)
        fw=np.where(masks[:,None],np.array([.55,0.,.45]),np.array([.15,.55,.30]))
        with torch.no_grad():
            for sz,paths in tfs.items():
                 preds=[]
                 for pp in paths:
                     state=torch.load(pp,map_location='cpu',weights_only=True)
                     net=Net(**state['config'])
                     net.load_state_dict(state['state'])
                     net.eval()
                     preds.append(net(xt,qt).numpy())
                 nn+=fw[:,sz,None]*np.mean(preds,axis=0)
        ret['NN']=rescale(nn)
    return ret
