from pathlib import Path
import numpy as np
from features import get_features

def load_fitted(path,origin):
    import json
    path=Path(path)
    meta=path/'weights_origin.json'
    if not meta.exists() or json.loads(meta.read_text()).get('origin_id')!=origin:return None,[]
    tab=None
    nn=[]
    f=path/'tabflat.lgb'
    if f.exists():
        from lightgbm import Booster
        tab=Booster(model_file=str(f))
    for f in [path / 'nn_1828.pt', path / 'nn_2023.pt']:
        if not f.exists():continue
        import torch
        nn.append(torch.load(f,map_location='cpu',weights_only=True))
    return tab,nn

def ml_predict(r,fitted):
    from stat_core import statistics
    y,s,h=r['y'],r['s'],r['horizon']
    anchor=get_features(y,r)
    if anchor is None:
        p=statistics(y,s,h,['flat'])['flat']
        return p,p
    a,d,b=anchor
    tab,nn=fitted
    pt=b.copy()
    if tab is not None:
        from run_tab import transform
        x=transform(a[None,:],d[None,:,:],'tabflat')[0]
        pt=b*(.45+.55*np.clip(tab.predict(x,num_threads=1),.52,1.54))
    pn=b.copy()
    if nn:
        import torch
        from run_neural import Model
        A=torch.from_numpy(a[None,:])
        D=torch.from_numpy(d[None,:,:])
        out=[]
        with torch.no_grad():
            for p in nn:
                net=Model(p['nf'],p['nv'],p['arch'])
                net.eval()
                A0=((A-p['xm'])/p['xs']).clamp(-7,7)
                D0=((D-p['dm'])/p['ds']).clamp(-7,7)
                for weights in p['models'][1:]:
                    net.load_state_dict(weights)
                    out.append(net(A0,D0,D)[0].numpy())
        if out:pn=b*(.45+.55*np.mean(out,axis=0))
    return pt,pn

def applied(r,fitted):
    from stat_core import external
    pt,pn=ml_predict(r,fitted)
    s_pred=external(r['y'],r['s'],r['horizon'],['autoarima'])['autoarima']
    return .5*pt+.3*pn+.2*s_pred
