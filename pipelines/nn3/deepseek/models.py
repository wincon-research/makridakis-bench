import numpy as np, warnings, sys, os
warnings.filterwarnings("ignore")
import torch, torch.nn as nn

def season_mean(y,h,m,k=3,decay=1.0):
    y=np.asarray(y,float); n=len(y); kk=min(k, max(n//m,0))
    if kk<1: return np.full(h,y[-1] if n else 1.0)
    out=[]
    for i in range(h):
        vals=[];w=[]
        for j in range(kk):
            idx=n-m+(i%m)-j*m
            if idx>=0: vals.append(y[idx]); w.append(decay**j)
        vals=np.array(vals); w=np.array(w)
        out.append(float((vals*w).sum()/w.sum()))
    return np.array(out)

def geo_mean_season(y,h,m,k=3):
    y=np.asarray(y,float); n=len(y); kk=min(k,max(n//m,0))
    if kk<1: return np.full(h,y[-1] if n else 1.0)
    out=[]
    for i in range(h):
        vals=[]
        for j in range(kk):
            idx=n-m+(i%m)-j*m
            if idx>=0: vals.append(max(y[idx],1e-9))
        out.append(float(np.exp(np.mean(np.log(vals)))))
    return np.array(out)

def shrink_mean(y,h,m,alpha=0.5):
    sm=season_mean(y,h,m,3)
    n=len(y); gm=float(np.mean(y[-min(n,3*m):]))
    return alpha*sm+(1-alpha)*gm

def theta_f(y,h,m):
    from statsmodels.tsa.forecasting.theta import ThetaModel
    try:
        tm=ThetaModel(np.asarray(y,float),period=m,deseasonalize=True).fit()
        p=np.asarray(tm.forecast(h),float)
        if np.all(np.isfinite(p)): return np.maximum(p,0)
    except Exception: pass
    return season_mean(y,h,m,2)

def stat_components(y,h,m):
    return {'theta':theta_f(y,h,m),'geo':geo_mean_season(y,h,m,3),'shrink':shrink_mean(y,h,m)}

# ---------------- NN ----------------
W_LAG=36
def make_x(hist,h,m):
    y=np.asarray(hist,float); n=len(y)
    s=float(np.mean(y[-m:])) if n>=m else float(max(np.mean(y),1e-9))
    s=max(s,1e-9)
    lags=np.ones(W_LAG)
    k=min(W_LAG,n)
    lags[:k]=y[n-k:][::-1]/s
    seas=np.ones(12)
    kk=min(3,n//m)
    if kk>=1:
        for j in range(12):
            seas[j]=np.mean([y[n-m*(q+1)+j] for q in range(kk)])/s
    oh=np.zeros(12); oh[(n+h-1)%m]=1.0
    extra=np.array([h/18.0, np.log(max(s,1e-9))/10.0,
                    np.std(y[-m:])/s if n>=m else 0.0,
                    (np.mean(y[-m:])/max(np.mean(y[-2*m:-m]),1e-9)) if n>=2*m else 1.0,
                    min(n,240)/240.0])
    return np.concatenate([lags,seas,oh,extra]).astype(np.float32)

class MLP(nn.Module):
    def __init__(self,d):
        super().__init__()
        self.net=nn.Sequential(nn.Linear(d,256),nn.SiLU(),nn.Dropout(0.1),
                               nn.Linear(256,256),nn.SiLU(),nn.Dropout(0.1),
                               nn.Linear(256,64),nn.SiLU(),nn.Linear(64,1))
    def forward(self,x): return self.net(x).squeeze(-1)

def build_nn_data(rows, ends, W=W_LAG):
    X=[];Y=[]
    for r in rows:
        y=np.asarray(r['y'],float); L=len(y); m=int(r.get('season_length',12) or 12); H=int(r.get('horizon',18))
        end=ends[r['series_id']]
        if end < m+6: continue
        for o in range(m+4,end+1):
            hist=y[:o]; s=max(float(np.mean(hist[-m:])),1e-9)
            for h in range(1,H+1):
                if o+h>end: break
                X.append(make_x(hist,h,m)); Y.append(np.log(max(y[o+h-1],1e-9)/s))
    return np.array(X,np.float32), np.array(Y,np.float32)

def train_nn(X,Y,epochs=40,bs=512,lr=2e-3,seed=0,tag=''):
    torch.manual_seed(seed); np.random.seed(seed)
    dev='cuda'
    Xt=torch.tensor(X,device=dev); Yt=torch.tensor(Y,device=dev)
    model=MLP(X.shape[1]).to(dev)
    opt=torch.optim.AdamW(model.parameters(),lr=lr,weight_decay=1e-4)
    sch=torch.optim.lr_scheduler.CosineAnnealingLR(opt,epochs)
    n=len(Xt)
    for ep in range(epochs):
        model.train(); perm=torch.randperm(n,device=dev)
        for i in range(0,n,bs):
            idx=perm[i:i+bs]; opt.zero_grad()
            loss=(model(Xt[idx])-Yt[idx]).abs().mean()
            loss.backward(); opt.step()
        sch.step()
    model.eval()
    return model

def predict_nn(models,rows,ends,H=18):
    out={}
    with torch.no_grad():
        for r in rows:
            y=np.asarray(r['y'],float); L=len(y); m=int(r.get('season_length',12) or 12)
            end=ends[r['series_id']]
            if end<m+6: continue
            hist=y[:end]; s=max(float(np.mean(hist[-m:])),1e-9)
            Xv=torch.tensor(np.array([make_x(hist,h,m) for h in range(1,H+1)]),device='cuda')
            ps=np.mean([np.exp(mdl(Xv).cpu().numpy()) for mdl in models],axis=0)
            out[r['series_id']]=np.maximum(ps*s,0)
    return out

# ---------------- GBM ----------------
def build_gbm_data(rows, ends):
    X=[];Y=[];S=[]
    for si,r in enumerate(rows):
        y=np.asarray(r['y'],float); m=int(r.get('season_length',12) or 12); H=int(r.get('horizon',18))
        end=ends[r['series_id']]
        if end < m+6: continue
        for o in range(m+4,end+1):
            hist=y[:o]; s=max(float(np.mean(hist[-m:])),1e-9)
            for h in range(1,H+1):
                if o+h>end: break
                X.append(make_x(hist,h,m)); Y.append(np.log(max(y[o+h-1],1e-9)/s)); S.append(si)
    return np.array(X,np.float32), np.array(Y,np.float32), np.array(S)

def train_gbm(X,Y,S,nround=500,seed=1,use_sid=True):
    import lightgbm as lgb
    M=np.hstack([X,S.reshape(-1,1).astype(np.float32)])
    cat=[M.shape[1]-1] if use_sid else []
    p=dict(objective='l1',learning_rate=0.04,num_leaves=31,min_data_in_leaf=40,
           feature_fraction=0.7,bagging_fraction=0.8,bagging_freq=1,verbose=-1,
           num_threads=8,seed=seed)
    ds=lgb.Dataset(M,Y,categorical_feature=cat)
    return lgb.train(p,ds,num_boost_round=nround)

def predict_gbm(model,rows,ends,H=18,use_sid=True):
    out={}
    for si,r in enumerate(rows):
        y=np.asarray(r['y'],float); m=int(r.get('season_length',12) or 12)
        end=ends[r['series_id']]
        if end<m+6: continue
        hist=y[:end]; s=max(float(np.mean(hist[-m:])),1e-9)
        Xv=np.array([make_x(hist,h,m) for h in range(1,H+1)],np.float32)
        M=np.hstack([Xv,np.full((H,1),si,np.float32)]) if use_sid else Xv
        p=np.exp(model.predict(M))*s
        out[r['series_id']]=np.maximum(p,0)
    return out

GBM_VARIANTS = [
 ('l1',   dict(num_leaves=31, min_data_in_leaf=40, feature_fraction=0.7, learning_rate=0.04), 500,  True,  1),
 ('l1',   dict(num_leaves=63, min_data_in_leaf=20, feature_fraction=0.5, learning_rate=0.03), 900,  True,  2),
 ('huber',dict(num_leaves=31, min_data_in_leaf=40, feature_fraction=0.7, learning_rate=0.04), 500,  True,  3),
 ('l1',   dict(num_leaves=31, min_data_in_leaf=40, feature_fraction=0.7, learning_rate=0.04), 500,  False, 1),
 ('l1',   dict(num_leaves=15, min_data_in_leaf=60, feature_fraction=0.4, learning_rate=0.02), 1800, True,  4),
 ('l2',   dict(num_leaves=95, min_data_in_leaf=60, feature_fraction=0.6, learning_rate=0.03), 700,  True,  5),
 ('l1',   dict(num_leaves=31, min_data_in_leaf=40, feature_fraction=0.5, learning_rate=0.03), 800,  True,  6),
 ('l1',   dict(num_leaves=63, min_data_in_leaf=30, feature_fraction=0.7, learning_rate=0.02), 1200, True,  7),
 ('huber',dict(num_leaves=63, min_data_in_leaf=30, feature_fraction=0.6, learning_rate=0.03), 800,  False, 8),
 ('l1',   dict(num_leaves=31, min_data_in_leaf=25, feature_fraction=0.6, learning_rate=0.04), 600,  True,  9),
]

def _gbm_params(obj, hp, seed):
    p = dict(objective=obj, bagging_fraction=0.8, bagging_freq=1, verbose=-1,
             num_threads=8, seed=seed)
    if obj == 'huber':
        p['alpha'] = 0.5
    p.update(hp)
    return p

def gbm_ensemble_predict(rows, ends, predict_ids=None, H=18):
    """Train the GBM variant ensemble on targets up to ends[sid] and predict H steps
    from each origin. Returns (models_list, mean prediction dict)."""
    import lightgbm as lgb
    Xg, Yg, Sg = build_gbm_data(rows, ends)
    Mall = np.hstack([Xg, Sg.reshape(-1, 1).astype(np.float32)])
    all_pred = []
    models = []
    for obj, hp, nr, usesid, seed in GBM_VARIANTS:
        p = _gbm_params(obj, hp, seed)
        dset = lgb.Dataset(Mall, Yg, categorical_feature=[Mall.shape[1]-1]) if usesid else lgb.Dataset(Xg, Yg)
        mdl = lgb.train(p, dset, num_boost_round=nr)
        models.append((mdl, usesid))
        pr = {}
        for si, r in enumerate(rows):
            end = ends.get(r['series_id'])
            if end is None or end < 24:
                continue
            y = np.asarray(r['y'], float)
            hist = y[:end]
            s = max(float(np.mean(hist[-12:])), 1e-9)
            Xv = np.array([make_x(hist, h, 12) for h in range(1, H+1)], np.float32)
            Mv = np.hstack([Xv, np.full((H, 1), si, np.float32)]) if usesid else Xv
            pr[r['series_id']] = np.maximum(np.exp(mdl.predict(Mv)) * s, 0.0)
        all_pred.append(pr)
    ids = list(all_pred[0].keys())
    ens = {sid: np.mean([ap[sid] for ap in all_pred], axis=0) for sid in ids}
    return models, ens

def predict_with_gbm_models(models, rows, H=18):
    out = {}
    for si, r in enumerate(rows):
        y = np.asarray(r['y'], float)
        m = int(r.get('season_length', 12) or 12)
        hist = y
        s = max(float(np.mean(hist[-m:])) if len(hist) >= m else float(np.mean(hist)), 1e-9)
        Xv = np.array([make_x(hist, h, m) for h in range(1, H+1)], np.float32)
        ps = []
        for mdl, usesid in models:
            Mv = np.hstack([Xv, np.full((H, 1), si, np.float32)]) if usesid else Xv
            ps.append(np.maximum(np.exp(mdl.predict(Mv)) * s, 0.0))
        out[r['series_id']] = np.mean(ps, axis=0)
    return out
