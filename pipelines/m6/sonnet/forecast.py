import argparse,json,numpy as np,pandas as pd,lightgbm as lgb
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
ap=argparse.ArgumentParser();ap.add_argument('--input');ap.add_argument('--output');a=ap.parse_args()
H=20
tk=json.load(open(a.input+'/task.json'));assets=tk['assets'];oid=tk['origin_id']
p=pd.read_csv(a.input+'/prices.csv',index_col=0)[assets];lp=np.log(p);r=lp.diff()
fwd=lp.shift(-H)-lp
F={}
for k in [5,20,60,120,250]: F[f'm{k}']=lp-lp.shift(k)
for k in [10,20,60,120]: F[f'v{k}']=r.rolling(k,min_periods=int(k*.7)).std()
F['vr']=F['v20']/F['v120'];F['dd']=lp-lp.rolling(120,min_periods=60).max();F['skew']=r.rolling(60,min_periods=40).skew()
R={k:v.rank(axis=1,pct=True) for k,v in F.items()}
mk=r.mean(axis=1);mv=mk.rolling(20).std();mm=lp.sub(lp.shift(20)).mean(axis=1)
def feat(t):
    d=pd.DataFrame({k:v.iloc[t] for k,v in R.items()})
    d['lv20']=np.log(F['v20'].iloc[t].where(F['v20'].iloc[t]>0));d['lvm']=d['lv20']-d['lv20'].mean()
    d['mv']=mv.iloc[t];d['mm']=mm.iloc[t]
    d['rel_v']=d['lv20']-np.log(mv.iloc[t]);d['raw_m20']=F['m20'].iloc[t]/F['v20'].iloc[t]/np.sqrt(20)
    d['beta']=(r.iloc[t-119:t+1].apply(lambda s:s.cov(mk.iloc[t-119:t+1]))/mk.iloc[t-119:t+1].var())
    d=d.replace([np.inf,-np.inf],np.nan);return d
def build(ts):
    X=[];Y=[]
    for t in ts:
        d=feat(t);f=fwd.iloc[t];m=f.notna()&d.notna().all(1)
        if m.sum()<20: continue
        y=np.floor((f[m].rank()-1)/m.sum()*5).clip(0,4).astype(int);X.append(d[m]);Y.append(y)
    return pd.concat(X),pd.concat(Y)
def fit(X,Y):
    from sklearn.ensemble import ExtraTreesClassifier
    et=ExtraTreesClassifier(300,min_samples_leaf=200,max_features=.5,n_jobs=8,random_state=0).fit(X,Y)
    return [et]+[lgb.LGBMClassifier(n_estimators=80,learning_rate=0.03,num_leaves=4,min_child_samples=300,subsample=.7,subsample_freq=1,colsample_bytree=.7,verbose=-1,random_state=sd).fit(X,Y) for sd in range(5)]
def pred(models,d):
    return 0.7*models[0].predict_proba(d)+0.3*np.mean([m.predict_proba(d) for m in models[1:]],0)
def run(t_end):
    ts=list(range(260,t_end-H,3));X,Y=build(ts);return fit(X,Y)
if __name__=='__main__':
    t=len(p)-1
    models=run(t+1)
    d=feat(t);ok=d.notna().all(1).values
    P=np.full((len(assets),5),.2)
    if ok.sum()>0: P[ok]=pred(models,d[ok])
    P=P/P.sum(1,keepdims=True)
    es=P@np.arange(5);sig=pd.Series(es,index=assets);sig[~ok]=2.0
    vr_=R['v60'].iloc[t].fillna(.5).values;w=pd.Series(np.nan_to_num(np.where(ok,1,0)*(1-1.2*(vr_-.5))),index=assets);w=w.clip(lower=0)
    if not np.isfinite(w.sum()) or w.sum()<=0: w=pd.Series(1.0,index=assets)
    w=w/w.sum()*1.0
    out=pd.DataFrame(P,columns=[f'p{i}' for i in range(1,6)]);out.insert(0,'series_id',assets);out.insert(0,'origin_id',oid);out['weight']=w.values
    out.to_csv(a.output,index=False)
