import json, numpy as np, pandas as pd, warnings, sys
warnings.filterwarnings('ignore')
from statsforecast import StatsForecast
from statsforecast.models import AutoETS, AutoTheta, DynamicOptimizedTheta, AutoARIMA, SeasonalExponentialSmoothingOptimized, SeasonalNaive, OptimizedTheta
def load(d):
    return [json.loads(l) for l in open(d+'/train.jsonl')]
def smape(y,p):
    d=np.abs(y)+np.abs(p); return np.mean(np.where(d==0,0,200*np.abs(y-p)/np.where(d==0,1,d)))
def run(recs, H, names=None):
    rows=[]
    for r in recs:
        y=r['y']
        for i,v in enumerate(y): rows.append((r['series_id'],i,float(v)))
    df=pd.DataFrame(rows,columns=['unique_id','ds','y'])
    sl=recs[0]['season_length']
    models=[AutoETS(season_length=sl),AutoTheta(season_length=sl),DynamicOptimizedTheta(season_length=sl),AutoARIMA(season_length=sl),SeasonalNaive(season_length=sl),SeasonalExponentialSmoothingOptimized(season_length=sl,alias='SES')]
    sf=StatsForecast(models=models,freq=1,n_jobs=8)
    f=sf.forecast(df=df,h=H).reset_index()
    return f
