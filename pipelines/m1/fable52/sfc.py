import numpy as np, pandas as pd, warnings
warnings.filterwarnings('ignore')
from base import base_models

def sf_models(recs, n_jobs=6, which=('ets','arima','theta','ces','dot')):
    """recs: list of dict(y,h,m). returns dict name->list of arrays"""
    from statsforecast import StatsForecast
    from statsforecast.models import AutoETS, AutoARIMA, AutoTheta, AutoCES, DynamicOptimizedTheta, Naive
    out = {k: [None] * len(recs) for k in which}
    groups = {}
    for i, r in enumerate(recs): groups.setdefault((r['m'], r['h']), []).append(i)
    for (m, h), ids in sorted(groups.items()):
        df = pd.DataFrame({'unique_id': np.concatenate([[i] * len(recs[i]['y']) for i in ids]),
                           'ds': np.concatenate([np.arange(len(recs[i]['y'])) for i in ids]),
                           'y': np.concatenate([np.asarray(recs[i]['y'], float) for i in ids])})
        mods = {'ets': AutoETS(season_length=m, alias='ets'), 'arima': AutoARIMA(season_length=m, alias='arima'),
                'theta': AutoTheta(season_length=m, alias='theta'), 'ces': AutoCES(season_length=m, alias='ces'),
                'dot': DynamicOptimizedTheta(season_length=m, alias='dot')}
        sf = StatsForecast(models=[mods[k] for k in which], freq=1, n_jobs=n_jobs, fallback_model=Naive())
        fc = sf.forecast(df=df, h=h).reset_index()
        for i in ids:
            sub = fc[fc['unique_id'] == i]
            for k in which:
                v = sub[k].values.astype(float)
                v = np.where(np.isfinite(v), v, recs[i]['y'][-1])
                out[k][i] = v
    return out

def np_models(recs):
    from joblib import Parallel, delayed
    res = Parallel(n_jobs=6)(delayed(base_models)(r['y'], r['h'], r['m']) for r in recs)
    out = {}
    for k in res[0]: out['b_' + k] = [x[k] for x in res]
    return out
