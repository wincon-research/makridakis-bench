import hashlib,numpy as np
from statsforecast.models import AutoETS
from statsforecast.ets import pegelsfcast_C

def key(y,m):return hashlib.sha256(np.asarray(y[-max(500,6*m):],dtype='<f8').tobytes()+str(m).encode()).digest()
def fit_ets(y,m):
 y=np.asarray(y[-max(500,6*m):],dtype=float)
 try:
  mod=AutoETS(season_length=m).fit(y).model_
  return {'components':mod['components'],'m':mod['m'],'par':mod['par'],'states':mod['states'][-1:,:]}
 except Exception:return {'last':y[-1]}
def predict_ets(mod,h):
 if 'last' in mod:return np.full(h,mod['last'])
 p=pegelsfcast_C(h,mod)
 return p

def fit_entry(item):
 k,y,m=item
 return k,fit_ets(y,m)
