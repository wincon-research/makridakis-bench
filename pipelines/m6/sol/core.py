import numpy as np,pandas as pd
from scipy.special import ndtr

def load(path):
 p=pd.read_csv(path,index_col=0).ffill();return p,np.log(p).diff()

def build(p,r):
 n,m=p.shape;feat=[];names=[]
 def add(x,name,rank=False):
  if not isinstance(x,pd.DataFrame):x=pd.DataFrame(x,index=p.index,columns=p.columns)
  feat.append(x.values);names.append(name)
  if rank:feat.append(x.rank(axis=1,pct=True).values-.5);names.append(name+'_rank')
 market=r.mean(axis=1);rv=r.sub(market,axis=0)
 vol=r.rolling(60,min_periods=20).std();resvol=rv.rolling(60,min_periods=20).std()
 for w in [1,5,10,20,40,60,120,252]:
  z=np.log(p/p.shift(w));add(z,'ret'+str(w),True);add(z/(vol*np.sqrt(w)+1e-4),'sharpe'+str(w))
  add(z.sub(z.mean(axis=1),axis=0),'rel'+str(w))
 for w in [10,20,60,120,252]:
  v=r.rolling(w,min_periods=max(5,w//3)).std();add(v,'vol'+str(w),True)
  add(rv.rolling(w,min_periods=max(5,w//3)).std(),'resvol'+str(w))
  add(p/p.rolling(w,min_periods=max(5,w//3)).max()-1,'drawdown'+str(w),True)
 add(r.rolling(20).std()/(vol+1e-6),'volratio')
 cov=r.rolling(120,min_periods=30).cov(market);beta=cov.div(market.rolling(120,min_periods=30).var(),axis=0)
 add(beta,'beta',True);add(r.rolling(60).skew(),'skew')
 for w in [20,60,120,252]:
  add(rv.rolling(w,min_periods=w//2).mean()/(resvol+1e-6)*np.sqrt(w),'res_sharpe'+str(w),True)
  mr=market.rolling(w,min_periods=w//2).sum();add(np.repeat(mr.values[:,None],m,axis=1),'market'+str(w))
 add(np.tile(np.arange(m),(n,1)),'asset')
 # trailing relative outcome frequency: captures persistent risk and structural asset differences
 for w in [20,60,120]:
  z=np.log(p/p.shift(w));rk=z.rank(axis=1,pct=True)
  for k in [0,1,2,3,4]:
   freq=((rk>k*.2)&(rk<=(k+1)*.2)).astype(float).where(rk.notna()).rolling(252,min_periods=60).mean()
   add(freq,'freq'+str(w)+'_'+str(k))
 X=np.stack(feat,axis=2).astype('float32');X[~np.isfinite(X)]=np.nan
 return X,names

def targets(p,h=20):
 f=p.shift(-h)/p-1; ranks=f.rank(axis=1,method='first');counts=f.notna().sum(axis=1)
 y=np.floor((ranks.sub(1)).div(counts,axis=0)*5).clip(0,4)
 return y.values, f.values

def rps(p,y):
 yy=np.eye(5)[np.nan_to_num(y).astype(int)];return np.mean((np.cumsum(p,axis=-1)-np.cumsum(yy,axis=-1))**2)

def stat_probs(r,t,mode='gauss',window=252,mom=0,seed=21,ns=3000,horizon=20):
 hist=r.iloc[max(0,t-window+1):t+1];arr=hist.values
 if mode=='freq':
  lp=hist.cumsum();ret=lp-lp.shift(horizon);rk=ret.rank(axis=1,pct=True);v=[]
  for k in range(5):v.append(((rk>k*.2)&(rk<=(k+1)*.2)).where(rk.notna()).mean().values)
  p=np.stack(v,axis=1).astype(float);p=np.nan_to_num(p,nan=.2);return (p+.02)/(p+.02).sum(axis=1,keepdims=True)
 a=arr-np.nanmean(arr,axis=1,keepdims=True);mu=np.nanmean(a[-min(120,len(a)):],axis=0)*horizon*mom;mu=np.nan_to_num(mu)
 a=np.nan_to_num(a);cov=np.cov(a.T)*horizon;diag=np.diag(cov).copy();cov=.8*cov+.2*np.diag(diag)
 rng=np.random.default_rng(seed);draw=rng.multivariate_normal(mu,cov+np.eye(len(mu))*1e-7,ns)
 order=np.argsort(np.argsort(draw,axis=1),axis=1)//20
 prob=np.stack([(order==k).mean(axis=0) for k in range(5)],axis=1)
 return .97*prob+.03/5

def portfolio_weights(r):
 hist=r.tail(252);v=hist.std().fillna(.03).clip(lower=.0003).values
 available=hist.iloc[-1].notna().values.astype(float)
 cov=np.nan_to_num(hist.cov().values);C=.2*cov+.8*np.diag(v*v)+np.eye(len(v))*1e-8
 mom=np.nan_to_num(r.tail(120).mean().values);trend=np.linalg.solve(C,np.sign(mom)*v);trend=np.nan_to_num(trend)*available;trend/=max(abs(trend).sum(),1e-12)
 freq=stat_probs(r,len(r)-1,'freq',1250);signal=freq@np.arange(-2,3);long=np.linalg.solve(C,signal*v);long=np.nan_to_num(long)*available;long/=max(abs(long).sum(),1e-12)
 w=.25*available/max(available.sum(),1)+.5*trend+.25*long
 w*=.25/max(abs(w).sum(),1e-12)
 return w

def factor_probs(r,t,window=1250,agg=5,premium=.0006,ns=12000,seed=22,horizon=20):
 hist=r.iloc[max(0,t-window+1):t+1].rolling(agg,min_periods=agg).sum().iloc[agg-1:]/np.sqrt(agg);market=hist.mean(axis=1)
 beta=np.nan_to_num(hist.cov().mean(axis=1).values/market.var())-1
 arr=np.nan_to_num(hist.sub(market,axis=0).values);cov=np.cov(arr.T)*horizon;cov=.8*cov+.2*np.diag(np.diag(cov));rng=np.random.default_rng(seed)
 draws=rng.multivariate_normal(beta*premium*horizon,cov+np.eye(len(beta))*1e-7,ns)
 ranks=np.argsort(np.argsort(draws,axis=1),axis=1)//20
 return np.stack([(ranks==k).mean(axis=0) for k in range(5)],axis=1)*.97+.03/5

def balance_probabilities(prob):
 c=np.cumsum(prob,axis=1)[:,:4]
 for _ in range(10):
  c=c-c.mean(axis=0,keepdims=True)+np.arange(1,5)[None,:]/5
  c=np.sort(np.clip(c,0,1),axis=1)
 return np.diff(np.c_[np.zeros(len(c)),c,np.ones(len(c))],axis=1)

def copula_probs(r,t,window=1250,premium=.0006,ns=12000,seed=22,horizon=20):
 """Long factor covariance with centered empirical 20-day marginal shapes."""
 hist=r.iloc[max(0,t-window+1):t+1];market=hist.mean(axis=1)
 relative=hist.sub(market,axis=0);a=hist.rolling(5).sum().iloc[4:]/np.sqrt(5);m=a.mean(axis=1)
 beta=np.nan_to_num(a.cov().mean(axis=1).values/m.var())-1
 arr=np.nan_to_num(a.sub(m,axis=0).values);cov=np.cov(arr.T)*horizon;cov=.8*cov+.2*np.diag(np.diag(cov))+np.eye(len(beta))*1e-7
 rng=np.random.default_rng(seed);noise=rng.multivariate_normal(np.zeros(len(beta)),cov,ns);sd=np.sqrt(np.diag(cov));quantiles=ndtr(noise/sd);ret20=relative.rolling(horizon).sum();draws=noise.copy()
 for j in range(len(beta)):
  history=ret20.iloc[:,j].dropna().values
  if len(history)>=30:
   history=(history-history.mean())/(history.std()+1e-7)
   draws[:,j]=np.quantile(history,quantiles[:,j])*sd[j]
 draws+=beta[None,:]*premium*horizon
 ranks=np.argsort(np.argsort(draws,axis=1),axis=1)//20
 return np.stack([(ranks==k).mean(axis=0) for k in range(5)],axis=1)*.97+.03/5

def predict_probabilities(r,t,ns=16000,horizon=20):
 return balance_probabilities(.255*stat_probs(r,t,window=60,ns=ns,horizon=horizon)+.2125*factor_probs(r,t,agg=3,ns=ns,horizon=horizon)+.2125*factor_probs(r,t,agg=5,ns=ns,horizon=horizon)+.22*stat_probs(r,t,'freq',1250,horizon=horizon)+.10*copula_probs(r,t,ns=ns,horizon=horizon))


def forecast_horizon(index,cutoff,end):
 """Infer shared recurring closures from the packet's observed date calendar."""
 from dateutil.easter import easter
 dates=pd.to_datetime(index);start=pd.Timestamp(cutoff);finish=pd.Timestamp(end)
 future=pd.bdate_range(start+pd.Timedelta(days=1),finish)
 def learned(candidates):
  observed=[d for d in candidates if dates.min()<=d<=start and d.weekday()<5]
  return len(observed)>=3 and np.mean([d not in dates for d in observed])>.8
 years=range(dates.min().year,start.year+1)
 may=[(d:=pd.Timestamp(year=y,month=5,day=31))-pd.Timedelta(days=d.weekday()) for y in years]
 if learned(may):future=future[~((future.month==5)&(future.weekday==0)&(future.day>=25))]
 for month,day in [(12,25),(1,1)]:
  historical=[pd.Timestamp(year=y,month=month,day=day) for y in years]
  if learned(historical):
   for year in range(start.year,finish.year+1):
    holiday=pd.Timestamp(year=year,month=month,day=day)
    # The supplied cross-market calendar has no shared Saturday observance.
    # Sunday holidays use their following business Monday.
    if holiday.weekday()==6:holiday+=pd.Timedelta(days=1)
    if holiday.weekday()<5:future=future[future!=holiday]
 good_fridays=[pd.Timestamp(easter(y))-pd.Timedelta(days=2) for y in years]
 if learned(good_fridays):
  for year in range(start.year,finish.year+1):future=future[future!=pd.Timestamp(easter(year))-pd.Timedelta(days=2)]
 return max(1,len(future))
