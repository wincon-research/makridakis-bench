from data import *
from scipy.special import expit,logit
def bins(d,o,kind='dsv'):
 # use stable assortment cohorts, ranked by store/item long-run demand on selling weeks
 y=d.y;item=d.codes[0];g0=grouping(d,[1]);g1=grouping(d,[3,1])
 if 'v' not in kind:return g1 if 's' in kind else g0
 z=y[:,o-7*min(o//7,78):o].reshape(len(y),-1,7).sum(-1)
 vel=z.sum(1)/(1+(z>0).sum(1));vc=np.digitize(vel,[3,8,20,50])
 return (g1 if 's' in kind else g0)*5+vc
def weekcounts(d,o,g,lookback=208):
 y=d.y;K=min(lookback,o//7);a=(y[:,o-K*7:o].reshape(len(y),K,7).sum(2)>0).astype(np.uint8)
 mat=gmat(g);count=np.asarray(mat.sum(1)).clip(1); 
 # week-ending frequencies of K=0..4 over last 4 weeks
 v=a.cumsum(1,dtype=np.int16);v[:,4:]-=v[:,:-4].copy();v=v[:,3:]
 return np.stack([(mat@(v==k).astype(np.float32))/count for k in range(5)],-1),count
def activity_fc(hist,trend=.9,season=.3):
 # independent seasonal projection on cumulative probabilities with log odds damped slopes, then difference for probabilities
 cum=hist.cumsum(-1)[:,:,:4].astype(float);logits=logit(np.clip(cum,.002,.998))
 # previous 3 values all overlap strongly. Fit short weighted local line around last 10 weekly points
 nn=min(12,logits.shape[1])
 x=np.arange(1-nn,1.);w=np.exp(x/6);xm=np.average(x,weights=w)
 slope=(logits[:,-nn:]*(w*(x-xm))[None,:,None]).sum(1)/(w*(x-xm)**2).sum()
 # local anchor: average of last two counts, avoid smoothing away jumps
 last=.8*logits[:,-1,:]+.2*logits[:,-2,:]
 delta=trend*4.2*slope.clip(-.20,.20)
 # estimate year-over-year expected transition from the same week, shrink due volatility
 seas=[]
 for k in [52,104,156]:
  if logits.shape[1]>k+7:
   ss=logits[:,-k-3:-k+3].mean(1)-logits[:,-k-7:-k-1].mean(1)
   # centered past around origin-364 then horizon
   ss=logits[:,-k+2:-k+6].mean(1)-logits[:,-k-2:-k+2].mean(1)
   seas.append(ss)
 if seas:delta+=season*np.mean(seas,axis=0).clip(-.5,.5)
 out=np.maximum.accumulate(expit(last+delta),axis=1)
 return np.diff(np.pad(out,((0,0),(1,1)),constant_values=(0.,1.)),axis=1).clip(.00001)
def calibrate(d,o,p,kind='dv',trend=.9,strength=.8,season=.3):
 # iterative raking of stock-activity probabilities in relatively stable cohorts
 g=bins(d,o,kind);mat=gmat(g);hist,count=weekcounts(d,o,g)
 target=activity_fc(hist,trend,season);base=mat@p/count
 # Confidence/shrinkage toward model: keep seasonality where occupancy has low sample sizes
 w=strength*np.sqrt(count/(count+100))
 target=w*target+(1-w)*base
 q=p.copy().clip(1e-8); 
 for it in range(18):
  avg=(mat@q)/count;z=(target+.0001)/(avg+.0001)
  q*=z[g].clip(.30,3.)**.85;q/=q.sum(1,keepdims=True)
 return q
def exposures(d,o,w=7,kind=0):
 # historical active share within full retail week/month; series weights proportional to recent in-stock velocity
 n,T=d.y.shape;g=grouping(d,[3,1]);mat=gmat(g);K=o//w;r=o%w
 v=d.y[:,r:o].reshape(n,K,w).sum(2);active=(v>0)
 if kind==0:weight=np.ones(n,np.float32)
 else:
  k=min(K,364//w);u=v[:,-k:];weight=((u.sum(1)+2)/((u>0).sum(1)+2)/w+.04)**kind
 weight=weight.astype(np.float32);count=(mat@weight)[:,None];scale=((mat@(weight[:,None]*active))/count).clip(.025,.9995)
 return scale,count,r,w,g,weight
def forecast_ex(scale,w,trend=1,season=.3,h=28):
 lgt=logit(scale);K=scale.shape[1];k=min(K,max(3,round(84/w)))
 x=np.arange(1-k,1.);wt=np.exp(x/(42/w));xm=np.average(x,weights=wt);sl=(lgt[:,-k:]@(wt*(x-xm)))/(wt*(x-xm)**2).sum()
 # forecast from last observed time center to the center of future bin, use filtered anchor that shrinks noise.
 recent=(lgt[:,-k:]@wt)/wt.sum()-sl*xm
 anchor=(.55*recent+.45*lgt[:,-1]);j=np.arange(1,h//w+1);pp=anchor[:,None]+(sl.clip(-w*.021,w*.021)*trend)[:,None]*j
 seas=[];yr=round(365/w)
 for k in [yr,yr*2,yr*3]:
  if K>k+8:
   base=lgt[:,K-k-2:K-k+1].mean(1);s=np.stack([lgt[:,K-k+i-1:K-k+i+2].mean(1)-base for i in range(len(j))],1);seas.append(s)
 if seas:pp+=season*np.mean(seas,0).clip(-.45,.45)
 return expit(pp)
