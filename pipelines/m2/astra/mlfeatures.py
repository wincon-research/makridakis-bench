import numpy as np

def features(y,h,m):
 y=np.maximum(np.asarray(y,float),1e-8);n=len(y);scale=np.mean(y[-m:]);z=np.log(y/scale)
 lag=np.pad(z,(max(0,24-n),0),mode='edge')[-24:][::-1]
 static=list(lag)+[float(m==4),np.log(n),np.std(z[-min(n,3*m):])]
 for w in [2,3,4,6,8,12,18,24,36]:
  v=y[-min(n,w):]/scale
  static.extend([np.log(v.mean()),np.log(np.median(v)),v.std()/max(v.mean(),1e-8)])
 for w in [4,8,12,24,36]:
  v=z[-min(n,w):];static.append(np.polyfit(np.arange(len(v)),v,1)[0]*m if len(v)>1 else 0)
 X=[]
 for k in range(1,h+1):
  t=n+k-1;line=static+[k/m,np.sin(2*np.pi*t/m),np.cos(2*np.pi*t/m),np.sin(4*np.pi*t/m),np.cos(4*np.pi*t/m)]
  vals=[]
  for j in range(1,5):
   ix=t-j*m
   while ix>=n:ix-=m
   ix=max(0,ix);vals.append(z[ix])
  line+=vals+[np.mean(vals),np.median(vals)]
  X.append(line)
 return np.array(X,np.float32),scale

def make_data(records,fold):
 X=[];Y=[];W=[];IDs=[];VX=[];scales=[];targets=[]
 for i,r in enumerate(records):
  y=np.asarray(r['y'],float);m=r['season_length'];h=r['horizon'];n=len(y);cut=max(12,n-(int(fold[1:])*m if isinstance(fold,str) else int(fold*h)))
  hist=y[:cut]
  start=max(10,m);rows=[];ys=[]
  for t in range(start,len(hist)):
   hh=min(h,len(hist)-t);xx,sc=features(hist[:t],hh,m)
   rows.extend(xx);ys.extend(np.log(np.maximum(hist[t:t+hh]/sc,1e-8)))
  if rows:
   X.extend(rows);Y.extend(ys);IDs.extend([i]*len(rows));W.extend([1/len(rows)]*len(rows))
  xx,sc=features(hist,h,m);VX.append(xx);scales.append(sc);targets.append(y[cut:cut+h] if fold else np.array([]))
 X=np.array(X);Y=np.array(Y);W=np.array(W);W/=W.mean()
 return X,Y,W,np.array(IDs),VX,scales,targets
