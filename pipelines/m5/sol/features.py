import numpy as np,pandas as pd
class Features:
    def __init__(self,y,cats,cal,prices):
        self.y=y;self.cats=cats;self.cal=cal;self.prices=prices
        self.cs=np.pad(np.cumsum(y,axis=1,dtype='float32'),((0,0),(1,0)))
        self.c2=np.pad(np.cumsum(y*y,axis=1,dtype='float32'),((0,0),(1,0)))
        cf=[]
        for c in ['wday','month','year','event_name_1','event_type_1','event_name_2']:
            if cal[c].dtype=='object':cf.append(pd.factorize(cal[c],sort=True)[0])
            else:cf.append(cal[c].to_numpy())
        date=pd.to_datetime(cal.date);cf += [date.dt.day.to_numpy(),date.dt.dayofyear.to_numpy(),date.dt.isocalendar().week.to_numpy().astype('int32')]
        self.cf=np.array(cf,dtype='float32').T
        self.snap=cal[['snap_CA','snap_TX','snap_WI']].to_numpy(dtype='float32')
    def make(self,s,t,b):
        s=np.asarray(s);t=np.asarray(t);b=np.broadcast_to(b,s.shape)
        y=self.y;cs=self.cs;out=[self.cats[s].astype('float32'),self.cf[t]]
        def add(x):out.append(np.asarray(x,dtype='float32').reshape(-1,1))
        add(t-b+1)
        for lag in [28,29,30,35,42,49,56,63,91,364,371]: add(y[s,t-lag])
        for w in [1,7,14,28,56,84,168,364]:add((cs[s,b]-cs[s,b-w])/w)
        for w in [7,28,84]:add(np.sqrt(np.maximum(0,(self.c2[s,b]-self.c2[s,b-w])/w-((cs[s,b]-cs[s,b-w])/w)**2)))
        # Trailing weekday levels, respecting each example's information cutoff.
        last=t-((t-b)//7+1)*7
        for w in [4,8,13]:
            v=np.zeros(len(s),dtype='float32')
            for j in range(w):v+=y[s,last-7*j]
            add(v/w)
        for w in [7,28,56]:add((cs[s,t-364+w//2]-cs[s,t-364-w//2])/w)
        pp=self.prices[s,t];add(pp);add(pp/np.maximum(self.prices[s,b-1],.01));add(self.snap[t,self.cats[s,4]])
        add((y[s,b-28:b-1] if False else y[s,b-1])==0)
        return np.concatenate(out,axis=1)
    def predict(self,model,cut,h=28):
        n=len(self.y);s=np.tile(np.arange(n),h);t=np.repeat(np.arange(cut,cut+h),n);x=self.make(s,t,np.full(len(s),cut));return model.predict(x,num_threads=6).reshape(h,n).T.astype('float32')
