import argparse,time
import numpy as np
from scipy.ndimage import median_filter
from data import Data,Score

class AggFeatures:
    def __init__(self,d,upto,levs=9,share_cut=None):
        self.d=d
        self.n=int(d.bounds[levs])
        self.y=(d.mat[:self.n]@d.y[:,:upto]).astype(np.float64)
        self.cs=np.pad(np.cumsum(self.y,axis=1),((0,0),(1,0)))
        self.upto=upto
        dts=d.cal.date.dt
        self.yd=dts.dayofyear.values
        self.dom=dts.day.values
        self.cp=np.eye(d.snap.shape[0])[d.codes[:,-1]]
        st=upto if share_cut is None else share_cut
        shr=d.mat[:self.n]@(self.cp*d.y[:,max(0,st-168):st].sum(1,keepdims=True))
        self.snshr=(shr/np.maximum(shr.sum(1,keepdims=True),1)).astype(np.float32)
        self.sna=self.snshr@d.snap
        self.isnap=(self.snshr>.98).argmax(1)
        self.parent=[]
        self.node=np.zeros((self.n,6),int)
        ix0=np.arange(self.n)
        for lv in range(levs):
            a,b=d.bounds[lv:lv+2]
            self.node[a:b,0]=lv
            # A group's meaningful representative keys; keep the rest explicit unknowns.
            lvmap={0:[],1:[4],2:[3,4],3:[2],4:[1,2],5:[2,4],6:[1,2,4],7:[2,3,4],8:[1,2,3,4]}[lv]
            first=d.mat[a:b].indices[d.mat[a:b].indptr[:-1]]
            for j in lvmap:self.node[a:b,j+1]=d.codes[first,j]+1
            ix0[a:b]=first
        for lv,req in [(0,[]),(1,[4]),(2,[3]),(3,[2]),(4,[1]),(5,[2,4]),(7,[2,3]),(8,[1,3])]:
            if lv>=levs:continue
            jx=d.bounds[lv]+d.group[lv,ix0]
            legal=np.all(self.node[:,np.array(req,dtype=int)+1]>0,axis=1)
            self.parent.append(np.where(legal,jx,-1))
        raw_events=d.event[:,:-4]
        self.ev=np.where(raw_events.sum(1)>0,1+raw_events.argmax(1),0)
        self.et=np.where(d.event[:,-4:].sum(1)>0,1+d.event[:,-4:].argmax(1),0)
        events=np.flatnonzero(self.ev)
        dm=np.arange(len(self.ev))[:,None]-events[None,:]
        closest=events[(np.abs(dm)+.1*(dm>0)).argmin(1)]
        self.shift=np.clip(np.arange(len(self.ev))-closest,-9,9)
        self.near=np.where(np.abs(self.shift)<=6,self.ev[closest],0)
        self.analog=[]
        for yr in [364,728,1092]:
            base=np.arange(len(self.ev))-yr
            z=np.tile(base,(1,1)).ravel()
            for q in range(len(z)):
                e=self.near[q]
                if e and abs(self.shift[q])<=3:
                    allmatch=np.flatnonzero(raw_events[:,e-1])
                    align=q-self.shift[q]-yr
                    if len(allmatch):
                        date=allmatch[np.argmin(abs(allmatch-align))]
                        if abs(date-align)<38:z[q]=date+self.shift[q]
            self.analog.append(z)
        self.names=[];self.cat=[]

    def get(self,t,q,i=None,variant=0):
        d=self.d
        i=np.arange(self.n)[:,None] if i is None else i
        t=np.asarray(t,dtype=int).reshape(1,-1); q=np.asarray(q,dtype=int).reshape(1,-1)
        broad=(len(i),q.size)
        wd=d.wday[q]
        j=np.arange(len(self.ev))
        a=[];names=[];cats=[]
        def add(k,x,cat=False):
            a.append(np.broadcast_to(x,broad));names.append(k)
            if cat:cats.append(k)
        def m(k,end=t,ix=i):
            end=np.maximum(end,k)
            return (self.cs[ix,end]-self.cs[ix,end-k])/k
        base=.32*m(28)+.45*m(56)+.23*m(91)
        base=np.maximum(base,.12)
        rat=lambda x,y:np.clip((x+.05)/(y+.05),.20,4.)
        add('row',i,True)
        for l in range(self.node.shape[-1]):add('key'+str(l),self.node[i,l],True)
        add('h',q-t)
        add('base',np.log1p(base))
        add('dow',wd,True);add('dom',self.dom[q])
        add('dowi',d.wday[t],True)
        for k in range(1,4):
            add('yrc'+str(k),np.cos(2*np.pi*self.yd[q]*k/365.25))
            add('yrs'+str(k),np.sin(2*np.pi*self.yd[q]*k/365.25))
        for k in [-4,-3,-2,-1,0,1,2,3,4]:
            kq=q+k
            qi=np.clip(kq,0,len(j)-1)
            ok=(kq>=0)&(kq<len(j))
            add('e'+str(k),self.ev[qi]*ok,True)
            if -2<=k<=2:add('et'+str(k),self.et[qi]*ok,True)
            add('snap'+str(k),self.sna[i,qi]*ok)
        add('ev_near',self.near[q],True);add('ev_dist',self.shift[q])
        for k in [3,7,14,28,56,91,182,364]:
            add(f'r{k}',rat(m(k),base))
        for k in [7,14,28,56]:
            add(f'o{k}',rat(m(k,t-k),base))
        for k in [1,3,7,14,28,35]:
            add('lag'+str(k),rat(self.y[i,t-k],base))
        w=q-7*((q-t)//7+1)
        for n in [2,4,8,13,26]:
            a1=sum(self.y[i,w-j*7] for j in range(n))/n
            add(f'wd{n}',rat(a1,m(n*7)))
        for yr,z in zip([364,728,1092],self.analog):
            old=t-yr
            oldb=m(56,old)
            f=q-yr
            zref=z[q]
            for k,plus in [(7,4),(21,11),(42,21),(91,45)]:
                v=m(k,f+plus)
                add(f'yr{k}_{yr}',np.where(f>60,rat(v,oldb),1.))
            add(f'g{yr}',np.where(old>60,rat(m(28,old),oldb),1.))
            w1=sum(self.y[i,np.maximum(0,f+k)] for k in [-14,-7,0,7,14])/5
            add(f'ywd{yr}',np.where(f>60,rat(w1,oldb),1.))
            y1=self.y[i,np.maximum(0,zref)]
            add(f'eventyr{yr}',np.where((zref>60)&(abs(self.shift[q])<=3),rat(y1,oldb),1.))
        for jj,ix in enumerate(self.parent):
            ni=np.maximum(ix[i],0)
            av=m(56,ix=ni)
            for k in [7,28,112]:
                add(f'pr{jj}_{k}',np.where(ix[i]>=0,rat(m(k,ix=ni),av),1.))
            wdav=sum(self.y[ni,w-k*7] for k in range(8))/8
            add(f'prwd{jj}',np.where(ix[i]>=0,rat(wdav,av),1.))
        if variant:
            # SNAP x day-of-week history (estimated without reference to subsequent sales).
            for k in [8,20]:
                dd=np.stack([w-l*7 for l in range(k)],axis=-1)
                x=self.y[i[...,None],dd]
                dy=self.sna[i[...,None],dd]
                weight=np.exp(-7*np.abs(dy-self.sna[i,q][...,None]))
                wdav=(x*weight).sum(-1)/np.maximum(weight.sum(-1),.01)
                add(f'snapday{k}',rat(wdav,base))
        self.names=names;self.cat=cats
        return np.stack(a,axis=-1).astype(np.float32),base.astype(np.float32)

def train(d,cut,valid,stem='agg',it=490,var=1):
    import lightgbm as lgb
    ff=AggFeatures(d,max([cut]+valid),share_cut=cut)
    q=np.arange(max(630,cut-1080),cut)
    hs=[1,4,8,12,16,20,24,27]
    xx=[];yy=[];ww=[]
    for h in hs:
        x,b=ff.get(q-h,q,variant=var)
        wt=np.exp2((q-cut)/470)
        lv=ff.node[:,0,None]
        ww.append(np.broadcast_to(wt*(.4+.6/(1+(lv/5)**2)),b.shape).ravel().astype(np.float32))
        y=np.clip(ff.y[:,q]/b,.0,3.3)
        xx.append(x.reshape(-1,x.shape[-1]));yy.append(y.ravel())
    x=np.concatenate(xx); y=np.concatenate(yy);w=np.concatenate(ww)
    del xx,yy,ww
    print('fit',cut,x.shape,flush=True)
    m=lgb.train(dict(objective='regression_l2',num_leaves=63,min_data_in_leaf=110,learning_rate=.034,
                     verbosity=-1,num_threads=4,bagging_fraction=.85,bagging_freq=1,feature_fraction=.85,
                     force_col_wise=True,max_bin=127,lambda_l2=6,cat_l2=20,cat_smooth=30),
                lgb.Dataset(x,label=y,weight=w,categorical_feature=ff.cat,feature_name=ff.names),
                num_boost_round=it)
    if cut==d.t:m.save_model(f'/work/{stem}.txt')
    for c in valid:
        out=predict(ff,m,c,var)
        np.save(f'/tmp/{stem}_{c}.npy',out)
        if c+d.h<=d.t:
            sc=Score(d,c)
            a=np.sqrt(((out-sc.actual[:ff.n])**2).mean(1))*sc.coeff[:ff.n]
            print(c,a.sum(),[round(float(12*a[l:u].sum()),4) for l,u in zip(d.bounds[:9],d.bounds[1:10])],flush=True)

def predict(ff,m,cut,var=1):
    d=ff.d
    x,b=ff.get(np.full(d.h,cut),cut+np.arange(d.h),variant=var)
    return (b*m.predict(x.reshape(-1,x.shape[-1]),num_threads=3).reshape(b.shape)).astype(np.float32)

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--lag',type=int,default=84)
    ap.add_argument('--eval',type=int,nargs='*',default=[84,56,28])
    ap.add_argument('--stem',default='agg');ap.add_argument('--rounds',type=int,default=460);ap.add_argument('--var',type=int,default=1)
    a=ap.parse_args()
    d=Data('/task',True)
    train(d,d.t-a.lag,[d.t-l for l in a.eval],a.stem,a.rounds,a.var)
