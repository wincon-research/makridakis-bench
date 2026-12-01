import os
os.environ['OPENBLAS_NUM_THREADS']='2'
import sys
import numpy as np
from numba import njit
from core import H,wmedian,clamp
from data import read,unpack,split,metrics,row_weights

def groups(records,maxend):
    links=np.arange(len(maxend))
    table={}
    for i,r in enumerate(records):
        raw=np.asarray(r['y'][:max(0,int(maxend[i]))],dtype=float)
        if len(raw)<8 or (raw<=0).any():continue
        vv=np.diff(np.log(raw)).round(7)
        hit={}
        for j in range(len(vv)-3):
            v=vv[j:j+4]
            if np.sum(np.abs(v))<.003:continue
            t=tuple(v)
            if t in table:
                for k,l in table[t][-10:]:
                    if k==i:continue
                    key=(k,l-j)
                    hit[key]=1+hit.get(key,0)
            table.setdefault(t,[]).append((i,j))
        for (k,j),n in hit.items():
            if n>=4:
                rr=i
                while links[rr]!=rr:rr=links[rr]
                qq=k
                while links[qq]!=qq:qq=links[qq]
                if rr!=qq:links[rr]=qq
    for j in range(len(links)):
        k=j
        while links[k]!=k:k=links[k]
        links[j]=k
    return links

def vecset(d,v):
    f=d['F']; e=d['E']; p=d['P']
    n=f[:,0]; h=f[:,2]; m=f[:,1]
    vol=(.40*e[:,3]+.20*e[:,-7]+.20*f[:,22]+.20*e[:,2]).clip(.017,1.4)
    v0=.038+vol
    hz=np.minimum(h,18).astype(int)-1; ix=np.arange(len(hz))
    sx=p[ix,hz,:]-p[:,0,:]
    cm=(np.stack([e[:,56],e[:,57],e[:,54]-f[:,34],e[:,2],e[:,3],e[:,12],e[:,16],e[:,20],e[:,21],
         e[:,-7],e[:,-6],f[:,7],f[:,8],f[:,37],f[:,38],f[:,49]],1))
    if v in (0,1,3):
        a=np.stack([n/h,np.log1p(n),f[:,4]/3.0,np.log(vol),f[:,63]/v0,f[:,87]/v0,f[:,135]/v0,
                h*f[:,12]/v0,h*f[:,20]/v0,h*f[:,46]/v0,h*e[:,6]/v0,e[:,9]*h/v0,e[:,0],e[:,4],e[:,5],
                e[:,67],e[:,14]/v0,e[:,63]/v0,e[:,64]/v0,e[:,65],e[:,-5],e[:,54]/v0],axis=1)
        if v in (1,3):
            a=np.hstack([a, (sx[:,[4,7,13,18,22]])/v0[:,None],cm])
    else:
        a=np.hstack([cm,np.log1p(n/h)[:,None],(p[:,0,[4,7,10,11,12,15,18]]-e[:,54,None])/v0[:,None],
             sx[:,[4,7,11,12,15,18,20,22]]/v0[:,None],f[:,332:334]])
    return a.astype(np.float32),vol

@njit(cache=True)
def predictions(idx,dist,cidx,weight,train_y,tv,qvol,tvol,mask,qgroups,tgroups,qcat,tcat,var):
    P=np.zeros((len(idx),H,7))
    for i in range(len(idx)):
        for j in range(H):
            if not mask[i,j]:continue
            aa=np.zeros(idx.shape[1]); ww=aa.copy(); wc=aa.copy(); zz=aa.copy()
            qv=qvol[i]; ss=0
            for n in range(idx.shape[1]):
                where=idx[i,n]
                k=cidx[where]
                if tgroups[k]==qgroups[i] or not tv[k,j]:continue
                raw=train_y[k,j]
                tv0=tvol[k]
                alt=(.11+qv)/(.11+tv0)
                b=clamp(alt,.55,1.85)
                r=clamp(raw*(.27+.73*b),-3.0,2.6)
                # Kernel depth measured in origin contexts rather than forecast cells.
                rr=dist[i,n]/max(1.0,dist[i,min(35,idx.shape[1]-1)])
                w=(weight[k]**.45)*np.exp(-min(13.,rr*1.5))*(1.0+.23*(qcat[i]==tcat[k]))
                aa[ss]=r
                ww[ss]=w
                wc[ss]=w*np.exp(-clamp(r,-1.5,1.75))
                zz[ss]=w*np.exp(-clamp(r,-2.4,1.95))
                ss+=1
            if ss>0:
                pp=aa[:ss]; w1=ww[:ss]; w2=wc[:ss]; w3=zz[:ss]
                p0=wmedian(pp,w1)
                P[i,j,0]=p0
                P[i,j,1]=wmedian(pp,w2)
                P[i,j,2]=wmedian(pp,w3)
                P[i,j,3]=wmedian(np.abs(pp-p0),w1)
                P[i,j,4]=(w1*pp).sum()/max(.0001,w1.sum())
                P[i,j,5]=w1.sum()
                P[i,j,6]=np.mean(np.abs(pp))
    return P

def anchor(d):
    return .30*d['P'][:,:,11]+.20*d['P'][:,:,15]+.28*d['P'][:,:,20]+.22*d['P'][:,:,16]

def kneigh(d,q,tf,mask,linked,v):
    s,vol=vecset(d,v)
    x,xvol=vecset(q,v)
    p=anchor(d);p0=anchor(q)
    target=np.nan_to_num(d['Y']-p,nan=0.).astype(np.float32)
    F=d['meta'][:,5].astype(int);Fq=q['meta'][:,5].astype(int)
    cc=d['meta'][:,6].astype(int);cq=q['meta'][:,6].astype(int)
    g=linked[d['meta'][:,0].astype(int)];gq=linked[q['meta'][:,0].astype(int)]
    wr=row_weights(d,tf)
    O=np.zeros((*p0.shape,7))
    for f in (0,1,2):
        it=np.where((F==f)&tf.any(1))[0]; iv=np.where(Fq==f)[0]
        if len(it)<14 or len(iv)==0:continue
        mu=np.median(s[it],axis=0)
        st=np.clip(np.quantile(np.abs(s[it]-mu),.70,axis=0),.015,200)
        tx=np.arcsinh((s[it]-mu)/st).astype('f')
        vx=np.arcsinh((x[iv]-mu)/st).astype('f')
        sum0=np.sum(tx*tx,axis=1)
        su=np.sum(vx*vx,axis=1)
        cutoff=min(len(it)-1,[240,240,340,125][v])
        for z in range(0,len(iv),96):
            dd=su[z:z+96,None]+sum0[None,:]-2.*vx[z:z+96]@tx.T
            nn=np.argpartition(dd,kth=cutoff,axis=1)[:,:cutoff+1]
            ds=np.take_along_axis(dd,nn,axis=1)
            ii=np.argsort(ds,axis=1)
            ds=np.take_along_axis(ds,ii,axis=1)
            nn=np.take_along_axis(nn,ii,axis=1)
            out=predictions(nn,ds,it,wr,target,tf,xvol[iv[z:z+96]],vol,mask[iv[z:z+96]],gq[iv[z:z+96]],g,
                            cq[iv[z:z+96]],cc,v)
            O[iv[z:z+96]]=out
    return p0,O.astype(np.float32)

if __name__=='__main__':
    R=read()
    with np.load('/tmp/research/data.npz') as f:d={k:f[k] for k in ('meta','F','Y','G','B')}
    with np.load('/tmp/research/extra.npz') as f:d.update({k:f[k] for k in f.files})
    ii,k,n,h,m,f,c,pos,sc=unpack(d)
    for fold in [float(u) for u in sys.argv[1].split(',')]:
        tf,v=split(d,fold)
        linked=groups(R,[len(r['y'])-int(fold*r['horizon']) for r in R])
        idx=np.where(v.any(1))[0]
        q={a:x[idx] for a,x in d.items()}
        for var in (0,1,2,3):
            p,T=kneigh(d,q,tf,v[idx],linked,var)
            pp=p+.25*T[:,:,0]+.40*T[:,:,1]+.35*T[:,:,2]
            metrics(pp,d['Y'][idx],v[idx],f[idx],f'KNN {var} {fold}')
            np.savez_compressed(f'/tmp/research/kn_{var}_{fold:g}.npz',i=idx,p=pp,T=T)
