import os,time
import numpy as np
from numba import njit,prange
from common import *
from analog import hash12,candidate

_RNG=np.random.RandomState(7035611)
PROJ_I=np.asarray([[_RNG.choice(16,4,replace=False) for _ in range(19)] for _ in range(5)],np.int32)
PROJ_W=_RNG.choice(np.array([-2.,-1.5,-1.,-.65,.65,1.,1.5,2.],np.float32),size=(5,19,4)).astype(np.float32)

@njit(cache=True,inline='always')
def rkey(a,j,f,typ):
    z=np.empty(16,np.float64)
    su=0.
    ma=0.
    for i in range(16):
        d=a[j-15+i]-a[j-16+i]
        su+=d
        z[i]=d
        ma=max(ma,abs(d))
    if ma<2e-6:return np.int64(-1),-1,-1
    su=su/16.
    for i in range(16):
        z[i]-=su*(.8 if typ%2 else .96)
    bias=ma*(.045 if typ in (1,3) else .0)
    key=np.int64(f+1)<<19
    e1=1e30;e2=1e30;u1=-1;u2=-1
    for k in range(19):
        v=0.
        for i in range(4):
            v+=z[PROJ_I[typ,k,i]]*PROJ_W[typ,k,i]
        v-=bias
        if v>0.:key|=1<<k
        if abs(v)<e1:
            e2=e1;u2=u1
            e1=abs(v);u1=k
        elif abs(v)<e2:
            e2=abs(v);u2=k
    if e1>ma*.18:u1=-1
    if e2>ma*.14:u2=-1
    return key,u1,u2

@njit(cache=True,inline='always')
def hashwide(a,end,f,k):
    if k<4:return hash12(a,end,f,k)
    if k>=11:return rkey(a,end,f,k-11)[0]
    if k==4 or k==5 or k==6:
        # Coarser hashes, alternatively centred to tolerate smooth trend changes.
        M=10
        h=np.empty(M,np.float32)
        t=0.
        for i in range(M):
            d=a[end-M+i+1]-a[end-M+i]
            t+=d
            h[i]=d
        t=(t/M) if k==6 else 0.
        ma=0.
        for i in range(M):ma=max(ma,abs(h[i]-t))
        if ma<2e-6:return np.int64(-1)
        c=0
        for i in range(M):c+=abs(h[i]-t)>ma*.11
        if c<3:return np.int64(-1)
        key=np.int64(f+1)
        for j in range(8):
            v=(h[(j*7+(k-4)*2)%M]-t)/ma
            s=int(np.floor(v*4.4+(5.15 if k==5 else 5.52)))
            key=key*12+s
        return key
    if k==7 or k==8:
        # Smoothed stride-two increments; robust to small measurement noise.
        M=11
        h=np.empty(8,np.float32)
        ma=0.
        for i in range(8):
            d=a[end-M+2+i]-a[end-M+i]
            h[i]=d
            ma=max(ma,abs(d))
        if ma<2e-6:return np.int64(-1)
        c=0
        for i in range(8):c+=abs(h[i])>ma*.13
        if c<3:return np.int64(-1)
        key=np.int64(f+1)
        for j in range(8):
            q=int(np.floor((h[j]/ma)*4.8+(6.13 if k==7 else 6.63)))
            key=key*14+q
        return key
    # Short but exact signatures catch revised tails, even if multiple points changed.
    ma=0.
    h=np.empty(7,np.float32)
    for i in range(7):
        q=a[end-6+i]-a[end-7+i]
        h[i]=q;ma=max(ma,abs(q))
    if ma<2e-6:return np.int64(-1)
    c=0
    for i in range(7):c+=abs(h[i])>ma*.11
    if c<3:return np.int64(-1)
    key=np.int64(f+1)
    for j in range(7):
        q=int(np.floor((h[j]/ma)*(8.+1.5*(k-9))+(11.2 if k==9 else 11.8)))
        key=key*23+q
    return key

@njit(cache=True,parallel=True)
def hash_index(Y,N,H,G,cut,typ,starts):
    w=Y.shape[1]
    keys=np.full(starts[-1],-1,np.int64)
    val=np.empty(starts[-1],np.int32)
    for i in prange(len(N)):
        j0=max(0,w-N[i])+(16 if typ>=11 else 11 if typ in (7,8) else 10)
        end=w-cut*H[i]-1
        dist=starts[i]
        for j in range(j0,end):
            q=dist+j-j0
            keys[q]=hashwide(Y[i],j,G[i],typ)
            val[q]=i*w+j
    return keys,val

@njit(cache=True)
def custom_candidate(a,b,qe,xe,l,f,limitl):
    first=min(l,16)
    d,s,c=candidate(a,b,qe,xe,first)
    if d>.36:return 9.,0.,0.,first
    if l<=first:return d,s,c,l
    short=min(l,24 if f<=1 else 32 if f==2 else 48)
    sd,ss,sc=candidate(a,b,qe,xe,short)
    if l==short:return sd,ss,sc,short
    ld,ls,lc=candidate(a,b,qe,xe,l)
    if sd<.7*ld:
        # An exactly shared recent regime remains useful even with differing remote histories.
        pth=(.023 if sd<.027 else .067)
        dso=sd+pth+.032*(l-short)/l
        if dso<ld:return dso,ss,sc,short
    return ld,ls,lc,l

@njit(cache=True,parallel=True)
def search(Y,N,H,G,cut,typ,keys,val,ids,topd,topid,topl,topcoef,topcons):
    w=Y.shape[1]
    K=topd.shape[-1]
    for ii in prange(len(ids)):
        i=ids[ii]
        h=H[i]
        a=Y[i]
        e=w-cut*h-1
        minel=max(0,w-N[i])
        if e-minel<11:continue
        maxlen=min(104,e-minel+1)
        hlen=16 if typ>=11 else 11 if typ in (7,8) else 10 if typ<9 else 7
        for shift in (0,2,5,8):
            if shift>5 and typ<4:continue
            r=e-shift
            if r-minel<hlen:continue
            key=hashwide(a,r,G[i],typ)
            if key<0:continue
            u1=-1;u2=-1
            if typ>=11:
                key,u1,u2=rkey(a,r,G[i],typ-11)
            for variant in range(3 if typ>=11 else 1):
                if variant==1 and u1<0:continue
                if variant==2 and u2<0:continue
                kh=(key^(1<<u1)) if variant==1 else (key^(1<<u2)) if variant==2 else key
                st=np.searchsorted(keys,kh,'left');en=np.searchsorted(keys,kh,'right')
                if en-st>3200:continue
                for ix in range(st,en):
                    vv=val[ix]
                    j=vv//w
                    t=vv%w
                    ed=t+shift
                    avail=w-cut*H[j]-1-ed
                    l=min(maxlen,ed-max(0,w-N[j])+1)
                    if avail<max(1,H[i]//5) or l<min(15,maxlen):
                        continue
                    if i==j and e-ed<max(h+2,l//2):
                        continue
                    d,s,c,origl=custom_candidate(a,Y[j],e,ed,l,G[i],maxlen)
                    d+=.14*np.sqrt(1./origl)+.065*(maxlen-l)/maxlen
                    if i==j:d+=.025
                    if d>.255:continue
                    kk=0 if i!=j else 1
                    kk+=2 if avail<h else 0
                    if d>=topd[ii,kk,K-1]:continue
                    mv=j*w+ed
                    seen=False
                    for k2 in range(K):
                        if topid[ii,kk,k2]==mv:
                            seen=True;break
                    if seen:continue
                    for ki in range(K):
                        if d<topd[ii,kk,ki]:
                            for k2 in range(K-1,ki,-1):
                                topd[ii,kk,k2]=topd[ii,kk,k2-1]
                                topid[ii,kk,k2]=topid[ii,kk,k2-1]
                                topl[ii,kk,k2]=topl[ii,kk,k2-1]
                                topcoef[ii,kk,k2]=topcoef[ii,kk,k2-1]
                                topcons[ii,kk,k2]=topcons[ii,kk,k2-1]
                            topd[ii,kk,ki]=d
                            topid[ii,kk,ki]=mv
                            topl[ii,kk,ki]=origl
                            topcoef[ii,kk,ki]=s
                            topcons[ii,kk,ki]=c
                            break

@njit(cache=True,parallel=True)
def assemble(Y,N,H,cut,ids,topd,topid,topcoef,topcons):
    w=Y.shape[1]
    P=np.zeros((len(ids),4,48),np.float32)
    avail=np.zeros((len(ids),4),np.int32)
    disagree=np.zeros((len(ids),4),np.float32)
    for ii in prange(len(ids)):
        i=ids[ii]
        for k in range(4):
            if topid[ii,k,0]<0:continue
            b=topd[ii,k,0]
            nstep=min(H[i],w-cut*H[topid[ii,k,0]//w]-1-(topid[ii,k,0]%w))
            avail[ii,k]=nstep
            q=Y[i,w-cut*H[i]-1]
            for p in range(nstep):
                wt=0.
                mean=0.
                v2=0.
                for it in range(topd.shape[-1]):
                    if topid[ii,k,it]<0:break
                    j=topid[ii,k,it]//w
                    e=topid[ii,k,it]%w
                    if w-cut*H[j]-1-e<=p: continue
                    ds=topd[ii,k,it]-b
                    if ds>max(.021,.54*b):continue
                    scl=(b*.43+.004)
                    ww=np.exp(-ds/scl)
                    v=topcons[ii,k,it]+topcoef[ii,k,it]*Y[j,e+p+1]
                    val=max(q*.19,min(q*4.5,v))/q
                    wt+=ww
                    mean+=ww*val
                    v2+=ww*val*val
                P[ii,k,p]=mean/max(wt,1e-8)*q
                disagree[ii,k]+=np.sqrt(max(0.,v2/max(wt,1e-8)-(mean/max(wt,1e-8))**2))/nstep
    return P,avail,disagree

def analogext(d,idx,cut=0,types=11,verbose=False,k=3,start_type=0):
    Y,N,H,M,G,C=d
    w=Y.shape[1]
    topd=np.full((len(idx),4,k),1.,np.float32)
    topid=np.full((len(idx),4,k),-1,np.int32)
    topl=np.zeros((len(idx),4,k),np.int32)
    topcoef=np.zeros((len(idx),4,k),np.float32)
    topcons=np.zeros((len(idx),4,k),np.float32)
    t0=time.time()
    for typ in range(start_type,types):
        lo=(16 if typ>=11 else 11 if typ in (7,8) else 10)
        st=np.hstack(([0],np.cumsum(np.maximum(0,w-cut*H-1-(np.maximum(0,w-N)+lo)),dtype=np.int64)))
        keys,val=hash_index(Y,N,H,G,cut,typ,st)
        ids=np.argsort(keys)
        v=keys[ids]
        ii=np.searchsorted(v,0)
        key=v[ii:]
        val=val[ids[ii:]]
        search(Y,N,H,G,cut,typ,key,val,idx,topd,topid,topl,topcoef,topcons)
        if verbose:print('typ',typ,'index',len(key),'sec',time.time()-t0,'cross',(topd[:,0,0]<.20).sum(),'exact',(topd[:,0,0]<.04).sum(),flush=True)
        del ids,v,key,val
    p,a,s=assemble(Y,N,H,cut,idx,topd,topid,topcoef,topcons)
    return p,topd[:,:,0].copy(),topl[:,:,0].copy(),a,topid[:,:,0].copy(),s

def cli():
    import argparse
    p=argparse.ArgumentParser()
    p.add_argument('--cut',type=int,default=1)
    p.add_argument('--types',type=int,default=11)
    p.add_argument('--start',type=int,default=0)
    p.add_argument('--tag',default='ax')
    g=p.parse_args()
    d=pack(read_records('/task'))
    ix=np.load(f'/work/stats{g.cut}.npz')['idx'] if g.cut else np.arange(len(d[1]))
    q,a,l,b,j,s=analogext(d,ix,g.cut,g.types,True,start_type=g.start)
    print(np.quantile(a,[0.,.01,.05,.1,.15,.2,.3,1.],axis=0),flush=True)
    np.savez(f'/work/{g.tag}{g.cut}.npz',P=q,dist=a,n=l,k=b,match=j,idx=ix,dis=s)
if __name__=='__main__':cli()
