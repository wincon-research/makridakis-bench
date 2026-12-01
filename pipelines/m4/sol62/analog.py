import os,time
import numpy as np
from numba import njit,prange
from common import *

@njit(cache=True,inline='always')
def hash12(row,j,g,typ):
    k= j-10
    dv=np.empty(10,np.float32)
    top=0.
    sumdiff=0.
    for z in range(10):
        a=row[k+z+1]-row[k+z]
        dv[z]=a
        top=max(top,abs(a))
        sumdiff+=a
    if top<=2e-6:return np.int64(-1)
    nex=0
    for z in range(10):
        nex+=abs(dv[z])>top*.10
    if nex<3:return np.int64(-1)
    key=np.int64(g+1)
    for z in range(8):
        jj=(z*3+typ*2)%10
        rr=float(dv[jj])/top
        q=int(np.floor(rr*(7.0+.4*(typ%2))+8.65+(.34 if typ>1 else 0.)))
        key=key*18+q
    return key

@njit(cache=True,parallel=True)
def hash_index(Y,N,H,G,cut,typ,starts):
    w=Y.shape[1]
    keys=np.full(starts[-1],-1,np.int64)
    val=np.empty(starts[-1],np.int32)
    for i in prange(len(N)):
        j0=max(0,w-N[i])+10
        end=w-cut*H[i]-1
        dist=starts[i]
        for j in range(j0,end):
            q=dist+j-j0
            keys[q]=hash12(Y[i],j,G[i],typ)
            val[q]=i*w+j
    return keys,val

@njit(cache=True,inline='always')
def candidate(q,x,qe,xe,l):
    a=0.; b=0.; aa=0.;bb=0.;ab=0.
    da=0.;db=0.;daa=0.;dbb=0.;dab=0.
    pq=q[qe-l+1]
    px=x[xe-l+1]
    for k in range(l):
        v=float(q[qe-l+1+k]);w=float(x[xe-l+1+k])
        a+=v;b+=w;aa+=v*v;bb+=w*w;ab+=v*w
        if k>0:
            g=v-pq;h=w-px
            da+=g;db+=h;daa+=g*g;dbb+=h*h;dab+=g*h
        pq=v;px=w
    a/=l;b/=l
    va=aa-l*a*a;vb=bb-l*b*b;xab=ab-l*a*b
    # Retain positive affine relationships only.
    if abs(va)<=1.e-12 or abs(vb)<=1.e-12 or xab<=0. or va<=0. or vb<=0.:
        return 9.,0.,0.
    sl=xab/vb
    intercept=a-sl*b
    lens=np.sqrt(max(0.,1.-xab*xab/(va*vb)))
    if lens>.50:return 8.,0.,0.
    da/=l-1;db/=l-1
    va2=daa-(l-1)*da*da
    vb2=dbb-(l-1)*db*db
    cov2=dab-(l-1)*da*db
    if va2<=1.e-13 or vb2<=1.e-13 or cov2<=0:
        return 9.,0.,0.
    dcorr=np.sqrt(max(0.,1.-cov2*cov2/(va2*vb2)))
    xa=abs(pq-intercept-sl*px)/np.sqrt(max(va/l,1e-13))
    scl=abs(np.log(max(1e-8,sl*px/pq)))
    v=.44*lens+.44*dcorr+.12*xa
    return v+.018*min(scl,3.),sl,intercept

@njit(cache=True,parallel=True)
def search(Y,N,H,G,cut,typ,keys,val,ids,topd,topid,topl,topcoef,topcons):
    w=Y.shape[1]
    for ii in prange(len(ids)):
        i=ids[ii]
        h=H[i]
        a=Y[i]
        e=w-cut*h-1
        minel=max(0,w-N[i])
        if e-minel<11:continue
        maxlen=min(104,e-minel+1)
        for shift in (0,2,5):
            r=e-shift
            if r-minel<10:continue
            key=hash12(a,r,G[i],typ)
            if key<0:continue
            st=np.searchsorted(keys,key,'left')
            en=np.searchsorted(keys,key,'right')
            if en-st>1800:continue
            for ix in range(st,en):
                vv=val[ix]
                j=vv//w
                t=vv%w
                ed=t+shift
                avail=w-cut*H[j]-1-ed
                l=min(maxlen,ed-max(0,w-N[j])+1)
                if avail<max(2,H[i]//4) or l<min(15,maxlen):
                    continue
                if i==j and e-ed<max(h+2,l//2):
                    continue
                # Cheap short comparison before using the full identifiable suffix.
                d,s,c=candidate(a,Y[j],e,ed,min(l,15))
                if d>.29:continue
                if l>15:
                    d,s,c=candidate(a,Y[j],e,ed,l)
                d+=.14*np.sqrt(1./l)+.065*(maxlen-l)/maxlen
                if i==j:d+=.025
                if d>.24:continue
                k=0 if i!=j else 1
                k+=2 if avail<h else 0
                if d<topd[ii,k]:
                    topd[ii,k]=d
                    topid[ii,k]=j*w+ed
                    topl[ii,k]=l
                    topcoef[ii,k]=s
                    topcons[ii,k]=c

@njit(cache=True,parallel=True)
def assemble(Y,N,H,cut,ids,topid,topcoef,topcons):
    w=Y.shape[1]
    P=np.zeros((len(ids),4,48),np.float32)
    avail=np.zeros((len(ids),4),np.int32)
    for ii in prange(len(ids)):
        i=ids[ii]
        for k in range(4):
            if topid[ii,k]<0:continue
            j=topid[ii,k]//w
            e=topid[ii,k]%w
            l=min(H[i],w-cut*H[j]-1-e)
            avail[ii,k]=l
            q=Y[i,w-cut*H[i]-1]
            for p in range(l):
                pred=topcons[ii,k]+topcoef[ii,k]*Y[j,e+p+1]
                P[ii,k,p]=max(q*.19,min(q*4.5,pred))
    return P,avail

def analog(d,idx,cut=0,types=4,verbose=False):
    Y,N,H,M,G,C=d
    w=Y.shape[1]
    st=np.hstack(([0],np.cumsum(np.maximum(0,w-cut*H-1-(np.maximum(0,w-N)+10)),dtype=np.int64)))
    topd=np.full((len(idx),4),1.,np.float32)
    topid=np.full((len(idx),4),-1,np.int32)
    topl=np.zeros((len(idx),4),np.int32)
    topcoef=np.zeros((len(idx),4),np.float32)
    topcons=np.zeros((len(idx),4),np.float32)
    t0=time.time()
    for typ in range(types):
        keys,val=hash_index(Y,N,H,G,cut,typ,st)
        ids=np.argsort(keys)
        v=keys[ids]
        ii=np.searchsorted(v,0)
        key=v[ii:]
        val=val[ids[ii:]]
        search(Y,N,H,G,cut,typ,key,val,idx,topd,topid,topl,topcoef,topcons)
        if verbose:print('typ',typ,'index',len(key),'sec',time.time()-t0,'cross',(topd[:,0]<.2).sum(),flush=True)
        del ids,v,key,val
    pred,avail=assemble(Y,N,H,cut,idx,topid,topcoef,topcons)
    return pred,topd,topl,avail,topid

def cli():
    import argparse
    p=argparse.ArgumentParser()
    p.add_argument('--cut',type=int,default=1)
    p.add_argument('--types',type=int,default=4)
    g=p.parse_args()
    d=pack(read_records('/task'))
    ix=np.load(f'/work/stats{g.cut}.npz')['idx'] if g.cut else np.arange(len(d[1]))
    q,a,l,b,j=analog(d,ix,g.cut,g.types,True)
    print(np.quantile(a,[0.,.01,.05,.1,.15,.2,.3,1.],axis=0),flush=True)
    np.savez('/work/analog%d.npz'%g.cut,P=q,dist=a,n=l,k=b,match=j,idx=ix)
if __name__=='__main__':cli()
