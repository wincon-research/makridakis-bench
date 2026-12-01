import os
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
import numpy as np
from numba import njit
from core import H, avg, med, mad, std, wmedian, linear, corr, clamp
from data import read,generate,split,metrics,unpack,row_weights

SEL=np.array([1,4,6,8,9,11,13,16,18,20,21,22,23,24,25])
NS=len(SEL)+9
NAF=70
NE=NAF+NS*3+8

@njit(cache=True)
def ekernels(A,F,S,G,B,m,h):
    n=max(1,int(A[:,3].sum()))
    z=A[-n:,0].copy()
    x=A[-n:,1].copy()
    dx=np.diff(x)
    gl,b,e,em=linear(x,True)
    yf=np.zeros((H,NS))
    yf[:,:len(SEL)]=S[:,SEL]
    yf[:,len(SEL)]=B
    fast=x[-min(n,6):]
    lev,b6,d6,r6=linear(fast,True)
    nc=min(n,4); nh=min(n,max(3,m//2)); xx=x[-nh:]
    l2,b2,d2,r2=linear(xx,True)
    recent=.7*avg(x[-min(n,2):])+.3*x[-1]
    old=x[-min(max(m*3,h*2),n):-min(n,3)]
    ol=med(old) if len(old) else med(x)
    vol=.65*F[33]+.35*F[10]
    robust_vol=np.sqrt(.18*min(2.,e*e)+.3*min(2.,d2*d2)+.52*min(2.,vol*vol))
    pvol=max(vol,robust_vol,.013)
    jump=(recent-ol)/max(.1,3.2*pvol,abs(b)*m*2)
    surprise=(recent-F[35])/max(.08,pvol,abs(b)*m*.45)
    dfast=np.diff(fast)
    agree=abs(avg(np.sign(dfast)))
    agree_n=abs(avg(np.sign(dx[-min(len(dx),10):])))
    shortterm=.58*b6+.42*b2
    cap=min(.65,max(.055,abs(F[12])*1.6+max(.08,F[10])*1.85))
    shortterm=clamp(shortterm,-cap,cap)
    bmed=med(dx[-min(len(dx),max(m,5)):])
    bavg=avg(dx[-min(len(dx),max(m,5)):])
    if n>m+1 and m>1:
        ratio=(x[m:]-x[:-m])
        dxph=med(ratio)/m
        stdph=mad(ratio)
        co=corr(np.diff(z)[m:],np.diff(z)[:-m])
    else:
        dxph=bmed; stdph=pvol; co=0.
    rng1=np.max(x[-min(n,m*2+3):])-np.min(x[-min(n,m*2+3):])
    rng2=np.max(x[-min(n,max(8,4*m)):])-np.min(x[-min(n,max(8,4*m)):])
    p42=0.; p48=0.; p63=0.; p90=0.
    eb=x-(gl+b*(np.arange(n)-(n-1)))
    ep0=med(eb)
    eb-=ep0
    empemp=med(eb)-wmedian(eb,np.exp(-np.clip(eb,-2.,2.)))
    tquant=med(x[-min(n,12):])-wmedian(x[-min(n,12):],np.exp(-np.clip(x[-min(n,12):],-4.,4.)))
    sz=np.sort(x[-min(n,max(6,m)):])
    locspread=sz[int(.75*(len(sz)-1))]-sz[int(.20*(len(sz)-1))]
    skew=avg(np.tanh(dx[-min(len(dx),max(12,2*m)):]/max(.03,pvol)))
    seas0=G[:m,4]
    seas1=G[:m,5]
    qs=np.zeros(m)
    for a in range(m):
        xx0=np.zeros(6)
        v=0
        for j in range(n-m+a,-1,-m):
            if v<6 and j<n:
                xx0[v]=z[j]-(gl+b*(j-n+1))
                v+=1
        if v:
            arr=xx0[:v]
            cc=med(arr); vv=mad(arr)
            w=(.91**np.arange(v))*np.exp(np.clip(-(arr-cc),-1.25,1.25))
            qs[a]=(.55*wmedian(arr,w)+.45*cc)
            if v==1 and m>1: qs[a]*=.55
    qs-=avg(qs)
    stab = (.25+.75*clamp(F[7]+.25*max(0.,co),0.,1.))
    qs=stab*np.clip(qs,-1.7,1.7)
    xx1=x[-min(n,max(5,m//2+2)):]
    xx2=x[-min(n,max(7,m)):]
    ms0=med(xx1)
    ms1=wmedian(xx1,np.exp(-np.clip(xx1-ms0,-2.,2.)))
    ms2=med(xx2)
    ms3=wmedian(xx2,np.exp(-np.clip(xx2-ms2,-2.,2.)))
    rmed=(.45*recent+.35*ms1+.2*ms3)
    trw=.85 if m>1 else .95
    pers=clamp(abs(shortterm)/max(.014,.65*pvol)*(.38+.62*agree),0.,1.)
    atr=clamp(abs(jump)*.45+.50*pers,.05,1.)
    sh0=min(.95,.72*vol**2+.45*empemp+.12*locspread**2)
    for t in range(H):
        ss=seas0[t%m]
        ss1=seas1[t%m]
        p42+=.42**(t+1);p48+=.58**(t+1);p63+=.73**(t+1);p90+=.92**(t+1)
        down=min(1.10,sh0+.045*t*pvol**2)
        inc=(.31*shortterm+.29*bmed+.22*F[46]+.18*dxph)
        fi=clamp(.4*F[8],.2,.95)
        # Near-level filters for breaks, robust quantile and seasonal alternatives.
        yf[t,16]=rmed+.48*inc*p90+ss-down
        yf[t,17]=recent+(.47+.53*atr)*shortterm*p48+ss-down
        yf[t,18]=recent+(.40+.60*atr)*shortterm*p63+(.65*ss+.35*ss1)-.8*down
        yf[t,19]=(.40*recent+.25*lev+.35*F[34]) + .7*(.55*F[46]+.45*dxph)*p90 + qs[t%m]-down*.84
        yf[t,20]=(.60*recent+.40*F[34]) + .68*(.50*F[46]+.25*dxph+.25*bmed)*p90 + (.32*qs[t%m]+.68*ss) - down*.45
        yf[t,21]=(.80*recent+.20*ms1) + shortterm*(.25+.45*pers)*p42 + .85*ss - down*.70
        yf[t,22]=(.75*F[44]+.25*rmed)+(.72*F[12]+.28*F[20])*(t+1)*trw+ss-.85*down
        yf[t,23]=(.70*rmed+.30*x[-1])+.36*inc*p63+.62*ss+.38*qs[t%m]-min(1.70,down*1.55+.55*tquant)
    hi=max(np.max(x[-min(n,max(9,4*m)):]),x[-1]+.20)+min(1.50,h*.17)
    lo=min(np.min(x),x[-1]-.1)-1.65
    yf=np.clip(yf,lo,hi)
    fs=np.zeros(NAF)
    fs[:24]=np.array([jump,surprise,vol,pvol,agree,agree_n,shortterm,bmed,bavg,dxph,stdph,co,rng1,rng2,
        empemp,tquant,locspread,skew,rmed,atr,pers,sh0,ms1,ms3])
    ind=24
    for w in (2,3,4,6,8,12):
        wo=min(n,w); tmp=x[-wo:]
        aa,bb,ee,rr=linear(tmp,True)
        nn=np.diff(tmp)
        fs[ind:ind+5]=np.array([avg(tmp)-F[34], bb,ee, avg(nn<0.),min(np.min(tmp)-recent,0.)])
        ind+=5
    fs[54:70]=np.array([recent,ol,recent-ol,x[-1]-ol,gl,b,e,em,recent-x[-1],std(seas0),std(qs),corr(seas0,qs),
                       .1*len(z),pvol*np.sqrt(h/8.),pvol*pvol,abs(x[-1]-recent)])
    return yf,fs

@njit(cache=True)
def aug_batch(A,F,S,G,B,meta):
    n=len(F)
    P=np.zeros((n,H,NS),np.float32)
    Q=np.zeros((n,NAF),np.float32)
    for i in range(n):
        a,b=ekernels(A[i],F[i],S[i],G[i],B[i],int(meta[i,4]),int(meta[i,3]))
        P[i]=a; Q[i]=b
    return P,Q

@njit(cache=True)
def hindsight(P,Q,meta,F,Y,firsts):
    n=len(F)
    X=np.zeros((n,NE),np.float32)
    X[:,:NAF]=Q
    for i in range(n):
        sid=int(meta[i,0]); k=int(meta[i,1]); h=int(meta[i,3])
        m=int(meta[i,4]); v=F[i,33]; b=F[i,46]; as0=F[i,7]
        wt=0.; ws=0.; wl=0.; wvol=0.; adj=0.; bias=0.; se=0.; ses=0.
        e0=np.zeros(NS); e1=np.zeros(NS); e2=np.zeros(NS)
        for j in range(i-1,firsts[sid]-1,-1):
            u=k-int(meta[j,1])
            if u>3*h:break
            if u<2:continue
            limit=min(u,h)
            if limit<2:continue
            age=(u-limit*.25)/h
            wc=max(.1,1./(1.+.80*abs(v-F[j,33])+2.*abs(b-F[j,46])))
            w=(.14+.86*np.exp(-.9*age))*wc
            for l in range(limit):
                y=Y[j,l]
                if not np.isfinite(y):continue
                ws0=w*np.exp(-.23*l);wl0=w*(.3+.70*(l+1)/h)
                wt+=w;ws+=ws0;wl+=wl0
                err0=y-P[j,l,11]
                adj+=w*min(1.6,abs(err0))
                bias+=w*clamp(err0,-1.6,1.6)
                for a in range(NS):
                    e=P[j,l,a]-y
                    em=abs(np.exp(clamp(e,-3.,1.55))-1.)
                    en=abs(clamp(e,-2.0,2.0))
                    e0[a]+=w*em
                    e1[a]+=ws0*en
                    e2[a]+=wl0*clamp(e,-1.65,1.65)
        if wt>0:
            X[i,NAF:NAF+NS]=e0/wt
            X[i,NAF+NS:NAF+2*NS]=e1/max(ws,.05)
            X[i,NAF+2*NS:NAF+3*NS]=e2/max(wl,.05)
            X[i,-8:]=np.array([np.log1p(wt),adj/wt,bias/wt,wt/max(ws,.05),wt/max(wl,.05),
                               min(e0/wt),min(e1/ws),max(e0/wt)-min(e0/wt)])
    return X

def augment(d):
    P,Q=aug_batch(d['A'],d['F'],d['S'],d['G'],d['B'],d['meta'])
    firsts=np.zeros(int(d['meta'][:,0].max())+1,dtype=np.int64)
    r=d['meta'][:,0].astype(np.int64)
    firsts[r[::-1]]=np.arange(len(r))[::-1]
    E=hindsight(P,Q,d['meta'],d['F'],d['Y'],firsts)
    return dict(P=P,E=E)

def input_with_adapt(R,dense=False,context=False):
    d=generate(R,True,dense=dense)
    df=generate(R,False)
    all_d={u:[] for u in d}
    a=d['meta'][:,0].astype('i')
    i=0
    new_idx=[]
    for j in range(len(R)):
        b=np.searchsorted(a,j+1)
        for u in d: all_d[u].append(d[u][i:b]); all_d[u].append(df[u][j:j+1])
        i=b
        new_idx.append(b+j)
    dd={u:np.concatenate(v,axis=0) for u,v in all_d.items()}
    ed=augment(dd)
    for u in ed:df[u]=ed[u][new_idx]
    if context:
        dd.update(ed)
        return df,dd,np.asarray(new_idx,dtype=np.int64)
    return df

if __name__=='__main__':
    with np.load('/tmp/research/data.npz') as fi:d={k:fi[k] for k in fi.files}
    a=augment(d)
    np.savez('/tmp/research/extra.npz',**a)
    i,k,n,h,m,f,c,pos,sc=unpack(d)
    for fold in [2.,1.5,1.,.75,.5]:
        _,va=split(d,fold)
        print('extra',fold)
        for j in range(15,NS):
            metrics(a['P'][:,:,j],d['Y'],va,f,f'alt_{j}')
