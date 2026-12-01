import os
import numpy as np
from numba import njit, prange

MODELS=('naive','naive2','rw','snaive','theta','theta_log','holt','ets','short','trend','long','ridge_ar','ar_diff','yr_trend','yr_diff','phase_blend','robust','regime','poly','ntheta','seasonal_flat','theta_tuned','hybrid')
NC=len(MODELS)
NF=228
WINS=np.array([2,3,4,6,8,12,16,24,36,48,72,104,144,208,288,480],np.int64)
LAGS=np.array([1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,18,20,22,24,26,28,32,36,40,44,48,52,56,60,72,84,96,104,120,132,144,156,168,192,240,288,336,364,384,420,480,520,728,832,960,1050,1150],np.int64)

@njit(cache=True,inline="always")
def clip(x,l,u):
    return max(l,min(u,x))

@njit(cache=True)
def phase_est(x,m,cyc):
    n=len(x)
    s=np.zeros(m)
    if m<=1 or n<2*m:
        return s,0.,0.
    w=min(m*cyc,n)
    o=n-w
    nx=w-m+1
    ma=np.empty(nx)
    sm=np.sum(x[o:o+m])
    ma[0]=sm/m
    for i in range(1,nx):
        sm+=x[o+i+m-1]-x[o+i-1]
        ma[i]=sm/m
    sm0=np.zeros(m)
    cnt=np.zeros(m)
    qg=0.
    N=0.
    kk=nx-1 if m%2==0 else nx
    for i in range(kk):
        j=o+i+m//2
        k=(j-n)%m
        a=(ma[i]+ma[i+1])*.5 if m%2==0 else ma[i]
        e=x[j]-a
        decay=.84**((n-j)//m)
        sm0[k]+=e*decay
        cnt[k]+=decay
        qg+=e*e
        N+=1
    for i in range(m):
        s[i]=sm0[i]/max(cnt[i],1.e-7)
    s-=s.mean()
    expl=np.mean(s*s)
    strength=expl/max(qg/max(N,1.),1.e-9)
    # Regularize large seasonal periods and estimate out-of-cycle noise variance.
    rep=N/m
    shrink=max(0.,1.-.80*max(0.,1.-strength)/max((rep-1.)*strength,.0001))
    if rep<=1.1: shrink=.40
    return s, min(1.,strength),shrink

@njit(cache=True)
def naive2(x,a,m,h):
    n=len(x)
    s=np.ones(m)
    if m>1 and n>=3*m:
        u=np.mean(a)
        av=np.sum((a-u)**2)
        test=1.
        for j in range(1,m+1):
            ac=0.
            for i in range(j,n): ac+=(a[i]-u)*(a[i-j]-u)
            ac/=max(av,1e-20)
            if j==m:
                test=abs(ac)*np.sqrt(n)>1.645*np.sqrt(test)
            else:
                test+=2*ac*ac
        if test:
            b=np.empty(n-m+1)
            t=np.sum(a[:m])
            b[0]=t/m
            for i in range(1,len(b)):
                t+=a[i+m-1]-a[i-1]
                b[i]=t/m
            j0=m//2
            s[:]=0
            cnt=np.zeros(m)
            for i in range(len(b)-(m%2==0)):
                j=i+j0
                k=(j-n)%m
                q=(b[i]+b[i+1])*.5 if m%2==0 else b[i]
                s[k]+=a[j]/max(q,1e-20)
                cnt[k]+=1.
            s/=np.maximum(cnt,1.)
            s/=np.mean(s)
    out=np.empty(h)
    for i in range(h):out[i]=np.log(max(a[-1]*s[i%m]/s[m-1],1e-15))
    return out

@njit(cache=True)
def lin(b,k):
    k=min(k,len(b))
    v=b[-k:]
    mu=np.mean(v)
    v1=0.; v2=0.; r=0.
    for j in range(k):
        v1+=(j-(k-1)*.5)*(v[j]-mu)
        v2+=(v[j]-mu)**2
    slope=v1*12/max(1,k*(k*k-1))
    se=np.sqrt(max(0.,v2/k-slope*v1/k)+1e-12)
    return mu,slope,mu+slope*(k-1)*.5,se

@njit(cache=True)
def qsummary(x):
    v=np.sort(x)
    return v[int(.1*(len(x)-1))],v[int(.5*(len(x)-1))],v[int(.9*(len(x)-1))]

@njit(cache=True)
def ses(b,alpha):
    l=b[0]
    err=0.; le=0.
    for j in range(1,len(b)):
        e=b[j]-l
        err+=e*e
        le+=abs(e)
        l+=alpha*e
    return l, err/max(len(b)-1,1), le/max(len(b)-1,1)

@njit(cache=True)
def holt(b,al,be,phi):
    l=b[0]
    v=0.
    err=0.
    for j in range(1,len(b)):
        e=b[j]-l-phi*v
        l+=phi*v+al*e
        v=phi*v+be*e
        err+=e*e
    return l,v,err/max(len(b)-1,1)

@njit(cache=True)
def local_ar(b,h,diff):
    n=len(b)
    if diff and n>=5: a=np.diff(b)
    else:a=b
    n=len(a)
    k=min(5,max(1,n//10))
    w=min(n,max(45,10*h))
    if w<k+4:return np.full(h,b[-1])
    mu=np.mean(a[-w:])
    X=np.zeros((k,k))
    g=np.zeros(k)
    var=np.sum((a[-w:]-mu)**2)
    for j in range(n-w+k,n):
        for s in range(k):
            x=a[j-1-s]-mu
            g[s]+=x*(a[j]-mu)
            for t in range(s+1):
                X[s,t]+=x*(a[j-1-t]-mu)
    for s in range(k):
        X[s,s]+=max(1.e-11,var*(.033 if diff else .012))
        for t in range(s):X[t,s]=X[s,t]
    beta=np.linalg.solve(X,g)
    if np.sum(np.abs(beta))>1.65: beta*=1.65/np.sum(np.abs(beta))
    xa=np.empty(k+h)
    xa[:k]=a[-k:]-mu
    pred=np.empty(h)
    lev=b[-1]
    for j in range(h):
        q=0.
        for s in range(k):q+=beta[s]*xa[k+j-1-s]
        xa[k+j]=q
        if diff:
            lev+=q+mu*.7**(j/max(h*.55,1))
            pred[j]=lev
        else:pred[j]=.86**(j/max(h,1))*(q+mu-b[-1])+b[-1]
    return pred

@njit(cache=True)
def acf(x,l):
    if l>=len(x)-2 or l<1:return 0.
    a=x[l:]
    b=x[:-l]
    u=np.mean(a); v=np.mean(b)
    ab=0.; aa=0.;bb=0.
    for j in range(len(a)):
        p=a[j]-u
        q=b[j]-v
        ab+=p*q;aa+=p*p;bb+=q*q
    return ab/max(np.sqrt(aa*bb),1e-15)

@njit(cache=True)
def extrap(x,m,h,f,det,yr,S,shr,F,P):
    n=len(x)
    b=x-det
    k=min(max(h*2,8),n)
    short=max(3,h//3)
    qm,qmed,qp=qsummary(b[-min(n,h*6):])
    width=qp-qm
    uu,vv,ww,ee=lin(b,k)
    u1,v1,w1,e1=lin(b,max(5,h))
    u2,v2,w2,e2=lin(b,max(9,h*4))
    u3,v3,w3,e3=lin(b,n)
    u4,v4,w4,e4=lin(b,short)
    v4=clip(v4,-.14,.14)
    xb=np.exp(b)
    mlin, slin, ll, llse=lin(xb,n)
    bb0=b[-1]
    dw=np.mean(np.abs(np.diff(b))) if n>1 else 0.
    rg=max(.001,min(3.,width+3.*dw))
    alphbest=.5
    losst=1.e30
    lses=bb0
    e0=2.
    for al in (.2,.32,.50,.68,.85,1.):
        lev,e,ea=ses(b[-min(n,6*h+12):],al)
        if e<losst:
            losst=e
            alphbest=al
            lses=lev
            e0=ea
    alh=.5; bh=.1; ph=.92; loss2=1.e30;l2=bb0; ht=0.
    for al in (.32,.58,.82,.985):
        for be in (.035,.11,.23):
            for phi in (.86,.95,.985):
                l,v,e=holt(b[-min(n,8*h+18):],al,be,phi)
                if e<loss2:
                    loss2=e; l2=l; ht=v; ph=phi; alh=al; bh=be
    ntheta0=2.
    err3=1e30
    ltheta=0.; tth=0.
    phi=.96
    for ts in (.0,.22,.48,.72):
        for al in (.28,.53,.76,.95):
            # Fit a drift-augmented SES on the original histories.
            lev=xb[0]
            e0t=0.
            drift=ts*slin
            for j in range(1,n):
                e=xb[j]-lev-drift
                lev+=drift+al*e
                e0t+=e*e*(.4+.6*j/n)
            if e0t<err3:
                err3=e0t; ltheta=lev; tth=drift; ntheta0=al
    sts=np.zeros(3)
    for j in range(3):
        b2=b[-min(len(b),max(6,4*h//(j+1))):]
        _,vt,_,_=lin(b2,len(b2))
        st,_e,_ma=ses(b2- np.arange(len(b2))*vt*.5,.76)
        sts[j]=st+(len(b2)-1)*vt*.5
    ar0=local_ar(b,h,False)
    ar1=local_ar(b,h,True)
    # Detect level shifts and ignore isolated noisy terminal observations.
    lolev=np.mean(b[-min(3,n):])
    avdiff=np.abs(np.diff(b[-min(n,max(30,3*h)):]))
    md0=np.median(avdiff) if len(avdiff)>0 else 0.
    med=np.median(b[-min(n,5):])
    ll2=b[-1]
    for j in range(max(0,n-max(5,h//2)),n-1):
        ll2+=.37**(n-1-j)*clip(b[j]-b[-1],-3*md0,3*md0)
    latest=b[-1]
    if n>4:
        step=np.abs(b[-1]-b[-2])
        step2=np.abs(b[-1]-b[-4])
        if min(step,step2)>max(.012,7*md0) and abs(b[-2]-b[-3])<=max(.012,2*md0):
            latest=.70*b[-1]+.30*med
    # Trend strength changes continuously with projected signal/noise.
    limv=.28*rg/max(h*.4,1.)
    vv=clip(vv,-limv,limv); v1=clip(v1,-limv*1.35,limv*1.35)
    v2=clip(v2,-limv,limv); v3=clip(v3,-limv,limv)
    th0,se,ea=ses(xb, max(.30,min(.90,alphbest+.02)))
    thv=clip(slin*.5,-.35*th0/max(h,1),.45*th0/max(h,1))
    ta0=np.exp(bb0)
    yl=np.exp(latest)
    ag=0.; ah=0.; ac=0.; ad=0.
    for j in range(h):
        tr=j+1
        ag+=.93**tr; ah+=ph**tr; ac+=.965**tr
        ad+=.83**tr
        seas=S[j%m]*shr+yr[j]
        xp=bb0+seas
        pp=0.
        if m>1:
            i0=n-m+(j%m)
            pp=x[max(0,i0)]-S[j%m]*shr
        elif f==4 and n>=7:
            pp=x[n-7+j%7]-yr[j]
        elif f==3 and n>=52:
            pp=x[n-52+j%52]-yr[j]
        else: pp=bb0
        P[0,j]=x[-1]
        P[2,j]=xp
        P[3,j]=pp+seas
        P[4,j]=np.log(max(th0+thv*(tr+(1.-alphbest)/max(alphbest,.08))*.93**(j/h),1.e-10))+seas
        P[5,j]=lses+v3*.5*ac+seas
        P[6,j]=l2+clip(ht,-1.4*limv,1.4*limv)*ah+seas
        P[7,j]=lses+seas
        P[8,j]=.36*latest+.24*u4+.40*w1+clip(v1*.53+v4*.12,-limv,limv)*ag+seas
        P[9,j]=.22*latest+.23*lses+.55*ww+(.42*vv+.25*v1+.33*v2)*ac+seas
        P[10,j]=.40*ww+.22*w1+.24*lses+.14*w2+(.46*v2+.24*v1+.30*v3)*ac+seas
        P[11,j]=ar0[j]+seas
        P[12,j]=ar1[j]+seas
        cyc=365 if f==4 else (52 if f==3 else (168 if f==5 else m))
        ci=n-cyc+j%cyc
        if ci>=0 and cyc>1:
            pi=x[ci]
            u=min(n,cyc)
            lvr=(np.mean(b[-u:])-np.mean(b[max(0,n-2*u):n-u])) if n>1.5*u else 0.
            P[13,j]=pi+clip(.85*lvr,-.6,.6)
            P[14,j]=.68*pi+.32*(bb0-clip(x[n-cyc-1] if n>cyc else pi,bb0-.7,bb0+.7)+pi) if n>cyc else pi
        else:
            P[13,j]=P[9,j];P[14,j]=P[8,j]
        P[15,j]=.42*P[3,j]+.58*P[6,j]
        P[16,j]=.25*latest+.26*u4+.34*ww+.15*med+(.35*vv+.20*v3+.14*v1)*ag+seas
        P[17,j]=ll2+(.32*v1+.27*v4+.23*vv)*ad+seas
        P[18,j]=.65*w1+.20*lolev+.15*ww+v1*ac*.68+max(-limv,min(limv,v1-vv))*.18*ad+seas
        P[19,j]=np.log(max(1.e-8,ltheta+tth*ac))+seas
        P[20,j]=.4*latest+.6*u4+seas
        thtr=thv*min(1.2,.28+.60*(np.abs(v3)*n/(width+1.e-7)))
        P[21,j]=np.log(max(1.e-8,.4*th0+.6*yl+thtr*ac))+seas
        if f==0:
            P[22,j]=.22*P[4,j]+.27*P[6,j]+.28*P[9,j]+.13*P[19,j]+.10*P[20,j]
        elif f==1 or f==2:
            P[22,j]=.16*P[4,j]+.17*P[6,j]+.19*P[7,j]+.19*P[9,j]+.15*P[19,j]+.14*P[16,j]
        elif f==5:
            P[22,j]=.16*P[2,j]+.26*P[6,j]+.30*P[13,j]+.18*P[14,j]+.10*P[16,j]
        else:
            P[22,j]=.37*P[2,j]+.18*P[7,j]+.31*P[16,j]+.14*P[13,j]
    F[0]=np.log(n)
    F[1]=f
    F[3]=np.log(dww(x,m)+1.e-7)
    F[4]=dw
    F[5]=md0
    F[6]=losst
    F[7]=loss2
    F[8]=alphbest
    F[9]=alh
    F[10]=bh
    F[11]=ph
    F[12]=ht*h
    F[13]=thv/th0*h
    F[14]=shr
    F[15]=np.std(S)
    F[16]=np.max(S)-np.min(S)
    F[17]=shr*np.mean(np.abs(S))
    F[18]=e0
    F[19]=shr*S[m-1]
    F[20]=np.std(b)
    F[21]=u3
    F[22]=v3*n
    F[23]=w3
    F[24]=e3
    F[25]=qp-qm
    F[26]=qmed
    F[27]=latest-bb0
    F[28]=bb0-lses
    F[29]=np.std(yr)
    t=30
    for j in range(len(WINS)):
        w=WINS[j]
        mu,sl,l,se=lin(b,w)
        F[t]=mu
        F[t+1]=sl*min(w,n)
        F[t+2]=se
        F[t+3]=l-bb0
        t+=4
    for j in range(45):
        F[t+j]=x[-min(n,LAGS[j])]
    t+=45
    v=np.diff(x[-min(n,max(90,h*9)):])
    for j in range(21):
        F[t+j]=acf(v,LAGS[j])
    t+=21
    for j in range(12):
        F[t+j]=acf(b[-min(n,150):],LAGS[j])
    t+=12
    for j in range(15):
        F[t+2*j]=b[-min(n,j+1)]
        F[t+2*j+1]=b[-min(n,j+1)]-b[-min(n,j+2)]
    return t+30

@njit(cache=True)
def dww(x,m):
    if len(x)<=m:return .01
    return np.mean(np.abs(np.exp(x[m:])-np.exp(x[:-m])))

@njit(cache=True)
def gpoint(row,n,h,m,f,cat,cut,F,P,Y,refx,den):
    n0=min(n-cut,len(row)-cut)
    end=len(row)-cut
    if n0<3:
        refx[0]=max(row[max(0,end-1)],1.e-8)
        F[:]=0.
        P[:,:]=0.
        return
    a0=row[end-n0:end].astype(np.float64)
    a0=np.maximum(1.e-15,a0)
    s0=np.mean(np.log(a0[-min(n0,max(m,h//3)):]))
    ref=np.exp(s0)
    a=a0/ref
    x=np.log(a)
    P[1,:h]=naive2(x,a,m,h)
    den[0]=dww(x,m)*ref
    refx[0]=ref
    ss,ssq,shr=phase_est(x,m,12)
    # Shorter secondary and long calendar patterns are admitted only if supported.
    m2=168 if f==5 else (7 if f==4 else (52 if f==3 else 1))
    ss2,ssq2,shr2=phase_est(x,m2,10)
    if f==5 and m2>1:
        # Remove the diurnal profile, already modeled by primary seasonality.
        for j in range(m2):
            val=0.
            for k in range(m2//m):
                val+=ss2[j%m+k*m]
            ss2[j]-=0.0*val
        s2=ss2.copy()
        for j in range(m2):
            val=0.
            for k in range(m2//m):
                val+=s2[j%m+k*m]
            ss2[j]-=val/(m2//m)
    if m2>1:
        shr2*=min(1.,ssq2*2+.03)
    m3=365 if f==4 else 1
    ss3,sq3,shr3=phase_est(x,m3,8)
    shr3*=.55
    detr=np.empty(n0)
    for j in range(n0):
        k=j-n0
        detr[j]=shr*ss[k%m]+shr2*ss2[k%m2]+shr3*ss3[k%m3]
    yr=np.empty(h)
    for j in range(h):yr[j]=shr2*ss2[j%m2]+shr3*ss3[j%m3]
    t=extrap(x,m,h,f,detr,yr,ss,shr,F,P)
    F[2]=cat
    F[t]=ssq
    F[t+1]=ssq2
    F[t+2]=shr2
    F[t+3]=np.std(ss2)
    F[t+4]=sq3
    F[t+5]=shr3
    F[t+6]=np.std(ss3)
    F[t+7]=np.log(n)
    F[t+8]=np.log(ref)
    F[t+9]=np.min(x)
    F[t+10]=np.max(x)
    F[t+11]=np.sum(np.abs(np.diff(x))<.00001)/max(1,n0-1)
    F[t+12]=np.mean(np.abs(np.diff(x)))
    F[t+13]=np.median(np.diff(x))
    F[t+14]=n0
    for j in range(NC):
        for k in range(h):P[j,k]=min(4.2,max(-4.5,P[j,k]))
    for j in range(min(h,cut)):
        Y[j]=np.log(max(row[end+j],1.e-15)/ref)

@njit(cache=True,parallel=True)
def make(y,n,h,m,f,c,ids,cuts,H=48):
    N=len(ids)
    F=np.zeros((N,NF),np.float32)
    P=np.zeros((N,NC,H),np.float32)
    Y=np.zeros((N,H),np.float32)
    R=np.ones(N,np.float32)
    D=np.zeros(N,np.float32)
    for k in prange(N):
        i=ids[k]
        ct=cuts[k]
        gpoint(y[i],n[i],h[i],m[i],f[i],c[i],ct,F[k],P[k],Y[k],R[k:k+1],D[k:k+1])
    return F,P,Y,R,D
