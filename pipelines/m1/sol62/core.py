import numpy as np
from numba import njit

H=18
FN={'YEARLY':0,'QUARTERLY':1,'MONTHLY':2}
CN={s:i for i,s in enumerate(['DEMOGR','INDUST','INDUSTRIAL','MACRO1','MACRO2','MICRO1','MICRO2','MICRO3'])}
BASES=['last','level','sn','snavg','short','middle','long','stable','transform','holtd','holtu','seasonar','change','quant','box0','full','shock','linclip','seasonrob','seasonmore','ses','sesflat','blend','thetarob','seasonar2','lowvol']
NB=len(BASES)

@njit(cache=True)
def clamp(x,a,b):
    return min(b,max(a,x))

 
@njit(cache=True)
def avg(x):
    return x.sum()/max(1,len(x))

 
@njit(cache=True)
def std(x):
    if len(x)<2:return 0.
    return np.sqrt(avg((x-avg(x))**2))

 
@njit(cache=True)
def med(x):
    if len(x)==0:return 0.
    return np.median(x)

 
@njit(cache=True)
def mad(x):
    return 1.4826*med(np.abs(x-med(x)))

 
@njit(cache=True)
def wmedian(x,w):
    ix=np.argsort(x); target=w.sum()*.5; cur=0.
    for i in ix:
        cur+=w[i]
        if cur>=target: return x[i]
    return 0.

 
@njit(cache=True)
def corr(x,y):
    x=x-avg(x); y=y-avg(y)
    return avg(x*y)/max(1e-10,std(x)*std(y))

 
@njit(cache=True)
def linear(x,robust):
    n=len(x)
    if n<=1: return avg(x),0.,0.,0.
    t=np.arange(n)-(n-1)*.5
    mu=avg(x); b=avg(t*x)/avg(t*t)
    e=x-mu-b*t
    if robust and n>=5:
        w=1/np.maximum(1., np.abs(e-med(e))/max(1e-8,1.8*mad(e)))
        mt=avg(w*t)/avg(w); mu=avg(w*x)/avg(w)
        b=avg(w*x*(t-mt))/max(1e-10,avg(w*(t-mt)**2))
        mu=mu-b*mt
        e=x-mu-b*t
    return mu+b*(n-1)*.5,b,std(e),mad(e)

 
@njit(cache=True)
def season(z,m):
    n=len(z)
    prof=np.zeros(m); pro2=prof.copy()
    seas=np.zeros(n)
    if m==1 or n<=m+1: return prof,pro2,0.,0.
    k=n//m
    zz=z.copy()
    cum=np.zeros(n+1)
    cum[1:]=np.cumsum(zz)
    lo,sl,_,_=linear(z,True)
    # Centered moving average when both sides are available, otherwise one-sided window
    # projected with adjacent seasonal differences.
    half=m//2
    for i in range(n):
        a=min(max(i-half,0),n-m)
        b=a+m
        local=(cum[b]-cum[a])/m
        before=z[max(a-m,0):a]
        after=z[b:min(n,b+m)]
        bb=sl
        if len(before)==m and len(after)==m: bb=(avg(after)-avg(before))/(2*m)
        elif len(before)==m: bb=(local-avg(before))/m
        elif len(after)==m: bb=(avg(after)-local)/m
        elif n>=m*1.5:
            dl=z[m:]-z[:n-m]
            bb=med(dl)/m
        seas[i]=local+bb*(i-(a+b-1)*.5)
    resid=z-seas
    nr=min(n,6*m)
    err=0.; rel=0.; match=0.; ss=0.; nn=0
    for j in range(m):
        ia=(n+j)%m
        r=resid[ia::m]
        if len(r)>6: r=r[-6:]
        if len(r)==0:continue
        b=med(r); s=max(mad(r),.015)
        w=.83**(np.arange(len(r))[::-1])
        prof[j]=(w*(b+np.clip(r-b,-2.5*s,2.5*s))).sum()/w.sum()
        pro2[j]=np.mean(r)
        err+=np.sum((np.clip(r-prof[j],-2.5*s,2.5*s))**2)
        nn+=len(r)-1
    prof-=avg(prof); pro2-=avg(pro2)
    strength=avg(prof**2)
    err/=max(1,nn)
    lagfluc=avg(np.minimum((z[m:]-z[:-m]-med(z[m:]-z[:-m]))**2,1.))
    lagzero=avg(np.minimum(np.diff(z)**2,1.))
    ratio=lagfluc/max(lagzero,1e-6)
    shrink=strength/max(strength+.85*err/max(nr/m-1,1.),1e-10)
    if k<2: shrink*=.72
    prof*=shrink
    pro2*=np.sqrt(shrink)
    return prof,pro2,shrink,ratio

 
@njit(cache=True)
def residual_adjust(x,vol,step):
    center,b,_,s=linear(x,True)
    e=x-(center+b*(np.arange(len(x))-(len(x)-1)))
    e=np.clip(e,-2.3*max(s,.02),2.3*max(s,.02))
    d0=med(e)-wmedian(e,np.exp(-e))
    return min(.85,max(0.,.55*d0+.48*vol**2*(1.+.10*step)))

 
@njit(cache=True)
def arcoef(x):
    if len(x)<6:return 0.
    a=x[:-1]; b=x[1:]
    return clamp(corr(a,b)*len(x)/(len(x)+8),-.75,.92)

 
@njit(cache=True)
def candidates(y,h,m,f,c):
    n=len(y)
    if n==0:y=np.ones(1); n=1
    scale=max(med(np.abs(y[-min(n,max(h,4*m)):])) ,1e-10)
    scale=max(scale,max(np.abs(y))*1e-12)
    pos=1.
    for yy in y:
        if yy<=0:pos=0.
    if pos==1:
        z=np.log(np.maximum(y/scale,1.e-10))
    else:
        z=np.arcsinh(y/scale)
    z=np.clip(z,-14.,14.)
    prof,pro2,strength,sratio=season(z,m)
    x=z-prof[(np.arange(n)-n)%m]
    x2=z-pro2[(np.arange(n)-n)%m]
    d=np.diff(x)
    slr=std(d); mdr=mad(d)
    ll,bl,el,rl=linear(x,True)
    wl=min(n,max(5,m//2))
    ws=min(n,max(5,m))
    wm=min(n,max(9,2*m))
    wf=min(n,max(15,4*m))
    ls,bs,es,rs=linear(x[-ws:],True)
    lm,bm,em,rm=linear(x[-wm:],True)
    lf,bf,ef,rf=linear(x[-wf:],True)
    lx,bx,ex,rx=linear(x[-wl:],True)
    ln,bn,_,_=linear(x[-min(n,max(4, m//3)):],True)
    nc=min(n,max(2,m//3))
    anchor=.45*avg(x[-nc:])+.4*ls+.15*lm
    longanchor=.65*lf+.35*lm
    vol=.45*min(1.15,rm)+.4*min(1.15,mdr)+.15*min(1.15,el)
    bcap=min(.62,max(.055,abs(bl)*1.6+max(.08,mdr)*1.85))
    if n<6:bcap*=.75
    bs=clamp(bs,-bcap,bcap); bm=clamp(bm,-bcap,bcap); bx=clamp(bx,-bcap,bcap); bf=clamp(bf,-bcap,bcap); bl=clamp(bl,-bcap,bcap)
    reliability=min(1.,abs(bm)*wm/max(2.5*em,.02))
    rho=arcoef(x[-wf:]-(lf+bf*(np.arange(wf)-(wf-1))))
    rho2=arcoef(d[-wf:])
    damping=.94+.045*reliability
    if n<7:damping-=.045
    S=np.zeros((H,NB)); G=np.zeros((H,14))
    k1=0.; k2=0.; k3=0.; k4=0.; k5=0.
    lx2,bx2,_,_=linear(x2[-wm:],True)
    # Brown/undamped Holt and exponential smoother on deseasonalized logs.
    lev=x[0]; bt=(med(d[:min(len(d),5)]) if n>1 else 0.)*.7
    lv=x[0]; bw=.6*bt; ses=x[0]; sesb=x[0]
    a=.65 if m>1 else .78
    a=a-.33*min(1.,abs(rho2)*1.4+.6*min(.7,vol))
    for i in range(1,n):
        v=clamp(x[i]-lev-.98*bt,-max(5*vol,.09),max(5*vol,.09))
        lev=lev+.98*bt+a*v
        bt=.98*bt+.16*a*v
        vl=x[i]-lv-bw
        lv=lv+bw+a*vl
        bw=bw+.18*a*vl
        ses=ses+(.58-.22*min(1.,vol*3))*(x[i]-ses)
        sesb=sesb+.24*(x[i]-sesb)
    bt=clamp(bt,-bcap,bcap)
    bw=clamp(bw,-bcap,bcap)
    # MAPE-oriented forecast on power scale between additive and log-linear.
    bxz=np.exp(.35*x); la,ba,_,_=linear(bxz[-wm:],True)
    bax=np.exp(.85*x); lna,bna,_,_=linear(bax[-wm:],True)
    b0=clamp(.53*bm+.32*bf+.15*bs,-bcap,bcap)
    breakstrength=clamp(abs(bs-bf)*ws/max(.025,rs+rf),0.,2.)*.5
    bchange=(.35+.45*breakstrength)*bs+(.45-.29*breakstrength)*bm+(.20-.16*breakstrength)*bf
    if m>1 and n>m:
        yr=med(x[m:]-x[:-m])/m
    else:
        yr=med(d)
    gs=std(z[-wm:])
    shift0=residual_adjust(x[-wf:],vol,0)
    # Context features include lag values with a missing mask, window summaries,
    # alternative seasonal profiles, and dispersion and trend diagnostics.
    F=np.zeros(336); A=np.zeros((64,5))
    F[:40]=np.array([n,m,h,f,c,pos,np.log(scale),strength,sratio,slr,mdr,
                      ll,bl,el,rl,ls,bs,es,rs,lm,bm,em,rm,lf,bf,ef,rf,lx,bx,ex,rx,ln,bn,vol,anchor,longanchor,reliability,rho,rho2,yr])
    F[40:50]=np.array([lev,bt,lv,bw,ses,sesb,b0,bchange,shift0,breakstrength])
    ix=50
    for w in (2,3,4,6,8,12,18,24,36,48,64,128):
        k=min(n,w)
        ww=x[-k:]; dd=np.diff(ww)
        a0,b_,sd,rd=linear(ww,False)
        F[ix:ix+12]=np.array([a0,b_,sd,rd,avg(ww),med(ww),std(ww),mad(ww),np.min(ww),np.max(ww),med(dd),mad(dd)])
        ix+=12
    for j in range(64):
        if j<n:
            A[-1-j,0]=z[n-1-j]
            A[-1-j,1]=x[n-1-j]
            A[-1-j,2]=z[n-1-j]-z[max(n-2-j,0)]
            A[-1-j,3]=1.
            A[-1-j,4]=prof[(-1-j)%m]
        if j<48 and j<n:
            F[ix+j]=z[n-1-j]
            if j<36: F[ix+48+j]=x[n-1-j]
    ix+=84
    for j in range(m):
        F[ix+j]=prof[j]
        F[ix+12+j]=pro2[j]
    ix+=24
    for j,g in enumerate((1,2,3,4,5,6,8,10,12,16,18,24,30,36,48,60)):
        if n>g+2:
            dz=z[g:]-z[:-g]
            F[ix+j]=mad(dz)
            F[ix+16+j]=corr(dz[1:],dz[:-1])
    for j in range(H):
        t=j+1.
        p=j%m
        se=prof[p]; se2=pro2[p]
        k1+=damping**t; k2+=.975**t; k3+=.90**t; k4+=.98**t; k5+=.87**t
        adj=min(.91,shift0+.048*vol**2*t)
        lastv=x[-1]
        ly=z[n-1-(m-1-p)] if n>m-1-p else z[-1]
        v1=0.; v2=0.; w=0.
        for i in range(n-m+p,-1,-m):
            if i<n:
                r=(n-i)//m
                w0=.70**max(r-1,0)
                v1+=w0*(z[i]+b0*(n+j-i))
                v2+=w0
        v1=v1/max(v2,1e-10) if v2>0 else lastv
        S[j,0]=z[-1]-adj
        S[j,1]=anchor+se-adj
        S[j,2]=ly-adj
        S[j,3]=v1-.9*adj
        S[j,4]=(.6*anchor+.4*ls)+bs*k3+se-adj
        S[j,5]=(.4*anchor+.6*lm)+bm*k1+se-adj
        S[j,6]=(.24*anchor+.32*lm+.44*lf)+(.25*bm+.75*bf)*k2+se-adj
        S[j,7]=(.5*anchor+.5*lm)+b0*k1+se-adj
        llc=max(.2*bxz[-1],la+ba*k2)
        S[j,8]=(.22*anchor+.78*np.log(max(llc,1e-6))/.35)+se-.80*adj
        S[j,9]=lev+bt*k4+se-adj
        S[j,10]=lv+bw*t+se-adj
        S[j,11]=lf+bf*k2+rho**t*(lastv-lf)+se-adj
        S[j,12]=anchor+bchange*k1+se-adj
        S[j,13]=(.55*anchor+.45*wmedian(x[-ws:],np.exp(-x[-ws:])))+b0*k3+se-1.2*adj
        llc=max(.09*bax[-1],lna+bna*k2)
        S[j,14]=np.log(max(llc,1e-6))/.85+se-.65*adj
        S[j,15]=(.66*ll+.34*anchor)+bl*t+se-adj
        S[j,16]=(.60*lev+.40*lastv)+(.55*bt+.30*bs+.15*bm)*k2+se-adj
        S[j,17]=(.6*anchor+.4*lm)+b0*k5+se-adj
        S[j,18]=(.38*anchor+.62*lx2)+bx2*k1+se2-adj
        S[j,19]=(.45*lm+.55*anchor)+b0*k1+se*(1.3-.25*strength)-adj
        S[j,20]=ses+(.30*bf+.20*bm)*t+se-adj
        S[j,21]=ses+se-adj
        S[j,22]=.30*S[j,5]+.22*S[j,8]+.19*S[j,9]+.15*S[j,11]+.14*S[j,17]
        S[j,23]=(.75*ses+.25*sesb)+(.50*bl+.2*bm)*t+se-adj
        S[j,24]=(.65*lm+.35*lf)+b0*k2+min(.9,max(.06,.75-mdr))*rho**t*(lastv-lm)+se-adj
        S[j,25]=S[j,22]+adj
        G[j,0]=t; G[j,1]=t/h; G[j,2]=t/m; G[j,3]=p/m
        G[j,4]=se; G[j,5]=se2; G[j,6]=ly; G[j,7]=v1
        G[j,8]=adj; G[j,9]=k1; G[j,10]=k3; G[j,11]=np.sin(p/m*2*np.pi); G[j,12]=np.cos(p/m*2*np.pi)
        G[j,13]=z[n-1-(2*m-1-p)] if n>2*m-1-p else ly
    # Primitive bound guards against huge extrapolation on very short histories.
    lo=min(np.min(x),x[-1]-1.)-1.85
    hi=max(np.max(x[-wf:]),x[-1]+.15)+min(1.6,.215*h)
    if n<8:
        lo=max(lo,x[-1]-1.6); hi=min(hi,x[-1]+min(.85,.8+abs(yr)*4.0))
    S=np.clip(S,lo,hi)
    return scale,pos,F,A,S,G
