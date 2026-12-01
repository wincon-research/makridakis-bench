import numpy as np
from local import decomp,seasonal,robust_line,local_set
from structural import fitss
from short import short_adjust
def factor_fore(f,s,h,yscl=.115):
 # Estimate a stationary/cyclic-vs-trending mixture separately in each orthogonal component.
 n=len(f);t=np.arange(n);u=np.arange(1,h+1)
 fs=max(.005,np.std(np.diff(f))*.82,min(.30,np.ptp(f)/10))
 scale=min(4.,yscl/fs,5./max(.2,np.ptp(f)));y=np.exp((f-f[-1])*scale)
 d=fitss(y,s,h,families=('log',))[0]
 pp=(np.log(d['ss_log_1_0'])*.65+np.log(d['ss_log_2_0'])*.35)/scale+f[-1]
 # A model allowing reversion of the factor to a long-term, slowly changing mean.
 z,t,idx,e=decomp(y,s);ss,fac,noise=seasonal(z,t,idx,e,s,3.);x=z-ss[idx];tt=(t-n+1)/s
 A=np.stack([x[:-3],x[2:-1]-x[1:-2],x[1:-2]-x[:-3]],1);yt=x[3:]-x[2:-1]
 w=2**(tt[3:]/4.5);ma=np.average(A,weights=w,axis=0);mb=np.average(yt,weights=w);Ac=A-ma
 sc=max(.002,np.sqrt(np.average((yt-mb)**2,weights=w)));reg=sc**2*np.array([28.,5.,8.])
 b=np.linalg.solve((Ac.T*w)@Ac+np.diag(reg),(Ac.T*w)@(yt-mb));b[0]=np.clip(b[0],-.5,.015)
 xx=list(x)
 for k in range(h):
  a=np.array([xx[-3],xx[-1]-xx[-2],xx[-2]-xx[-3]])
  dx=mb+np.clip((a-ma)@b,-2.6*sc,2.6*sc);xx.append(xx[-1]+dx)
 ar=(np.array(xx[-h:])+ss[(t[-1]+u)%s])/scale+f[-1]
 # damped trends from recent, medium and very long windows
 a,b0=robust_line(tt,x,2**(tt/1.5));a2,b2=robust_line(tt,x,2**(tt/.55));a3,b3=robust_line(tt,x,2**(tt/4))
 b0=.22*b2+.55*b0+.23*b3
 level=np.average(x-tt*b0,weights=2**(tt/.33));snr=abs(b0)/(sc+.025)
 lin=(level+ss[(t[-1]+u)%s]+b0*(1-np.exp(-u/s*.75))/.75*(.65+.35*min(1.,snr)))/scale+f[-1]
 return np.array([pp,ar,lin])
def factor_models(rows):
 # Use contemporaneous non-proprietary driver series when present. Rows must end at same origin/phase.
 s=rows[0]['season_length'];h=rows[0]['horizon'];n=min(len(r['y']) for r in rows);Z=np.stack([np.log(r['y'][-n:]) for r in rows],1)
 J=len(rows);t=np.arange(n);D=np.diff(Z,axis=0)
 amp=np.maximum(.002,np.mean(abs(D-np.median(D,axis=0)),axis=0))
 ZZ=(Z-Z[-1])/amp;DD=np.diff(ZZ,axis=0)
 # winsorized correlations reduce sensitivity to isolated bulk sales
 clim=np.quantile(abs(DD),.94,axis=0)+.001;DD=np.clip(DD,-clim,clim)
 cov=np.cov(DD.T).reshape(J,J)+np.eye(J)*.03
 eve,mat=np.linalg.eigh(cov)
 A=ZZ@mat;P=np.stack([factor_fore(A[:,j],s,h) for j in range(J)],axis=-1)@mat.T
 # reconstruction uncertainty estimated from in-sample typical seasonal irregulars
 vv=[]
 for j in range(J):
  z,tt,idx,e=decomp(np.exp(Z[:,j]),s);ss,fac,noise=seasonal(z,tt,idx,e,s,3.)
  vv.append(min(.58,noise**2))
 adj=.78*np.array(vv)
 out={}
 for k,w in [('ss',[1,0,0]),('ar',[.32,.68,0]),('damp',[.42,.16,.42]),('combo',[.62,.22,.16])]:
  p=np.tensordot(w,P,axes=(0,0))*amp
  out['fac_'+k]=np.exp(np.clip(p,-1.55,1.55)+Z[-1]-adj)
 return out
def factor_groups(rows):
 d={}
 for i,r in enumerate(rows):
  if r['sector']=='pharmaceutical':g='rx' if r['descr'].startswith('Industry') else 'product'
  else:g=r['sector']
  # Include new short-history launches only as dependents elsewhere, not to truncate mature lines.
  key=(g,len(r['y']),r['horizon'])
  d.setdefault(key,[]).append(i)
 return d.values()
